"""2-layer bidirectional GRU encoder, 2-layer recurrent decoder with scaled dot attention.
The Ascend fused GRU is FP16-only on this host. All cell operations here are explicit FP32.
"""
import math,torch
from torch import nn
from torch.nn import functional as F
from corpus import PAD,EOS
from beam import repeat
D=256

def gates(x,hp,h):
    # Both projections store the reset and update gates first. Preserve PyTorch's reset-after convention.
    ru,n=x.split((2*D,D),-1)
    ru2,hn=hp.split((2*D,D),-1)
    r,z=torch.sigmoid(ru+ru2).chunk(2,-1)
    cand=torch.tanh(n+r*hn)
    return cand+z*(h-cand)

class BiLayer(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.inp=nn.Linear(size,6*D)
        self.recur=nn.Parameter(torch.empty(2,D,3*D))
        self.bias=nn.Parameter(torch.zeros(2,1,3*D))
        for w in self.recur:nn.init.uniform_(w,-D**-.5,D**-.5)
    def forward(self,x,mask,ends):
        f,b=self.inp(x).transpose(0,1).chunk(2,-1)
        # Treat directions as a 2-item matrix batch. Right padding is skipped in the reverse scan.
        terms=torch.stack([f,b.flip(0)],1).contiguous()
        time_mask=mask.transpose(0,1)
        valid=torch.stack([time_mask,time_mask.flip(0)],1).contiguous()
        h=x.new_zeros((2,x.size(0),D))
        output=[]
        for features,ok in zip(terms.unbind(0),valid.unbind(0)):
            h=gates(features,torch.bmm(h,self.recur)+self.bias,h)*ok
            output.append(h)
        forward,reverse=torch.stack(output,0).unbind(1)
        forward=forward.transpose(0,1)
        reverse=reverse.flip(0).transpose(0,1)
        last=torch.cat([(forward*ends).sum(1),reverse[:,0]],-1)
        return torch.cat([forward,reverse],-1),last

class UniLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Linear(D,3*D)
        self.recur=nn.Linear(D,3*D)
        nn.init.uniform_(self.recur.weight,-D**-.5,D**-.5)
    def forward(self,x,h):
        features=self.inp(x).transpose(0,1).contiguous()
        values=[]
        for item in features.unbind(0):
            h=gates(item,self.recur(h),h)
            values.append(h)
        return torch.stack(values,1),h
    def step(self,x,h):
        return gates(self.inp(x),self.recur(h),h)

class Translator(nn.Module):
    def __init__(self,n_src,n_tgt):
        super().__init__()
        self.src=nn.Embedding(n_src,D,padding_idx=PAD)
        self.tgt=nn.Embedding(n_tgt,D,padding_idx=PAD)
        self.encoder=nn.ModuleList([BiLayer(D),BiLayer(2*D)])
        self.bridge=nn.ModuleList([nn.Linear(2*D,D) for _ in range(2)])
        self.project=nn.Linear(2*D,D)
        self.mem_norm=nn.LayerNorm(D)
        self.decoder=nn.ModuleList([UniLayer(),UniLayer()])
        self.query_norm=nn.LayerNorm(D)
        self.query=nn.Linear(D,D,bias=False)
        self.key=nn.Linear(D,D,bias=False)
        self.combine=nn.Linear(3*D,D)
        self.norm=nn.LayerNorm(D)
        self.dropout=nn.Dropout(.1)
        for tab in [self.src,self.tgt]:
            nn.init.normal_(tab.weight,std=D**-.5)
            with torch.no_grad():tab.weight[PAD].zero_()
        for mod in [self.project,self.query,self.key,self.combine,*self.bridge]:
            nn.init.xavier_uniform_(mod.weight)
            if mod.bias is not None:nn.init.zeros_(mod.bias)
        for mod in [*self.encoder,*self.decoder]:
            nn.init.uniform_(mod.inp.weight,-D**-.5,D**-.5)
            nn.init.zeros_(mod.inp.bias)
        for mod in self.decoder:nn.init.zeros_(mod.recur.bias)
    def encode(self,s):
        mask=s.ne(PAD).unsqueeze(-1).float()
        ends=s.eq(EOS).unsqueeze(-1).float()
        x=self.src(s)*16
        states=[]
        for layer,bridge in zip(self.encoder,self.bridge):
            x,last=layer(self.dropout(x),mask,ends)
            states.append(bridge(last).tanh())
        mem=self.mem_norm(self.project(x))*mask
        return (self.key(mem).transpose(1,2).contiguous(),mem,(1-mask.transpose(1,2))*-1e9),states
    def predict(self,out,emb,bank):
        keys,mem,mask=bank
        q=self.query(self.query_norm(out))
        attention=torch.softmax(torch.bmm(q,keys)/16.+mask,-1)
        c=torch.bmm(self.dropout(attention),mem)
        z=self.combine(torch.cat((out,c,emb),-1))
        return F.linear(self.dropout(self.norm(torch.tanh(z))),self.tgt.weight)
    def forward(self,s,t):
        bank,states=self.encode(s)
        emb=self.dropout(self.tgt(t)*16)
        x=emb
        for i,layer in enumerate(self.decoder):
            x,_=layer(x,states[i])
            if i==0:x=self.dropout(x)
        return self.predict(x,emb,bank)
    def start(self,source,beam):
        bank,states=self.encode(source)
        return [repeat(x,beam) for x in bank],[repeat(x,beam) for x in states]
    def step(self,ids,offset,bank,states):
        emb=self.tgt(ids)*16
        x=emb
        hidden=[]
        for layer,h in zip(self.decoder,states):
            x=layer.step(x,h)
            hidden.append(x)
        return self.predict(x.unsqueeze(1),emb.unsqueeze(1),bank)[:,0],hidden
