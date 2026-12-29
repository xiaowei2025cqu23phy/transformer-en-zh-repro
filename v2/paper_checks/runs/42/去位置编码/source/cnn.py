"""A genuine convolutional encoder and causal convolutional decoder, each with four GLU blocks.
Time-shared 3x256 windows + Linear implement Conv1d without a lower-precision fused operator.
The incremental path caches only the last two layer inputs and tests against the full convolution.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from corpus import PAD
from beam import repeat

D=256
K=3
LAYERS=4

def sinusoid():
    idx=torch.arange(128,dtype=torch.float32).unsqueeze(1)
    freq=torch.exp(torch.arange(0,D,2)*(-math.log(10000.)/D))
    result=torch.zeros(128,D)
    result[:,0::2]=torch.sin(idx*freq)
    result[:,1::2]=torch.cos(idx*freq)
    return result.unsqueeze(0)

class Window(nn.Module):
    def __init__(self,causal):
        super().__init__()
        self.causal=causal
        self.proj=nn.Linear(K*D,2*D)
        nn.init.xavier_uniform_(self.proj.weight,gain=1.25)
        nn.init.zeros_(self.proj.bias)
    def forward(self,x):
        # Each output position uses just three local time slices. No future target context.
        n=x.size(1)
        padded=F.pad(x,(0,0,2,0) if self.causal else (0,0,1,1))
        patches=torch.cat([padded[:,j:j+n] for j in range(K)],-1)
        content,gate=self.proj(patches).chunk(2,-1)
        return content*torch.sigmoid(gate)
    def step(self,x,cached):
        triple=torch.cat((cached,x),1)
        content,gate=self.proj(triple.reshape(x.size(0),1,3*D)).chunk(2,-1)
        return content*torch.sigmoid(gate),triple[:,1:].contiguous()

class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=Window(False)
        self.norm=nn.LayerNorm(D)
        self.drop=nn.Dropout(.1)
    def forward(self,x,valid):
        x=self.norm(x+self.drop(self.conv(x)))
        # Zero source padding before the next convolution, including after LayerNorm and biases.
        return x*valid

class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=Window(True)
        self.norm1=nn.LayerNorm(D)
        self.norm2=nn.LayerNorm(D)
        self.q=nn.Linear(D,D,bias=False)
        self.k=nn.Linear(D,D,bias=False)
        nn.init.xavier_uniform_(self.q.weight)
        nn.init.xavier_uniform_(self.k.weight)
        self.drop=nn.Dropout(.1)
    def keys(self,memory):
        return self.k(memory).transpose(1,2).contiguous()
    def attend(self,x,memory,mask,keys):
        att=torch.softmax(torch.bmm(self.q(x),keys)/16.+mask,-1)
        context=torch.bmm(self.drop(att),memory)
        return self.norm2(x+self.drop(context))
    def forward(self,x,memory,mask):
        x=self.norm1(x+self.drop(self.conv(x)))
        return self.attend(x,memory,mask,self.keys(memory))
    def step(self,x,memory,mask,keys,cache):
        update,new=self.conv.step(x,cache)
        x=self.norm1(x+update)
        return self.attend(x,memory,mask,keys),new

class Translator(nn.Module):
    def __init__(self,n_src,n_tgt):
        super().__init__()
        self.src=nn.Embedding(n_src,D,padding_idx=PAD)
        self.tgt=nn.Embedding(n_tgt,D,padding_idx=PAD)
        self.encoder=nn.ModuleList(EncoderLayer() for _ in range(LAYERS))
        self.decoder=nn.ModuleList(DecoderLayer() for _ in range(LAYERS))
        self.register_buffer("pe",sinusoid(),persistent=False)
        self.drop=nn.Dropout(.1)
        for table in [self.src,self.tgt]:
            nn.init.normal_(table.weight,mean=0,std=D**-.5)
            with torch.no_grad():table.weight[PAD].zero_()
    def embed(self,table,ids,index=0):
        return self.drop(table(ids)*16+self.pe[:,index:index+ids.size(1)])
    def encode(self,s):
        valid=s.ne(PAD).unsqueeze(-1).float()
        x=self.embed(self.src,s)*valid
        for layer in self.encoder:x=layer(x,valid)
        return x,(1-valid.transpose(1,2))*-1.e9
    def forward(self,s,t):
        memory,mask=self.encode(s)
        x=self.embed(self.tgt,t)
        for layer in self.decoder:x=layer(x,memory,mask)
        return F.linear(x,self.tgt.weight)
    def start(self,source,beam):
        memory,mask=self.encode(source)
        keys=[repeat(layer.keys(memory),beam) for layer in self.decoder]
        buf=memory.new_zeros((source.size(0)*beam,K-1,D))
        return (repeat(memory,beam),repeat(mask,beam),keys),[buf]*LAYERS
    def step(self,ids,offset,bank,states):
        memory,mask,keys=bank
        x=self.embed(self.tgt,ids.unsqueeze(1),offset)
        new=[]
        for layer,k,old in zip(self.decoder,keys,states):
            x,b=layer.step(x,memory,mask,k,old)
            new.append(b)
        return F.linear(x[:,0],self.tgt.weight),new
