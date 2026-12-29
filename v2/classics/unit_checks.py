"""Tiny numerical comparators only. The control calculations don't update parameters."""
from __future__ import annotations
import torch
import torch.nn.functional as F
from beam import smooth_loss
from corpus import PAD
def delta(a,b):return (a.detach().cpu()-b.detach().cpu()).abs().max().item()

def compare_recurrent(net):
    from torch import nn
    torch.manual_seed(123)
    x=torch.randn(3,6,256)
    probe=torch.randn(3,6,512)
    xn=x.to("npu:0").requires_grad_()
    layer=net.encoder[0]
    actual,_=layer(xn,xn.new_ones(3,6,1),xn.new_ones(3,6,1))
    (actual*probe.to("npu:0")).sum().backward()
    cpu=nn.GRU(256,256,bidirectional=True,batch_first=True)
    with torch.no_grad():
        for j,s in enumerate(["","_reverse"]):
            getattr(cpu,"weight_ih_l0"+s).copy_(layer.inp.weight.cpu().chunk(2,0)[j])
            getattr(cpu,"bias_ih_l0"+s).copy_(layer.inp.bias.cpu().chunk(2,0)[j])
            getattr(cpu,"weight_hh_l0"+s).copy_(layer.recur[j].T.cpu())
            getattr(cpu,"bias_hh_l0"+s).copy_(layer.bias[j,0].cpu())
    x.requires_grad_()
    expected,_=cpu(x)
    (expected*probe).sum().backward()
    grad=torch.stack([cpu.weight_hh_l0.grad.T,cpu.weight_hh_l0_reverse.grad.T])
    return dict(gru_output=delta(actual,expected),gru_input_grad=delta(xn.grad,x.grad),gru_recurrent_grad=delta(layer.recur.grad,grad))

def compare_convolution(net):
    torch.manual_seed(123)
    tests={}
    for side,layer,left in [("encoder",net.encoder[0].conv,False),("decoder",net.decoder[0].conv,True)]:
        x=torch.randn(3,6,256)
        xn=x.to("npu:0").requires_grad_()
        actual=layer(xn)
        probe=torch.randn(3,6,256)
        (actual*probe.to("npu:0")).sum().backward()
        x.requires_grad_()
        linear=layer.proj
        w=linear.weight.detach().cpu().reshape(512,3,256).transpose(1,2).contiguous().requires_grad_()
        inp=F.pad(x.transpose(1,2),(2,0) if left else (1,1))
        expected=F.glu(F.conv1d(inp,w,linear.bias.detach().cpu()),dim=1).transpose(1,2)
        (expected*probe).sum().backward()
        tests[side+"_output"]=delta(actual,expected)
        tests[side+"_input_grad"]=delta(xn.grad,x.grad)
        tests[side+"_weight_grad"]=delta(linear.weight.grad,w.grad.transpose(1,2).reshape(512,768))
    return tests

def checks(net,name,inputs):
    net.eval()
    results=compare_recurrent(net) if name=="GRU" else compare_convolution(net)
    net.zero_grad(set_to_none=True)
    src,tgt=inputs
    with torch.no_grad():
        prefix=tgt[:,:5].contiguous()
        base=net(src,prefix)
        assert base.dtype==torch.float32
        modified=prefix.clone()
        modified[:,-1]=17
        results["causal"]=delta(base[:,:-1],net(src,modified)[:,:-1])
        src2=torch.cat((src,src.new_zeros(src.size(0),3)),1)
        results["source_pad"]=delta(base,net(src2,prefix))
        bank,state=net.start(src,1)
        ys=[]
        for j in range(prefix.shape[1]):
            value,state=net.step(prefix[:,j].contiguous(),j,bank,state)
            ys.append(value)
        results["incremental"]=delta(base,torch.stack(ys,1))
        y=tgt[:,1:6].contiguous()
        ce=F.cross_entropy(base.cpu().flatten(0,1),y.cpu().flatten(),ignore_index=PAD,label_smoothing=.1)
        results["smoothed_loss"]=delta(ce,smooth_loss(base,y))
    print("correctness",results,flush=True)
    assert max(results.values())<3e-4,results
    return results
