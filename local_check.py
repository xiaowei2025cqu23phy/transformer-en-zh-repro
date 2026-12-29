"""Tiny non-training integrity and architecture tests. No real-language inference or fitting here."""
from pathlib import Path
import time, json, hashlib, math, collections
from corpus import ROOT,DATA,load,dump,sha,now
from scoring import score
t=time.perf_counter()
audit=load(DATA/"audit.json")
voc=load(DATA/"vocab.json")
for k,v in voc.items():
    assert len(v)==len(set(v))==audit["train_vocab"][k]
    assert v[:4]==["<pad>","<bos>","<eos>","<unk>"]
perfect=score(["中国你好！","人都到了。"],[["中国你好！"],["来齐了。","人都到了。"]])
zero=score(["一二三四五"],[["六七八九十"]])
assert abs(perfect["bleu"]-100.)<1e-8 and abs(zero["bleu"])<1e-8
print("Metric controls OK",flush=True)
import torch
from network import Translator,smooth_loss,translate,WIDTH,INNER,HEADS,DEPTH
from nmt_experiment import HP,lr,batch_order
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
def fingerprint(model):
    h=hashlib.sha256()
    for n,p in model.named_parameters():
        h.update(n.encode())
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()
def construct(pos):
    torch.manual_seed(HP["seed"])
    net=Translator(len(voc["en"]),len(voc["zh"]),pos).eval()
    return net
@torch.inference_mode()
def test():
    a=construct(True)
    size=sum(p.numel() for p in a.parameters())
    embed=WIDTH*(len(voc["en"])+len(voc["zh"]))
    attention=4*(WIDTH*WIDTH+WIDTH)
    feed=2*WIDTH*INNER+INNER+WIDTH
    enc=DEPTH*(attention+feed+4*WIDTH)
    dec=DEPTH*(2*attention+feed+6*WIDTH)
    assert size==embed+enc+dec
    initial=fingerprint(a)
    src=torch.tensor([[1,5,10,2,0],[1,7,6,8,2]])
    tgt=torch.tensor([[1,9,7,6],[1,4,6,8]])
    logits,weights=a(src,tgt,True)
    assert logits.shape==(2,4,len(voc["zh"])) and weights.shape==(2,HEADS,4,5)
    assert weights[0,:,:,-1].abs().max().item()==0
    future=tgt.clone()
    future[:,-1]=12
    causality=(logits[:,:-1]-a(src,future)[:,:-1]).abs().max().item()
    assert causality<1e-5
    memory,mask=a.encode(src)
    projected=[layer.cross_attn.project(memory) for layer in a.dec]
    state=[None]*DEPTH
    step_out=[]
    for j in range(tgt.size(1)):
        z,m,state=a.decode_step(tgt[:,j:j+1],j,projected,mask,state)
        step_out.append(z)
    maxdiff=(torch.stack(step_out,dim=1)-logits).abs().max().item()
    assert maxdiff<1e-4
    gold=tgt.clone()
    gold[0,3]=0
    ref=torch.nn.functional.cross_entropy(logits.flatten(0,1),gold.flatten(),ignore_index=0,label_smoothing=.1)
    ls=abs(float(smooth_loss(logits,gold)-ref))
    assert ls < 1e-5
    decoded=translate(a,src,4,.8,5,True)
    trace_diff=0.
    for idx,(ids,ended,att) in enumerate(decoded):
        if not ids:continue
        prefix=torch.tensor([[1]+ids[:-1]])
        _,replayed=a(src[idx:idx+1,:],prefix,True)
        trace_diff=max(trace_diff,(replayed.mean(1)[0]-torch.as_tensor(att)).abs().max().item())
    assert trace_diff<1e-5
    changed=src[:,[0,2,1,3,4]]
    with_position=(a(src,tgt)-a(changed,tgt)).abs().max().item()
    del a
    b=construct(False)
    assert initial==fingerprint(b)
    no_position=(b(src,tgt)-b(changed,tgt)).abs().max().item()
    assert with_position>0.001 and no_position<1e-4
    return dict(parameters=size,embeddings=embed,encoder=enc,decoder=dec,causal_max_abs=causality,
                step_max_abs=maxdiff,beam_attention_max_abs=trace_diff,loss_max_abs=ls,
                source_swap_max_abs_with_position=with_position,source_swap_max_abs_without_position=no_position,
                identical_initialization=True,all_fp32=all(p.dtype==torch.float32 for p in b.parameters()))
result=test()
data_count=audit["splits"]["train"]["pairs"]
order=batch_order([([1,2],[1,2])]*data_count,1)
assert len(order)==math.ceil(data_count/HP["batch"]) and sum(map(len,order))==data_count
assert lr(HP["warmup_steps"])==HP["peak_lr"]>max(lr(1),lr(HP["warmup_steps"]+1))
result.update(utc=now(),note="Unit test on two synthetic arrays, no training, no Tatoeba decoding.",torch=str(torch.__version__),
              training_steps=0,data_decoded=0,batches_per_epoch=len(order),control_perfect=perfect,control_no_match=zero,
              seconds=time.perf_counter()-t,sha256={f:sha(ROOT/f) for f in ["network.py","scoring.py","corpus.py","nmt_experiment.py","local_check.py"]})
dump(ROOT/"artifacts"/"local_check.json",result)
print(json.dumps(result,indent=2))
