"""Train the registered GRU and CNN on the same 910B3 with the original minibatch and decoding protocol."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import platform
import random
import shlex
import shutil
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import sacrebleu
import torch

from corpus import (ROOT,DATA,read,vocab,group,encode,sha,now,load,dump,jsonlines,
                    PAD,BOS,EOS,UNK,DEMO,POSITIONS,EXAMPLE_RULE)
from beam import smooth_loss,translate
from scoring import score,rescore
PLAN=load(ROOT/"plan.json")
MODEL_NAMES=tuple(PLAN["models"].keys())
RUNS=ROOT/"runs"
CHECK=ROOT/"checks"
LOCK=ROOT/"locked.json"
HP=PLAN["hyperparameters"]
def sources(name):
    return ("corpus.py","scoring.py","beam.py","engine.py","unit_checks.py",name.lower()+".py","run.sh","plan.json")
def script_hashes(name):
    return {f:sha(ROOT/f) for f in sources(name)}
def arch(name):
    if name=="GRU":
        from gru import Translator
    elif name=="CNN":
        from cnn import Translator
    else:raise ValueError(name)
    return Translator
def setup(name):
    import torch_npu
    torch.set_num_threads(2)
    assert sacrebleu.__version__=="2.5.1"
    assert torch.npu.is_available()
    torch.npu.set_device(HP["device"])
    torch.npu.matmul.allow_hf32=False
    torch.npu.conv.allow_hf32=False
    torch.set_default_dtype(torch.float32)
    device_name=torch.npu.get_device_name(0)
    assert "910B3" in device_name, device_name
    env = dict(start_utc=now(),python=sys.version,platform=platform.platform(),machine=platform.machine(),
               torch=str(torch.__version__),torch_npu=str(torch_npu.__version__),numpy=np.__version__,
               sacrebleu=sacrebleu.__version__,device_name=device_name,device=HP["device"],
               cann=os.getenv("ASCEND_HOME_PATH"),hf32_matmul=bool(torch.npu.matmul.allow_hf32),
               hf32_conv=bool(torch.npu.conv.allow_hf32),dtype=str(torch.get_default_dtype()),amp=False,
               command=shlex.join(["python","-u",*sys.argv]),cwd=str(ROOT),scripts=script_hashes(name),model=name)
    assert not env["hf32_matmul"] and not env["hf32_conv"]
    return env

def sync():
    torch.npu.synchronize()

def make_model(voc, name):
    seed=HP["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    net=arch(name)(len(voc["en"]),len(voc["zh"]))
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert params==PLAN["models"][name]["parameters"],params
    initial=hashlib.sha256()
    for name,p in net.named_parameters():
        initial.update(name.encode("utf-8"))
        initial.update(p.detach().cpu().numpy().tobytes())
    net=net.to(HP["device"])
    assert all(p.dtype==torch.float32 and p.device.type=="npu" for p in net.parameters())
    return net,params,initial.hexdigest()

def indexes(voc):
    return {k:{t:i for i,t in enumerate(v)} for k,v in voc.items()}

def read_fit():
    assert not (DATA/"test.jsonl").exists()
    for f,h in PLAN["data_sha256"].items():
        if f!="test.jsonl":assert sha(DATA/f)==h,f
    # No test paths accessed during fitting, including the benchmark.
    audit=load(DATA/"audit.json")
    assert audit["parser_sha256"]==sha(ROOT/"corpus.py")
    assert sha(DATA/"vocab.json")==audit["vocab_sha256"]
    assert sha(DATA/"tokenizer.json")==audit["tokenizer_sha256"]
    train=read("train")
    voc=load(DATA/"vocab.json")
    assert len(voc["en"])==HP["source_vocab"] and len(voc["zh"])==HP["target_vocab"]
    ids=indexes(voc)
    examples=[(encode(r["key"].split(),ids["en"]),encode(r["zh"],ids["zh"])) for r in train]
    dev=group(read("val"))
    assert len(dev)==audit["splits"]["val"]["groups"]
    return examples,dev,voc

def batch_order(data,epoch):
    rng=random.Random(HP["seed"]+epoch)
    ids=list(range(len(data)))
    rng.shuffle(ids)
    size=HP["batch"]
    order=[]
    # Shuffle within length pools and then shuffle the batches. No rows dropped.
    for j in range(0,len(ids),size*20):
        pool=ids[j:j+size*20]
        pool.sort(key=lambda i:max(len(data[i][0]),len(data[i][1])-1))
        order.extend(pool[i:i+size] for i in range(0,len(pool),size))
    rng.shuffle(order)
    assert sorted(i for batch in order for i in batch)==list(range(len(data)))
    return order

def pad(seqs,width=None):
    width = width if width is not None else max(map(len,seqs))
    x=np.full((len(seqs),width),PAD,dtype=np.int64)
    for j,s in enumerate(seqs):
        x[j,:len(s)]=s
    return torch.from_numpy(x).to(HP["device"])

def batch(data,ids):
    src,tgt=zip(*(data[i] for i in ids))
    n=max(max(map(len,src)),max(map(len,tgt))-1)
    width=next(w for w in (8,12,16,20,24,32,48,64,128) if w>=n)
    return pad(src,width),pad(tgt,width+1),sum(len(y)-1 for y in tgt)

def lr(step):
    ratio=step/HP["warmup_steps"]
    return HP["peak_lr"]*min(ratio,ratio**-0.5)

def adam(model):
    return torch.optim.Adam(model.parameters(),lr=lr(1),betas=tuple(HP["adam_betas"]),eps=HP["adam_eps"],foreach=False)

def update(net,opt,src,tgt,step):
    for param in opt.param_groups:
        param["lr"]=lr(step)
    opt.zero_grad(set_to_none=True)
    scores=net(src,tgt[:,:-1].contiguous())
    loss=smooth_loss(scores,tgt[:,1:].contiguous(),HP["label_smoothing"])
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),HP["clip_norm"],foreach=False)
    opt.step()
    return loss.detach(),norm.detach()

@torch.no_grad()
def evaluate(net,groups,voc,trace=False,show=False):
    net.eval()
    ids=indexes(voc)["en"]
    sync()
    start=perf_counter()
    encoded=[encode(r["key"].split(),ids) for r in groups]
    ix=sorted(range(len(groups)),key=lambda i:len(encoded[i]))
    records=[None]*len(groups)
    attention={}
    b=HP["decode_batch"]
    for j in range(0,len(ix),b):
        indices=ix[j:j+b]
        src=pad([encoded[i] for i in indices])
        decoded=translate(net,src,beam=HP["beam"],alpha=HP["length_penalty"],max_len=HP["max_output"],trace=trace)
        for i,(tokens,ended,cross) in zip(indices,decoded):
            pred="".join(voc["zh"][t] for t in tokens)
            records[i]=dict(id=i+1,**groups[i],prediction=pred,generated_ids=tokens,
                            stopped_by_limit=not ended,source_unk=encoded[i].count(UNK))
            if trace:
                attention[str(i+1)] = cross[:,:len(encoded[i])].copy()
        if show and (j==0 or (j//b+1)%4==0):
            print(f"decode {j+len(indices)}/{len(groups)} elapsed={perf_counter()-start:.3f}s",flush=True)
    sync()
    inference=perf_counter()-start
    eval_start=perf_counter()
    metrics=rescore(records)
    metrics.update(inference_seconds=inference,score_seconds=perf_counter()-eval_start,
                   limit_reached=sum(int(r["stopped_by_limit"]) for r in records))
    return metrics,records,attention

def benchmark(name,env):
    from unit_checks import checks
    CHECK.mkdir(exist_ok=True)
    dump(CHECK/(name+"_bench_env.json"),env)
    data,dev,voc=read_fit()
    net,params,init=make_model(voc,name)
    print("params",params,"device",env["device_name"],flush=True)
    tests=checks(net,name,batch(data,[0,1,2,3])[:2])
    dump(CHECK/(name+"_correctness.json"),tests)
    net.train()
    opt=adam(net)
    samples=[]
    sync()
    order=batch_order(data,1)
    for i,ids in enumerate(order[:8],1):
        t=perf_counter()
        src,tgt,_=batch(data,ids)
        loss,norm=update(net,opt,src,tgt,i)
        sync()
        samples.append(dict(step=i,seconds=perf_counter()-t,batch=len(ids),width=src.size(1),loss=loss.item(),grad_norm=norm.item()))
        print(samples[-1],flush=True)
        assert math.isfinite(loss.item()) and math.isfinite(norm.item())
    met,_,_=evaluate(net,dev[:HP["decode_batch"]],voc,show=True)
    speed=[x["seconds"] for x in samples[2:]]
    info=dict(steps=samples,mean_after_warmup=float(np.mean(speed)),median_after_warmup=float(np.median(speed)),
        p90_after_warmup=float(np.percentile(speed,90)),per_epoch=len(order),parameters=params,initial=init,
        smoke_dev=met,peak_mib=torch.npu.max_memory_allocated()/2**20,end_utc=now(),checks=tests)
    dump(CHECK/(name+"_bench.json"),info)
    print("bench_done",name,{k:v for k,v in info.items() if k!="steps"},flush=True)

def snapshot(folder,env,config):
    dump(folder/"config.json",config)
    dump(folder/"env.json",env)
    (folder/"command.txt").write_text(env["command"]+"\n",encoding="utf-8")
    for f in ("vocab.json","tokenizer.json","audit.json"):
        shutil.copyfile(DATA/f,folder/f)
    (folder/"source").mkdir(exist_ok=True)
    for f in sources(config["model"]):
        shutil.copyfile(ROOT/f,folder/"source"/f)

def save_checkpoint(net,folder,config,entry):
    temp=folder/"best.pt.tmp"
    ck=dict(state_dict={k:v.detach().cpu() for k,v in net.state_dict().items()},
            config=config,epoch=entry["epoch"],dev_bleu=entry["dev_bleu"],step=entry["step"],
            lr=entry["lr"],vocab_sha256=sha(DATA/"vocab.json"))
    torch.save(ck,temp)
    os.replace(temp,folder/"best.pt")

def fit(name,env):
    assert not LOCK.exists() and not (DATA/"test.jsonl").exists(), "Keep test physically separate until lock."
    folder=RUNS/name
    folder.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    data,dev,voc=read_fit()
    net,params,init=make_model(voc,name)
    config=dict(**HP,**PLAN["models"][name],model=name,initial_sha256=init,plan_sha256=sha(ROOT/"plan.json"))
    assert init==load(CHECK/(name+"_bench.json"))["initial"]
    assert env["scripts"]==load(CHECK/(name+"_bench_env.json"))["scripts"]
    snapshot(folder,env,config)
    opt=adam(net)
    print(now(),name,json.dumps(config,ensure_ascii=False),flush=True)
    history=[]
    best=None
    step=0
    train_start=perf_counter()
    with (folder/"train.jsonl").open("w",encoding="utf-8") as fout:
        for epoch in range(1,HP["max_epochs"]+1):
            net.train()
            sync()
            t=perf_counter()
            order=batch_order(data,epoch)
            order_hash=hashlib.sha256(json.dumps(order,separators=(",",":")).encode()).hexdigest()
            loss_sum,n_tokens=0.,0
            for i,ids in enumerate(order,1):
                step+=1
                src,tgt,n=batch(data,ids)
                loss_tensor,norm_tensor=update(net,opt,src,tgt,step)
                loss=loss_tensor.item()
                norm=norm_tensor.item()
                if not math.isfinite(loss) or not math.isfinite(norm):
                    raise RuntimeError(f"nonfinite at step {step}")
                loss_sum+=loss*n
                n_tokens+=n
                item=dict(epoch=epoch,step=step,batch=i,examples=len(ids),targets=n,loss=loss,lr=lr(step),
                          grad_norm=norm,elapsed_epoch=perf_counter()-t)
                fout.write(json.dumps(item)+"\n")
                if i==1 or i%50==0 or i==len(order):
                    print(now(),name,f"epoch={epoch} batch={i}/{len(order)} loss={loss_sum/n_tokens:.4f} lr={lr(step):.6g} {perf_counter()-t:.2f}s",flush=True)
                    fout.flush()
            sync()
            train_s=perf_counter()-t
            metrics,outputs,_=evaluate(net,dev,voc)
            entry=dict(epoch=epoch,step=step,lr=lr(step),train_loss=loss_sum/n_tokens,targets=n_tokens,
                       train_seconds=train_s,dev_bleu=metrics["bleu"],dev=metrics,order_sha256=order_hash,finished_utc=now())
            history.append(entry)
            if best is None or entry["dev_bleu"]>best["dev_bleu"]:
                best=entry
                save_checkpoint(net,folder,config,entry)
                jsonlines(folder/"dev_predictions.jsonl",outputs)
                dump(folder/"dev_metrics.json",dict(**metrics,epoch=epoch,step=step,lr=lr(step)))
            dump(folder/"dev_history.json",history)
            print(now(),name,f"epoch={epoch} DEV={metrics['bleu']:.5f} best={best['epoch']} train_s={train_s:.3f} dev_s={metrics['inference_seconds']:.3f}",flush=True)
            if epoch>=HP["min_epochs"] and epoch-best["epoch"]>=HP["patience"]:
                break
    timing=dict(epochs=epoch,best_epoch=best["epoch"],best_step=best["step"],best_lr=best["lr"],best_dev_bleu=best["dev_bleu"],
                train_seconds=sum(r["train_seconds"] for r in history),
                dev_seconds=sum(r["dev"]["inference_seconds"]+r["dev"]["score_seconds"] for r in history),
                fit_wall_seconds=perf_counter()-train_start,run_wall_seconds=perf_counter()-start,
                peak_mib=torch.npu.max_memory_allocated()/2**20,end_utc=now(),checkpoint_sha256=sha(folder/"best.pt"),
                bytes=(folder/"best.pt").stat().st_size)
    dump(folder/"timing.json",timing)
    print("fit_done",name,timing,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("operation",choices=["bench","train"])
    ap.add_argument("name",choices=MODEL_NAMES)
    args=ap.parse_args()
    assert not LOCK.exists() and not (DATA/"test.jsonl").exists()
    assert (ROOT/"plan.sha256").read_text(encoding="utf8").split()[0]==sha(ROOT/"plan.json")
    env=setup(args.name)
    if args.operation=="bench":
        benchmark(args.name,env)
    else:
        assert (CHECK/(args.name+"_bench.json")).exists()
        fit(args.name,env)
if __name__=="__main__":main()
