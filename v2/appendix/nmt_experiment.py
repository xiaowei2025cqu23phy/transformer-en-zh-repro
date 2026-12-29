"""Run from v2 on an Ascend 910B3. No torch.nn.Transformer, pretrained weights or CPU training."""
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
from network import Translator,smooth_loss,translate,WIDTH,HEADS,INNER,DEPTH,DROP
from scoring import score,rescore

MODELS = {os.environ["NMT_APPENDIX"]:True}
RUNS = ROOT/"runs"
CHECK = ROOT/"checks"
LOCK = ROOT/"locked.json"
SRC = ("corpus.py","network.py","scoring.py","nmt_experiment.py")
HP = dict(seed=2026,encoder_layers=DEPTH,decoder_layers=DEPTH,d_model=WIDTH,heads=HEADS,ffn=INNER,
          dropout=DROP,norm="Post-LN",activation="ReLU",target_weights_tied=True,pretrained=False,
          batch=128,adam_betas=[0.9,0.98],adam_eps=1e-9,peak_lr=0.0012,warmup_steps=600,
          lr_schedule="peak * min(step / warmup, sqrt(warmup / step))",clip_norm=1.,label_smoothing=0.1,
          min_epochs=18,max_epochs=18,patience=6,selection="highest unrounded dev corpus BLEU, earliest tie",
          precision="float32",device="npu:0",decode_batch=256,beam=4,length_penalty=0.8,max_output=48,
          blocked=["<pad>","<bos>","<unk>"],score="character BLEU-4, SacreBLEU 2.5.1, tokenize none, variable references",
          variant=os.environ["NMT_APPENDIX"],scope="dev only; best within epochs 1..18",
          position_type="learnable shared sinusoid-initialized" if os.environ["NMT_APPENDIX"]=="可学习位置" else "fixed sinusoid",
          scaled_dot_product=os.environ["NMT_APPENDIX"]!="不缩放点积")

def script_hashes():
    return {f:sha(ROOT/f) for f in SRC}

def setup():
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
               command=shlex.join(["python","-u",*sys.argv]),cwd=str(ROOT),scripts=script_hashes())
    assert not env["hf32_matmul"] and not env["hf32_conv"]
    return env

def sync():
    torch.npu.synchronize()

def make_model(voc, positions):
    seed=HP["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    net=Translator(len(voc["en"]),len(voc["zh"]),positions)
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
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
    # No test paths accessed during fitting, including the benchmark.
    audit=load(DATA/"audit.json")
    assert audit["parser_sha256"]==sha(ROOT/"corpus.py")
    assert sha(DATA/"vocab.json")==audit["vocab_sha256"]
    assert sha(DATA/"tokenizer.json")==audit["tokenizer_sha256"]
    train=read("train")
    voc=load(DATA/"vocab.json")
    assert vocab(train)==voc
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

@torch.no_grad()
def checks(net,examples):
    net.eval()
    src,tgt,_=batch(examples,[0,1,2,3])
    prefix=tgt[:,:4].contiguous()
    base,weights=net(src,prefix,True)
    modified=prefix.clone()
    modified[:,-1]=7
    causal_diff=(base[:,:-1]-net(src,modified)[:,:-1]).abs().max().item()
    src2=torch.cat([src,torch.zeros_like(src[:,:3])],1)
    pad_diff=(base-net(src2,prefix)).abs().max().item()
    memory,mask=net.encode(src)
    cached=[layer.cross_attn.project(memory) for layer in net.dec]
    old=[None]*DEPTH
    outs=[]
    for step in range(prefix.size(1)):
        one,attention,old=net.decode_step(prefix[:,step:step+1].contiguous(),step,cached,mask,old)
        outs.append(one)
    step_diff=(base-torch.stack(outs,1)).abs().max().item()
    weight_diff=(weights[:,:,-1:]-attention).abs().max().item()
    mass_error=(weights.sum(-1)-1).abs().max().item()
    swap=src.clone()
    swap[:,1]=src[:,2]
    swap[:,2]=src[:,1]
    with_position=(net(src,prefix)-net(swap,prefix)).abs().max().item()
    net.positions=False
    without_position=(net(src,prefix)-net(swap,prefix)).abs().max().item()
    net.positions=True
    # Small independent reference calculation only, no CPU optimizer or training.
    labels=tgt[:,1:5].contiguous()
    ce_ref=torch.nn.functional.cross_entropy(base.cpu().flatten(0,1),labels.cpu().flatten(),ignore_index=PAD,label_smoothing=0.1)
    loss_diff=abs(smooth_loss(base,labels,0.1).item()-ce_ref.item())
    results=dict(causal_diff=causal_diff,source_pad_diff=pad_diff,incremental_diff=step_diff,
                 incremental_attention_diff=weight_diff,attention_mass_error=mass_error,
                 swap_with_position=with_position,swap_without_position=without_position,
                 label_smoothing_diff=loss_diff,output_dtype=str(base.dtype))
    print("correctness",results,flush=True)
    dump(CHECK/"correctness.json",results)
    assert max(causal_diff,pad_diff,step_diff,weight_diff,mass_error,without_position,loss_diff)<0.0003
    assert with_position > 1e-3 and base.dtype==torch.float32
    assert abs(score(["你好中国。","天气不错！"],[["你好中国。"],["今天天气好。","天气不错！"]])["bleu"]-100)<1e-6

def benchmark(env):
    CHECK.mkdir(exist_ok=True)
    dump(CHECK/"bench_env.json",env)
    data,dev,voc=read_fit()
    net,params,init=make_model(voc,True)
    print("params",params,"device",env["device_name"],flush=True)
    checks(net,data)
    net.train()
    opt=adam(net)
    samples=[]
    sync()
    order=batch_order(data,1)
    for i,ids in enumerate(order[:30],1):
        t=perf_counter()
        src,tgt,_=batch(data,ids)
        loss,norm=update(net,opt,src,tgt,i)
        sync()
        elapsed=perf_counter()-t
        samples.append(dict(step=i,seconds=elapsed,batch=len(ids),width=src.size(1),loss=loss.item(),grad_norm=norm.item()))
        print(samples[-1],flush=True)
        assert math.isfinite(loss.item()) and math.isfinite(norm.item())
    # Two real dev batches exercise beam search and character scoring, not for selection.
    met,_,_=evaluate(net,dev[:HP["decode_batch"]*2],voc,trace=True,show=True)
    speed=[x["seconds"] for x in samples[5:]]
    info=dict(steps=samples,mean_after_warmup=float(np.mean(speed)),median_after_warmup=float(np.median(speed)),
              p90_after_warmup=float(np.percentile(speed,90)),per_epoch=len(order),parameters=params,initial=init,
              smoke_dev=met,peak_mib=torch.npu.max_memory_allocated()/2**20,end_utc=now())
    dump(CHECK/"bench.json",info)
    print("bench_done",{k:v for k,v in info.items() if k!="steps"},flush=True)

def snapshot(folder,env,config):
    dump(folder/"config.json",config)
    dump(folder/"env.json",env)
    (folder/"command.txt").write_text(env["command"]+"\n",encoding="utf-8")
    for f in ("vocab.json","tokenizer.json","audit.json"):
        shutil.copyfile(DATA/f,folder/f)
    (folder/"source").mkdir(exist_ok=True)
    for f in SRC:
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
    net,params,init=make_model(voc,MODELS[name])
    config=dict(**HP,positions=MODELS[name],parameters=params,initial_sha256=init,
                source_vocab=len(voc["en"]),target_vocab=len(voc["zh"]),steps_per_epoch=math.ceil(len(data)/HP["batch"]))
    snapshot(folder,env,config)
    opt=adam(net)
    print(now(),name,json.dumps(config,ensure_ascii=False),flush=True)
    history=[]
    if name=="完整":
        baseline,records,_=evaluate(net,dev,voc,show=True)
        dump(folder/"untrained_dev.json",baseline)
        jsonlines(folder/"untrained_dev_predictions.jsonl",records)
        print("untrained_dev",baseline,flush=True)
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
    ap.add_argument("--name",choices=list(MODELS))
    args=ap.parse_args()
    assert not LOCK.exists()
    assert not (DATA/"test.jsonl").exists()
    env=setup()
    if args.operation=="bench":
        benchmark(env)
    else:
        assert args.name==os.environ["NMT_APPENDIX"] and (ROOT/"plan.json").exists()
        fit(args.name,env)

if __name__=="__main__":
    main()
