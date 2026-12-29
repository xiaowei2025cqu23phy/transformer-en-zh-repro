"""Reconstruct the registered batch sequence from stored token lengths, without model inference."""
from pathlib import Path
import hashlib,random,json,math,functools
from corpus import ROOT,DATA,read,sha,load
from audit_results import rows,near

@functools.lru_cache(maxsize=1)
def lengths():
    # EN includes both boundaries. ZH target steps include the termination label.
    return [(len(r["key"].split())+2,len(r["zh"])+1) for r in read("train")]

@functools.lru_cache(maxsize=110)
def expected(seed,epoch,bs):
    sizes=lengths()
    gen=random.Random(seed+epoch)
    ids=list(range(len(sizes)))
    gen.shuffle(ids)
    pools=[ids[j:j+bs*20] for j in range(0,len(ids),bs*20)]
    order=[]
    for pool in pools:
        pool.sort(key=lambda i:max(sizes[i]))
        order.extend(pool[j:j+bs] for j in range(0,len(pool),bs))
    gen.shuffle(order)
    assert sorted(i for b in order for i in b)==list(range(len(sizes)))
    digest=hashlib.sha256(json.dumps(order,separators=(",",":")).encode()).hexdigest()
    return digest,[(len(b),sum(sizes[i][1] for i in b)) for b in order]

def verify_training(folder,epochs):
    cfg=load(folder/"config.json")
    timing=load(folder/"timing.json")
    history=load(folder/"dev_history.json")
    steps=rows(folder/"train.jsonl")
    assert timing["epochs"]==len(history)==epochs
    assert cfg["batch"]==128 and cfg["steps_per_epoch"]==200
    assert len(steps)==epochs*cfg["steps_per_epoch"]
    assert timing["checkpoint_sha256"]==sha(folder/"best.pt")
    assert all(sha(folder/f)==sha(DATA/f) for f in ["audit.json","vocab.json","tokenizer.json"])
    assert cfg["pretrained"] is False and cfg["precision"]=="float32"
    env=load(folder/"env.json")
    assert "910B3" in env["device_name"] and env["dtype"]=="torch.float32"
    assert not (env["hf32_conv"] or env["hf32_matmul"] or env["amp"])
    assert env["sacrebleu"]=="2.5.1" and (folder/"command.txt").read_text(encoding="utf8").strip()==env["command"]
    assert all(sha(folder/"source"/k)==v for k,v in env["scripts"].items())
    total=0
    prev=env["start_utc"]
    for e,h in enumerate(history,1):
        digest,order=expected(cfg["seed"],e,cfg["batch"])
        assert h["order_sha256"]==digest and h["epoch"]==e and h["step"]==e*len(order)
        assert prev<h["finished_utc"]<=timing["end_utc"]
        prev=h["finished_utc"]
        assert h["dev_bleu"]==h["dev"]["bleu"] and h["dev"]["sentences"]==3078
        nt=0
        loss=0.
        for j,(count,tokens) in enumerate(order,1):
            step=steps[total]
            total+=1
            assert (step["epoch"],step["batch"],step["step"],step["examples"],step["targets"])==(e,j,total,count,tokens)
            assert all(math.isfinite(step[k]) for k in ["loss","grad_norm","lr"])
            ratio=total/cfg["warmup_steps"]
            near(step["lr"],cfg["peak_lr"]*min(ratio,ratio**(-.5)),1e-12)
            nt+=tokens
            loss+=step["loss"]*tokens
        assert nt==h["targets"] and h["lr"]==step["lr"]
        near(loss/nt,h["train_loss"])
    near(sum(r["train_seconds"] for r in history),timing["train_seconds"])
    near(sum(r["dev"]["score_seconds"]+r["dev"]["inference_seconds"] for r in history),timing["dev_seconds"])
    win=max(history,key=lambda r:r["dev_bleu"])
    assert timing["best_epoch"]==win["epoch"] and timing["best_dev_bleu"]==win["dev_bleu"]
    assert timing["best_step"]==win["step"] and timing["best_lr"]==win["lr"]
    assert load(folder/"dev_metrics.json")==dict(**win["dev"],epoch=win["epoch"],step=win["step"],lr=win["lr"])
    return dict(verified_steps=total,verified_orders=epochs,examples=len(lengths())*epochs,train_tokens=sum(r["targets"] for r in history))

def inspect_state(folder,net):
    import torch
    ck=torch.load(folder/"best.pt",weights_only=True,map_location="cpu",mmap=True)
    cfg=load(folder/"config.json")
    t=load(folder/"timing.json")
    assert ck["config"]==cfg and ck["vocab_sha256"]==sha(DATA/"vocab.json")
    for k in ("epoch","step","dev_bleu","lr"):
        assert ck[k]==t["best_"+k]
    result=net.load_state_dict(ck["state_dict"],strict=True,assign=True)
    assert not result.missing_keys and not result.unexpected_keys
    assert all(p.dtype==torch.float32 and torch.isfinite(p).all().item() for p in net.parameters())
    count=sum(p.numel() for p in net.parameters())
    assert count==cfg["parameters"]
    return dict(parameters=count,strict_load=True,dtype="float32",finite=True,tensors=len(ck["state_dict"]),
                path=(folder/"best.pt").relative_to(ROOT).as_posix(),bytes=(folder/"best.pt").stat().st_size,sha256=sha(folder/"best.pt"))
