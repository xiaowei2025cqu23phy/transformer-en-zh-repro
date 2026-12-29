"""One joint lock for the new models. No access to the main test predictions or checkpoints."""
import argparse,sys,json,shlex
from time import perf_counter
from pathlib import Path
import torch
from corpus import ROOT,DATA,load,sha,dump,now,group,read,jsonlines,DEMO,POSITIONS
from engine import PLAN,HP,MODEL_NAMES,RUNS,CHECK,LOCK,make_model,setup,script_hashes,evaluate,arch
from scoring import rescore

def exclusive(path,data):
    with path.open("x",encoding="utf8",newline="\n") as file:
        json.dump(data,file,ensure_ascii=False,indent=2,allow_nan=False)
        file.write("\n")

def match_sources(name):
    folder=RUNS/name
    hashes=script_hashes(name)
    assert load(folder/"env.json")["scripts"]==hashes
    assert all(sha(folder/"source"/file)==h for file,h in hashes.items())
    return hashes

def lock():
    assert not (DATA/"test.jsonl").exists() and not LOCK.exists()
    assert not (CHECK/"test_started.json").exists()
    assert PLAN["main_lock_sha256"]==sha(ROOT.parent/"locked.json")
    for f,h in PLAN["data_sha256"].items():
        if f!="test.jsonl":assert sha(DATA/f)==h
    dev=group(read("val"))
    voc=load(DATA/"vocab.json")
    orders=[]
    chosen={}
    for name in MODEL_NAMES:
        folder=RUNS/name
        assert (folder/"train.log").exists()
        assert not list(folder.glob("test_*"))
        cfg=load(folder/"config.json")
        timing=load(folder/"timing.json")
        history=load(folder/"dev_history.json")
        assert len(history)==timing["epochs"]==HP["max_epochs"]
        assert all(r["epoch"]==i and r["step"]==i*HP["steps_per_epoch"] and r["dev"]["sentences"]==len(dev) for i,r in enumerate(history,1))
        orders.append([r["order_sha256"] for r in history])
        winner=max(history,key=lambda h:h["dev_bleu"])
        assert winner["epoch"]==timing["best_epoch"]
        env=load(folder/"env.json")
        assert PLAN["created_utc"]<env["start_utc"]<timing["end_utc"]
        assert cfg["plan_sha256"]==sha(ROOT/"plan.json")
        assert all(cfg[k]==v for k,v in {**HP,**PLAN["models"][name]}.items())
        assert sha(folder/"best.pt")==timing["checkpoint_sha256"]
        assert sha(folder/"vocab.json")==sha(DATA/"vocab.json")
        assert sha(folder/"tokenizer.json")==sha(DATA/"tokenizer.json")
        ck=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
        assert ck["config"]==cfg and ck["epoch"]==winner["epoch"] and ck["dev_bleu"]==winner["dev_bleu"]
        assert ck["step"]==winner["step"] and ck["lr"]==winner["lr"]
        assert ck["vocab_sha256"]==sha(DATA/"vocab.json")
        net=arch(name)(len(voc["en"]),len(voc["zh"]))
        net.load_state_dict(ck["state_dict"],strict=True)
        assert sum(p.numel() for p in net.parameters())==cfg["parameters"]
        assert all(p.dtype==torch.float32 and torch.isfinite(p).all() for p in net.parameters())
        records=[json.loads(line) for line in (folder/"dev_predictions.jsonl").read_text(encoding="utf8").splitlines()]
        assert len(dev)==len(records) and all(all(r[k]==v for k,v in g.items()) for r,g in zip(records,dev))
        assert abs(rescore(records)["bleu"]-winner["dev_bleu"])<1e-8
        print("dev verified",name,winner["epoch"],winner["dev_bleu"],flush=True)
        tracked={f:sha(folder/f) for f in ("best.pt","config.json","env.json","vocab.json","tokenizer.json","audit.json","train.log","train.jsonl","dev_history.json","dev_metrics.json","dev_predictions.jsonl","timing.json")}
        chosen[name]=dict(epoch=ck["epoch"],best_sha256=tracked["best.pt"],bytes=(folder/"best.pt").stat().st_size,
          step=ck["step"],lr=ck["lr"],dev_bleu=ck["dev_bleu"],files=tracked,scripts=match_sources(name),parameters=cfg["parameters"])
    assert orders[0]==orders[1]
    record=dict(command=shlex.join(["python","-u",*sys.argv]),plan_sha256=sha(ROOT/"plan.json"),
        main_lock_sha256=PLAN["main_lock_sha256"],test_sha256=PLAN["data_sha256"]["test.jsonl"],
        test_absent_from_classics=True,selection=HP["selection"],matched_order_epochs=len(orders[0]),example_ids=POSITIONS,demo=DEMO,
        evaluation_sha256=sha(__file__),models=chosen,locked_utc=now())
    exclusive(LOCK,record)
    print("LOCK_SHA256",sha(LOCK),flush=True)

def test(digest):
    assert not (CHECK/"test_started.json").exists()
    assert LOCK.is_file() and sha(LOCK)==digest
    record=load(LOCK)
    assert record["main_lock_sha256"]==sha(ROOT.parent/"locked.json")
    assert record["plan_sha256"]==sha(ROOT/"plan.json")
    assert record["evaluation_sha256"]==sha(__file__)
    assert record["test_sha256"]==sha(DATA/"test.jsonl")==PLAN["data_sha256"]["test.jsonl"]
    for f,h in PLAN["data_sha256"].items():assert sha(DATA/f)==h
    for name in MODEL_NAMES:
        model=record["models"][name]
        assert match_sources(name)==model["scripts"]
        folder=RUNS/name
        assert all(sha(folder/f)==h for f,h in model["files"].items())
        assert not list(folder.glob("test_*"))
    envs={n:setup(n) for n in MODEL_NAMES}
    groups=group(read("test"))
    assert len(groups)==PLAN["splits"]["test"]["groups"]==len({r["key"] for r in groups})
    assert sum(len(row["refs"]) for row in groups)==PLAN["splits"]["test"]["distinct_refs"]
    weights={}
    voc=load(DATA/"vocab.json")
    for name in MODEL_NAMES:
        net,params,initial=make_model(voc,name)
        checkpoint=torch.load(RUNS/name/"best.pt",map_location="cpu",weights_only=True)
        assert checkpoint["config"]["initial_sha256"]==initial
        assert checkpoint["config"]==load(RUNS/name/"config.json") and checkpoint["epoch"]==record["models"][name]["epoch"]
        net.load_state_dict(checkpoint["state_dict"],strict=True)
        weights[name]=net
    exclusive(CHECK/"test_started.json",dict(started_utc=now(),lock_sha256=digest,command=envs["GRU"]["command"],test_sha256=record["test_sha256"]))
    out={}
    for name in MODEL_NAMES:
        folder=RUNS/name
        model=record["models"][name]
        begin=now()
        start=perf_counter()
        print(begin,name,"final test",len(groups),flush=True)
        metrics,rows,_=evaluate(weights[name],groups,voc,trace=False,show=True)
        jsonlines(folder/"test_predictions.jsonl",rows)
        metrics.update(started_utc=begin,ended_utc=now(),lock_sha256=digest,best_epoch=model["epoch"],checkpoint_sha256=model["best_sha256"],
             test_sha256=record["test_sha256"],predictions_sha256=sha(folder/"test_predictions.jsonl"),wall_seconds=perf_counter()-start)
        dump(folder/"test_env.json",envs[name])
        dump(folder/"test_metrics.json",metrics)
        out[name]=metrics
        print("FINAL",name,metrics,flush=True)
    dump(CHECK/"test_done.json",dict(finished_utc=now(),lock_sha256=digest,models=out))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("operation",choices=("lock","test"))
    p.add_argument("digest",nargs="?")
    opt=p.parse_args()
    torch.set_num_threads(2)
    if opt.operation=="lock":lock()
    else:test(opt.digest)
