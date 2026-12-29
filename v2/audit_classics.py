"""Audit the new joint lock, weights, training and saved output. No decoding or new selection."""
import argparse,sys,json
from pathlib import Path
from audit_training import verify_training,inspect_state
from audit_results import compare,rows,near,slim
from corpus import ROOT,DATA,read,load,group,sha,dump,POSITIONS,DEMO,key
PART=ROOT/"classics"
ART=ROOT/"artifacts"/"classics"
CHECK=PART/"checks"

def verify_sources():
    summary=load(ART/"transfer.json")
    assert sha(CHECK/"remote.sha256")==summary["manifest_sha256"]
    manifest={}
    for line in (CHECK/"remote.sha256").read_text(encoding="utf8").splitlines():
        h,p=line.split("  ",1)
        assert p not in manifest
        manifest[p]=h
    assert manifest.keys()==summary["files"].keys()
    for p,s in summary["files"].items():
        path=PART/p
        assert sha(path)==s["local_sha256"]==s["remote_sha256"]==manifest[p],p
        assert path.stat().st_size==s["bytes"]
    for f in ["gru_start.sha256","cnn_start.sha256"]:
        for line in (CHECK/f).read_text(encoding="utf8").splitlines():
            h,p=line.split("  ",1)
            assert h==sha(PART/p)
    return len(manifest)

def main(check=False):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(PART))
    from gru import Translator as GRU
    from cnn import Translator as CNN
    sources=verify_sources()
    plan=load(PART/"plan.json")
    assert sha(ROOT/"classics_plan.md")==sha(PART/"classics_plan.md")
    lock=load(PART/"locked.json")
    start=load(CHECK/"test_started.json")
    done=load(CHECK/"test_done.json")
    digest=sha(PART/"locked.json")
    assert lock["plan_sha256"]==sha(ROOT/"classics_plan.json")==sha(PART/"plan.json")
    assert lock["main_lock_sha256"]==plan["main_lock_sha256"]==sha(ROOT/"locked.json")
    assert lock["evaluation_sha256"]==sha(PART/"evaluate.py")
    assert lock["test_absent_from_classics"] and lock["test_sha256"]==start["test_sha256"]==sha(DATA/"test.jsonl")
    assert start["lock_sha256"]==done["lock_sha256"]==digest
    assert all(sha(ROOT/f)==h for f,h in plan["main_training_sources"].items())
    assert all(sha(DATA/f)==sha(PART/"data"/f)==h for f,h in plan["data_sha256"].items())
    assert plan["created_utc"]<lock["locked_utc"]<start["started_utc"]<=done["finished_utc"]
    assert lock["example_ids"]==POSITIONS and lock["demo"]==DEMO
    assert (CHECK/"test.log").read_text(encoding="utf8").count(" final test 3010")==2
    assert set(lock["models"])==set(done["models"])=={"GRU","CNN"}
    voc=load(DATA/"vocab.json")
    main=load(ROOT/"artifacts"/"summary.json")["models"]["完整"]
    hp=plan["hyperparameters"]
    assert all(v==main["config"][k] for k,v in hp.items() if k in main["config"] and k not in ("seed","min_epochs","patience"))
    assert hp["seed"]==42 and main["config"]["seed"]==2026
    assert load(ROOT/"runs/完整/test_metrics.json")==main["test"]
    assert sha(ROOT/"runs/完整/best.pt")==main["timing"]["checkpoint_sha256"]
    test=group(read("test"))
    dev=group(read("val"))
    assert len(dev)==3078 and len(test)==3010 and sum(len(g["refs"]) for g in test)==3175
    sel=list(POSITIONS)+[next(i for i,r in enumerate(test,1) if r["key"]==key(DEMO))]
    assert len(set(sel))==len(sel)
    records={"Transformer":rows(ROOT/"runs/完整/test_predictions.jsonl")}
    comparison={}
    checks={}
    states={}
    traincheck={}
    orders=[]
    prev=plan["created_utc"]
    testprev=start["started_utc"]
    for name,cls in (("GRU",GRU),("CNN",CNN)):
        folder=PART/"runs"/name
        stamp=lock["models"][name]
        assert all(sha(folder/k)==h for k,h in stamp["files"].items())
        assert all(sha(PART/f)==h==sha(folder/"source"/f) for f,h in stamp["scripts"].items())
        assert sha(folder/"train.log")==sha(CHECK/(name+"-train.log"))
        env=load(folder/"env.json")
        testenv=load(folder/"test_env.json")
        cfg=load(folder/"config.json")
        t=load(folder/"timing.json")
        hist=load(folder/"dev_history.json")
        best=max(hist,key=lambda r:r["dev_bleu"])
        assert stamp["epoch"]==best["epoch"] and stamp["dev_bleu"]==best["dev_bleu"]
        assert prev<env["start_utc"]<t["end_utc"]<lock["locked_utc"]
        prev=t["end_utc"]
        assert testenv["scripts"]==env["scripts"]==stamp["scripts"] and testenv["command"]==start["command"]
        assert all(env[k]==testenv[k] for k in ("device_name","sacrebleu","amp","hf32_matmul","hf32_conv","dtype","torch","torch_npu"))
        assert cfg["model"]==name and cfg["plan_sha256"]==lock["plan_sha256"]
        assert all(cfg[k]==v for k,v in {**hp,**plan["models"][name]}.items())
        assert cfg["initial_sha256"]==load(CHECK/(name+"_bench.json"))["initial"]
        diff=load(CHECK/(name+"_correctness.json"))
        assert max(diff.values())<3e-4
        traincheck[name]=verify_training(folder,30)
        orders.append([h["order_sha256"] for h in hist])
        with torch.device("meta"):
            net=cls(len(voc["en"]),len(voc["zh"]))
        states[name]=inspect_state(folder,net)
        del net
        backup=load(ART/f"backup_{name}.json")
        assert backup["local_sha256"]==backup["remote_sha256"]==states[name]["sha256"]==stamp["best_sha256"]
        assert backup["bytes"]==states[name]["bytes"]==stamp["bytes"]==t["bytes"]
        assert states[name]["parameters"]==stamp["parameters"]
        testmetrics=load(folder/"test_metrics.json")
        assert testprev<=testmetrics["started_utc"]<=testmetrics["ended_utc"]<=done["finished_utc"]
        testprev=testmetrics["ended_utc"]
        assert testmetrics==done["models"][name]
        assert testmetrics["lock_sha256"]==digest and testmetrics["checkpoint_sha256"]==stamp["best_sha256"]
        assert testmetrics["test_sha256"]==lock["test_sha256"] and testmetrics["best_epoch"]==best["epoch"]
        assert testmetrics["predictions_sha256"]==sha(folder/"test_predictions.jsonl")
        assert testmetrics["signature"]==main["test"]["signature"]
        records[name]=rows(folder/"test_predictions.jsonl")
        checks[name]={"dev":compare(rows(folder/"dev_predictions.jsonl"),dev,voc,load(folder/"dev_metrics.json")),
                      "test":compare(records[name],test,voc,testmetrics)}
        comparison[name]=dict(seed=cfg["seed"],parameters=cfg["parameters"],best_epoch=best["epoch"],dev_bleu=best["dev_bleu"],
            test_bleu=testmetrics["bleu"],train_seconds=t["train_seconds"],dev_seconds=t["dev_seconds"],run_seconds=t["run_wall_seconds"],
            test_seconds=testmetrics["inference_seconds"],best_lr=best["lr"],best_step=best["step"],epochs=t["epochs"],
            max_check_error=max(diff.values()),path=folder.relative_to(ROOT).as_posix(),weights=states[name])
        print(name,comparison[name],flush=True)
    assert orders[0]==orders[1] and len(orders[0])==lock["matched_order_epochs"]==30
    t=main["timing"]
    comparison["Transformer"]=dict(seed=main["config"]["seed"],parameters=main["config"]["parameters"],best_epoch=t["best_epoch"],
        dev_bleu=t["best_dev_bleu"],test_bleu=main["test"]["bleu"],train_seconds=t["train_seconds"],dev_seconds=t["dev_seconds"],
        run_seconds=t["run_wall_seconds"],test_seconds=main["test"]["inference_seconds"],best_lr=t["best_lr"],
        best_step=t["best_step"],epochs=t["epochs"],path="runs/完整")
    for r in records.values():
        assert all(all(pred[k]==v for k,v in ref.items()) for pred,ref in zip(r,test,strict=True))
    examples=[dict(id=i,**test[i-1],translations={k:r[i-1]["prediction"] for k,r in records.items()}) for i in sel]
    out=dict(plan_sha256=lock["plan_sha256"],main_lock_sha256=lock["main_lock_sha256"],lock_sha256=digest,
             locked_utc=lock["locked_utc"],started_utc=start["started_utc"],finished_utc=done["finished_utc"],verified_files=sources,
             matches=lock["matched_order_epochs"],train_checks=traincheck,splits=plan["splits"],models=comparison,examples=examples,
             signature=main["test"]["signature"],test_sha256=lock["test_sha256"])
    for f,obj in (("summary",out),("bleu_check",checks),("weight_checks",states)):
        if check:assert load(ART/(f+".json"))==obj
        else:dump(ART/(f+".json"),obj)
    print("Verified",sources,"remote hashes, 12000 logged updates, 2 x (3078 dev + 3010 test) paired records")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    main(p.parse_args().check)
