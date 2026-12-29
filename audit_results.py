"""Verify copied results and rescore saved strings. No model loading or translation occurs here."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json, math, datetime, sys
import numpy as np
from corpus import (ROOT,DATA,load,dump,read,group,sha,now,DEMO,key,POSITIONS,SPECIAL)
from scoring import rescore
ART=ROOT/"artifacts"
RUN=ROOT/"runs"
NAMES=("完整","去位置编码")

def rows(path):
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]

def near(x,y,tol=1e-8):
    if not math.isclose(x,y,rel_tol=1e-10,abs_tol=tol):
        raise ValueError(f"{x} != {y}")

def ngrams(s,n):
    return Counter(s[j:j+n] for j in range(len(s)-n+1))

def independent_bleu(records):
    # Independent character n-gram count, multi-reference clipping and shortest
    # closest reference. Recalculate corpus BLEU with exponential smoothing.
    hits=[0]*4
    total=[0]*4
    hyp_len=ref_len=0
    for r in records:
        hyp="".join(r["prediction"].split())
        refs=["".join(x.split()) for x in r["refs"]]
        L=len(hyp)
        hyp_len+=L
        ref_len+=min((len(x) for x in refs), key=lambda k:(abs(k-L),k))
        for i in range(4):
            pred=ngrams(hyp,i+1)
            ref=Counter()
            for s in refs:ref|=ngrams(s,i+1)
            total[i]+=sum(pred.values())
            hits[i]+=sum((pred&ref).values())
    bp=math.exp(min(0.,1-ref_len/hyp_len)) if hyp_len else 0.
    smooth=1.
    logs=[]
    for c,t in zip(hits,total):
        if t==0: break
        if c==0:smooth*=2
        logs.append(math.log(c/t if c else 1./(smooth*t)))
    bleu=100*bp*math.exp(sum(logs)/4) if any(hits) and len(logs)==4 else 0.
    return dict(bleu=bleu,counts=hits,totals=total,hyp_chars=hyp_len,effective_ref_chars=ref_len,brevity_penalty=bp)

def compare(records,targets,vocab,stored):
    assert len(records)==len(targets)==stored["sentences"]
    assert len({r["key"] for r in records})==len(records)
    for i,(r,origin) in enumerate(zip(records,targets),1):
        assert r["id"]==i and all(r[k]==v for k,v in origin.items())
        assert all(t>=len(SPECIAL) for t in r["generated_ids"])
        assert r["prediction"]=="".join(vocab["zh"][t] for t in r["generated_ids"])
    metric=rescore(records)
    other=independent_bleu(records)
    assert metric["signature"]==stored["signature"]
    for k in ("totals","counts","hyp_chars","effective_ref_chars"):
        assert stored[k]==metric[k]==other[k]
    for k in ("bleu","brevity_penalty"):
        near(stored[k],metric[k])
        near(metric[k],other[k])
    assert sum(x["stopped_by_limit"] for x in records)==stored["limit_reached"]
    return dict(stored=stored["bleu"],sacrebleu=metric["bleu"],independent=other["bleu"],
                absolute_error=abs(other["bleu"]-stored["bleu"]),signature=metric["signature"],
                sentence_count=len(records),matches=other["counts"],totals=other["totals"],
                reference_characters=other["effective_ref_chars"],hyp_chars=other["hyp_chars"],
                bp=other["brevity_penalty"],limit_reached=stored["limit_reached"])

def slim(x):
    return {k:x[k] for k in ("id","en","key","lines","refs","originals","prediction","attributions","source_unk")}

def audit(check_only=False):
    required=[ROOT/"locked.json",ROOT/"checks/test_done.json",ART/"transfer.json"]
    required.extend(RUN/name/f for name in NAMES for f in ["best.pt","test_predictions.jsonl","test_metrics.json"])
    if missing:=[str(p.relative_to(ROOT)) for p in required if not p.is_file()]:
        raise SystemExit("Missing actual evidence, no report generated: "+", ".join(missing))
    locked=load(ROOT/"locked.json")
    lock_hash=sha(ROOT/"locked.json")
    start=load(ROOT/"checks/test_started.json")
    done=load(ROOT/"checks/test_done.json")
    assert start["lock_sha256"]==done["lock_sha256"]==lock_hash
    assert locked["locked_utc"] < start["started_utc"] <= done["finished_utc"]
    assert locked["test_not_deployed"] is True
    assert locked["example_ids"]==POSITIONS and locked["attention"]==DEMO
    assert locked["evaluation_script"]==sha(ROOT/"final_eval.py")
    assert locked["test_sha256"]==sha(DATA/"test.jsonl")
    assert locked["corpus_sha256"]==sha(DATA/"audit.json")
    for filename,checksum in locked["scripts"].items():
        assert sha(ROOT/filename)==sha(ROOT/"checks/remote_source"/filename)==checksum
    transfer=load(ART/"transfer.json")
    for path,stamp in transfer["files"].items():
        assert sha(ROOT/path)==stamp["remote_sha256"]==stamp["local_sha256"],path
        assert (ROOT/path).stat().st_size==stamp["bytes"]
    corpus=load(DATA/"audit.json")
    assert not any(corpus["pairwise_intersections"].values())
    dev=group(read("val"))
    test=group(read("test"))
    voc=load(DATA/"vocab.json")
    sel=next(i for i,r in enumerate(test) if r["key"]==key(DEMO))
    evaltime={}
    audit_log={}
    data={}
    preds={}
    config={}
    checks=load(ROOT/"checks/correctness.json")
    bench=load(ROOT/"checks/bench.json")
    for name in NAMES:
        folder=RUN/name
        m=locked["models"][name]
        assert m["best_sha256"]==sha(folder/"best.pt")
        assert sha(folder/"vocab.json")==m["vocab_sha256"]==corpus["vocab_sha256"]
        assert sha(folder/"tokenizer.json")==corpus["tokenizer_sha256"]
        assert sha(folder/"config.json")==m["config_sha256"]
        assert sha(folder/"dev_history.json")==m["dev_history_sha256"]
        assert m["bytes"]==(folder/"best.pt").stat().st_size>0
        env=load(folder/"env.json")
        assert "910B3" in env["device_name"] and env["dtype"]=="torch.float32" and not any(env[k] for k in ("hf32_conv","hf32_matmul","amp"))
        assert env["scripts"]==locked["scripts"]
        cfg=load(folder/"config.json")
        config[name]=cfg
        history=load(folder/"dev_history.json")
        t=load(folder/"timing.json")
        metrics=load(folder/"test_metrics.json")
        assert t["end_utc"]<=locked["locked_utc"]<metrics["started_utc"]<=metrics["ended_utc"]
        assert metrics["lock_sha256"]==lock_hash
        assert metrics["checkpoint_sha256"]==m["best_sha256"]==t["checkpoint_sha256"]
        assert metrics["test_sha256"]==locked["test_sha256"]
        assert metrics["predictions_sha256"]==sha(folder/"test_predictions.jsonl")
        assert metrics==done["models"][name]
        assert metrics["sentences"]==corpus["splits"]["test"]["groups"]
        assert metrics["distinct_references"]==corpus["splits"]["test"]["distinct_refs"]
        hist_best=max(history,key=lambda r:r["dev_bleu"])
        assert hist_best["epoch"]==m["epoch"]==t["best_epoch"]==metrics["best_epoch"]
        near(hist_best["dev_bleu"],t["best_dev_bleu"])
        near(hist_best["lr"],t["best_lr"])
        assert len(history)==t["epochs"]
        near(sum(h["train_seconds"] for h in history),t["train_seconds"])
        training=rows(folder/"train.jsonl")
        assert len(training)==len(history)*cfg["steps_per_epoch"]
        for e,h in enumerate(history,1):
            steps=[s for s in training if s["epoch"]==e]
            assert len(steps)==cfg["steps_per_epoch"]
            assert sum(s["examples"] for s in steps)==corpus["splits"]["train"]["pairs"]
            assert sum(s["targets"] for s in steps)==corpus["splits"]["train"]["zh"]["total"]+corpus["splits"]["train"]["pairs"]
            assert h["dev"]["sentences"]==len(dev)
            assert all(math.isfinite(s["loss"]) and math.isfinite(s["grad_norm"]) for s in steps)
            near(sum(s["loss"]*s["targets"] for s in steps)/sum(s["targets"] for s in steps),h["train_loss"])
        preds[name]=rows(folder/"test_predictions.jsonl")
        audit_log[name]={"dev":compare(rows(folder/"dev_predictions.jsonl"),dev,voc,load(folder/"dev_metrics.json")),
                         "test":compare(preds[name],test,voc,metrics)}
        near(audit_log[name]["dev"]["stored"],m["dev_bleu"])
        data[name]=dict(config=cfg,env=env,timing=t,test=metrics,checkpoint=m,checkpoint_path="runs/"+name+"/best.pt",
                       training_log="runs/"+name+"/train.jsonl",predictions="runs/"+name+"/test_predictions.jsonl",
                       history=[{k:r[k] for k in ("epoch","train_loss","dev_bleu","lr","train_seconds","order_sha256")} for r in history])
    assert [config[n]["positions"] for n in NAMES]==[True,False]
    assert [k for k,v in config[NAMES[0]].items() if config[NAMES[1]][k]!=v]==["positions"]
    common=list(zip(*(data[n]["history"] for n in NAMES)))
    assert all(a["order_sha256"]==b["order_sha256"] for a,b in common)
    baseline=load(RUN/NAMES[0]/"untrained_dev.json")
    audit_log["untrained_dev"]=compare(rows(RUN/NAMES[0]/"untrained_dev_predictions.jsonl"),dev,voc,baseline)
    ref=preds[NAMES[0]][sel]
    z=ref["prediction"]
    labels=["<bos>"]+ref["key"].split()+["<eos>"]
    with np.load(RUN/NAMES[0]/"cross_attention.npz",allow_pickle=False) as archive:
        assert len(archive.files)==len(test)
        a=archive[str(ref["id"])].copy()
    assert a.shape==(len(z),len(labels)) and np.isfinite(a).all()
    assert np.allclose(a.sum(axis=-1),1.,atol=1e-5) and a.min()>=0
    att=dict(test_id=sel+1,source_labels=labels,output=list(z),weights=a.tolist(),
             description=locked["cross_attention"],reference=ref["refs"],
             maximum_mass_error=float(np.abs(a.sum(-1)-1.).max()))
    if check_only:
        assert load(ART/"attention.json")==att
    else:
        dump(ART/"attention.json",att)
    chosen=[]
    for idx in [sel+1]+POSITIONS:
        item=slim(preds[NAMES[0]][idx-1])
        item["no_position"]=preds[NAMES[1]][idx-1]["prediction"]
        chosen.append(item)
    delta=data[NAMES[0]]["test"]["bleu"]-data[NAMES[1]]["test"]["bleu"]
    out=dict(corpus=corpus,models=data,delta_bleu=delta,baseline_dev=baseline,bench={k:v for k,v in bench.items() if k!="steps"},
             correctness=checks,locked_utc=locked["locked_utc"],lock_sha256=lock_hash,eval_start=start["started_utc"],eval_end=done["finished_utc"],
             scoring=audit_log,order_checked=len(common),attention_id=sel+1,examples=chosen,example_rule=locked["example_rule"],
             training_scripts=locked["scripts"],evaluation_script=locked["evaluation_script"],
             verified_files=len(transfer["files"]),verified_utc=now())
    if check_only:
        stored=load(ART/"summary.json")
        out["verified_utc"]=stored["verified_utc"]
        assert stored==out and load(ART/"examples.json")==chosen
        assert load(ART/"bleu_check.json")==audit_log
    else:
        dump(ART/"summary.json",out)
        dump(ART/"examples.json",chosen)
        dump(ART/"bleu_check.json",audit_log)
    print("Verified",out["verified_files"],"files, delta",delta)
    for n in NAMES:
        print(n,data[n]["timing"],data[n]["test"])
    for example in chosen:
        print(example["id"],example["en"]," / ".join(example["refs"]),example["prediction"],example["no_position"])
    print("trace",att["source_labels"])
    for token,line in zip(z,a):print(token," ".join(f"{float(w):.3f}" for w in line))
    return out

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true",help="Check saved results without writing any files")
    audit(parser.parse_args().check)
