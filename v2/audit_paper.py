"""Validate the 3-seed development study from fixed histories, full records and CPU-only state inspection.

Study data never include test input, prediction or scores. Look up the published classic lock
only to verify the time of registration. Do not substitute a later checkpoint for an early window.
"""
from __future__ import annotations
import os,sys,json,argparse,statistics,math
from pathlib import Path
from corpus import ROOT,DATA,read,group,sha,dump,load
from audit_results import compare,rows,near
from audit_training import expected,verify_training,inspect_state
from paper_shapes import model
P=ROOT/"paper_checks"
D=ROOT/"artifacts"/"paper_checks"
PLAN=load(P/"plan.json")
H=PLAN["shared"]
SEEDS=PLAN["seeds"]
VARS=list(PLAN["changes"])
TAGS=[str(s)+"/"+v for s in SEEDS for v in VARS]
ANCHORS=PLAN["reuse_first_18"]
QUEUE=PLAN["queue"]
TR=D/"transfers"

def checksums(path,base):
    result={}
    for line in path.read_text(encoding="utf8").splitlines():
        h,f=line.split("  ",1)
        assert f not in result and "test.jsonl" not in f and "test_predictions" not in f
        target=ROOT/f if f.startswith("data/") else base/f
        assert h==sha(target),(path,f)
        result[f]=h
    return result

def check_sources(final):
    assert set(TAGS)==set(ANCHORS)|set(QUEUE) and len(ANCHORS)==7 and len(QUEUE)==26
    assert len(VARS)==11 and SEEDS==[2026,42,7]
    assert PLAN["registered_utc"]<load(ROOT/"classics/locked.json")["locked_utc"]
    assert all(sha(DATA/f)==h for f,h in PLAN["inputs"].items())
    assert all(sha(ROOT/f)==h for f,h in PLAN["anchors"].items())
    assert not list(P.rglob("test*.json*")) and not list(P.rglob("test*.pt"))
    assert (P/"jobs.txt").read_text(encoding="utf8").splitlines()==QUEUE
    h=checksums(P/"input.sha256",P)
    assert {f[5:]:v for f,v in h.items() if f.startswith("data/")}==PLAN["inputs"]
    for a,b in (("gru.py","classics/gru.py"),("cnn.py","classics/cnn.py"),("beam.py","classics/beam.py"),
                ("corpus.py","corpus.py"),("scoring.py","scoring.py"),("classic_specs.json","classics_plan.json")):
        assert sha(P/a)==sha(ROOT/b)
    if final:
        att=load(D/"attestation.json")
        assert att["jobs"]==26 and att["test_file_absent"]
        assert att["files"]["input.sha256"]==sha(P/"input.sha256")
        assert att["files"]["checks/completed.sha256"]==sha(P/"checks/completed.sha256")
        assert att["files"]["dev.out"]==sha(P/"checks/full.log")
        done=(P/"checks/full.log").read_text(encoding="utf8")
        assert done.count("DEV_ONLY_FINISHED")==1
        assert [x.split()[1] for x in done.splitlines() if x.startswith("DONE ")]==QUEUE
        assert [x.split()[1] for x in done.splitlines() if x.startswith("BEGIN ")]==QUEUE
        assert done.count(" DEV=")==26*18
        packs={l.split("  ")[1]:l.split("  ")[0] for l in (P/"checks/completed.sha256").read_text(encoding="utf8").splitlines()}
        assert len(packs)==len(QUEUE)
        for tag in QUEUE:
            key=tag.replace("/","_")
            assert packs["packs/"+key+".tar.gz"]==load(TR/(key+".json"))["archive_sha256"]
    return h

def protocol(tag,cfg):
    seed,name=tag.split("/")
    assert cfg["parameters"]==PLAN["changes"][name]["parameters"] and cfg["seed"]==int(seed)
    for k,v in H.items():
        if tag in ANCHORS and k in ("patience","min_epochs","max_epochs","teacher_forcing"):continue
        if name=="关闭标签平滑" and k=="label_smoothing":v=0.
        if name=="关闭随机失活" and k=="dropout":v=0.
        assert cfg[k]==v,(tag,k,cfg[k],v)
    if name in ("GRU","CNN"):
        spec=load(ROOT/"classics_plan.json")["models"][name]
        assert all(cfg[k]==v for k,v in spec.items())
    else:
        assert cfg["heads"]==(1 if name=="等宽单头" else 4)
        assert cfg["positions"]==(name!="去位置编码")
        assert cfg["ffn"]==(512 if name=="前馈减半" else 1024)
        assert cfg["encoder_layers"]==cfg["decoder_layers"]==2
        assert cfg.get("scaled_dot_product",True)==(name!="不缩放点积")
        if tag not in ANCHORS:
            assert cfg["value_per_head"]==256//cfg["heads"]
            assert cfg["query_key_per_head"]==(32 if name=="查询键减半" else 256//cfg["heads"])
    if tag not in ANCHORS:
        assert cfg["plan_sha256"]==sha(P/"plan.json")
        assert cfg["variant"]==name and cfg["scope"]=="dev only, epochs 1..18"

def record(tag,folder,original):
    cfg=load(folder/"config.json")
    protocol(tag,cfg)
    hist=load(folder/"dev_history.json")[:18]
    assert len(hist)==18 and all(r["step"]==200*i and r["epoch"]==i for i,r in enumerate(hist,1))
    assert all(r["dev"]["sentences"]==PLAN["dev_groups"] and r["dev"]["bleu"]==r["dev_bleu"] for r in hist)
    assert all(expected(cfg["seed"],r["epoch"],128)[0]==r["order_sha256"] for r in hist)
    win=max(hist,key=lambda r:r["dev_bleu"])
    info=dict(seed=cfg["seed"],name=tag.split("/")[1],path=folder.relative_to(ROOT).as_posix(),
        kind="recorded first 18" if original else "new dev-only fit",
        history_sha256=sha(folder/"dev_history.json"),cfg_sha256=sha(folder/"config.json"),
        best_epoch=win["epoch"],best_dev=win["dev_bleu"],epoch18=hist[-1]["dev_bleu"],parameters=cfg["parameters"],
        train_seconds=sum(v["train_seconds"] for v in hist),order=[x["order_sha256"] for x in hist],
        initial=cfg["initial_sha256"],dev=[r["dev_bleu"] for r in hist],score_signature=win["dev"]["signature"])
    if original:
        assert info["history_sha256"]==sha(ROOT/ANCHORS[tag]/"dev_history.json")
    return info

def one(tag,dev,voc):
    folder=P/"runs"/tag
    code=tag.replace("/","_")
    stamp=load(TR/(code+".json"))
    assert stamp["job"]==tag
    path=P/"checks"/(code+".sha256")
    assert stamp["manifest_sha256"]==sha(path)
    checks=checksums(path,P)
    assert set(checks)=={f.relative_to(P).as_posix() for f in folder.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
    assert len(checks)==stamp["files"]
    assert stamp["local_sha256"]==stamp["remote_sha256"]==sha(folder/"best.pt")
    assert stamp["bytes"]==(folder/"best.pt").stat().st_size
    assert sha(folder/"train.log")==sha(P/"checks"/(code+".log"))
    env=load(folder/"env.json")
    assert PLAN["registered_utc"]<env["start_utc"]<load(folder/"timing.json")["end_utc"]<stamp["verified_utc"]
    assert all(sha(P/name)==h for name,h in env["scripts"].items())
    info=record(tag,folder,False)
    info.update(start_utc=env["start_utc"],end_utc=load(folder/"timing.json")["end_utc"],verified_files=len(checks))
    info["training"]=verify_training(folder,18)
    net=model(info["name"])
    info["weights"]=inspect_state(folder,net)
    del net
    pred=rows(folder/"dev_predictions.jsonl")
    info["scoring"]=compare(pred,dev,voc,load(folder/"dev_metrics.json"))
    near(info["scoring"]["sacrebleu"],info["best_dev"])
    return info

def statistics_table(cells,metric):
    table={}
    for name in VARS:
        if not all(f"{s}/{name}" in cells for s in SEEDS):continue
        vals=[cells[f"{s}/{name}"][metric] for s in SEEDS]
        paired=[v-cells[f"{s}/完整"][metric] for s,v in zip(SEEDS,vals)]
        table[name]=dict(scores=vals,mean=statistics.mean(vals),sd=statistics.stdev(vals),
            paired=paired,mean_delta=statistics.mean(paired),sd_delta=statistics.stdev(paired),
            positive=sum(v>0 for v in paired),negative=sum(v<0 for v in paired),
            min_delta=min(paired),max_delta=max(paired))
    return table

def audit(partial=False,check=False,only=None,snapshot=False):
    import torch
    torch.set_num_threads(1)
    if check and (D/"summary.json").exists():
        snapshot=not load(D/"summary.json")["complete"]
    h=check_sources(not (partial or snapshot))
    dev=group(read("val"))
    assert len(dev)==3078
    voc=load(DATA/"vocab.json")
    cells={tag:record(tag,ROOT/folder,True) for tag,folder in ANCHORS.items()}
    for tag in QUEUE:
        if (partial or snapshot) and ((only and only!=tag) or not (TR/(tag.replace("/","_")+".json")).exists()):continue
        cells[tag]=one(tag,dev,voc)
        z=cells[tag]
        print(tag,"best",z["best_epoch"],round(z["best_dev"],5),"epoch 18",round(z["epoch18"],5),
              "max error",f'{z["scoring"]["absolute_error"]:.2g}',flush=True)
    for s in SEEDS:
        same=[r for r in cells.values() if r["seed"]==s]
        if same:
            assert all(v["order"]==same[0]["order"] for v in same)
            comparable=[v for v in same if v["name"] in ("完整","等宽单头","去位置编码","关闭随机失活","关闭标签平滑","不缩放点积")]
            assert len({v["initial"] for v in comparable})<=1
    assert len({v["score_signature"] for v in cells.values()})==1
    if partial:
        print("Available records checked",len(cells),"including",len(ANCHORS),"reused histories")
        return
    jobs=[k for k in QUEUE if k in cells]
    missing=[k for k in QUEUE if k not in cells]
    assert set(cells)==set(TAGS)-set(missing)
    assert bool(missing)==snapshot
    assert all(cells[x]["end_utc"]<cells[y]["start_utc"] for x,y in zip(jobs,jobs[1:]))
    assert len({cells[f"{s}/完整"]["initial"] for s in SEEDS})==len(SEEDS)
    models=[v for v in VARS if all(f"{s}/{v}" in cells for s in SEEDS)]
    stats=dict(plan_sha256=sha(P/"plan.json"),inputs_sha256=sha(P/"input.sha256"),seeds=SEEDS,models=models,epochs=18,
        complete=not missing,unverified=missing,planned_new=len(QUEUE),planned_settings=VARS,
        comparable_orders=True,dev_only=True,records=len(cells),new_fits=len(jobs),reused=len(ANCHORS),no_new_test=True,
        train_seconds=sum(cells[t]["train_seconds"] for t in jobs),
        verified_steps=sum(cells[t]["training"]["verified_steps"] for t in jobs),
        verified_files=sum(cells[t]["verified_files"] for t in jobs),
        verified_dev_rows=sum(cells[t]["scoring"]["sentence_count"] for t in jobs),
        largest_bleu_error=max(cells[t]["scoring"]["absolute_error"] for t in jobs),
        best=statistics_table(cells,"best_dev"),last=statistics_table(cells,"epoch18"),
        first_start_utc=cells[jobs[0]]["start_utc"],last_end_utc=cells[jobs[-1]]["end_utc"])
    assert stats["verified_steps"]==len(jobs)*3600 and stats["verified_dev_rows"]==len(jobs)*3078
    for f,v in [("runs.json",cells),("summary.json",stats)]:
        if check:assert load(D/f)==v
        else:dump(D/f,v)
    print("dev only",stats["records"],stats["verified_steps"],"steps",stats["verified_dev_rows"],"dev rows re-scored")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--available",action="store_true")
    ap.add_argument("--snapshot",action="store_true",help="Record retrieved checkpoints only. Flag every missing run and exclude incomplete triples from seed means.")
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--job",choices=QUEUE)
    opt=ap.parse_args()
    audit(opt.available or opt.job is not None,opt.check,opt.job,opt.snapshot)
