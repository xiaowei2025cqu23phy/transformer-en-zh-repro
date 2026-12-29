"""Commit both dev winners before deploying the test file. One decode per unique source and model."""
import argparse
import json
import os
import shlex
import sys
from time import perf_counter
from pathlib import Path
import torch
import numpy as np
from corpus import (DATA, ROOT, sha,now,dump,load,read,group,jsonlines,POSITIONS,DEMO,key,EXAMPLE_RULE)
from nmt_experiment import (HP,RUNS,LOCK,MODELS,script_hashes,setup,make_model,evaluate,rescore)

def lock():
    assert not LOCK.exists() and not (DATA/"test.jsonl").exists()
    audit=load(DATA/"audit.json")
    record=dict(command=shlex.join(["python","-u",*sys.argv]),selection=HP["selection"],scripts=script_hashes(),
                evaluation_script=sha(__file__),params=HP,corpus_sha256=sha(DATA/"audit.json"),
                test_sha256=audit["splits"]["test"]["sha256"],test_not_deployed=True,
                example_ids=POSITIONS,example_rule=EXAMPLE_RULE,attention=DEMO,
                cross_attention="final decoder layer, arithmetic mean of 4 heads at emission, beam ancestry tracked",
                models={})
    configs=[]
    orders=[]
    for name,pos in MODELS.items():
        r=RUNS/name
        assert not (r/"test_metrics.json").exists()
        cfg=load(r/"config.json")
        assert cfg["positions"]==pos and all(cfg[k]==v for k,v in HP.items())
        configs.append({k:v for k,v in cfg.items() if k!="positions"})
        assert sha(r/"vocab.json")==audit["vocab_sha256"]
        assert sha(r/"tokenizer.json")==audit["tokenizer_sha256"]
        assert load(r/"env.json")["scripts"]==record["scripts"]
        assert all(sha(r/"source"/f)==h for f,h in record["scripts"].items())
        history=load(r/"dev_history.json")
        assert [h["epoch"] for h in history]==list(range(1,len(history)+1))
        orders.append([h["order_sha256"] for h in history])
        winner=max(history,key=lambda x:x["dev_bleu"])
        timing=load(r/"timing.json")
        assert timing["best_epoch"]==winner["epoch"]
        assert len(history)==HP["max_epochs"] or (len(history)>=HP["min_epochs"] and len(history)-winner["epoch"]>=HP["patience"])
        assert timing["checkpoint_sha256"]==sha(r/"best.pt")
        ck=torch.load(r/"best.pt",map_location="cpu",weights_only=True)
        assert ck["config"]==cfg and ck["epoch"]==winner["epoch"] and ck["dev_bleu"]==winner["dev_bleu"]
        rows=[json.loads(line) for line in (r/"dev_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        control=group(read("val"))
        assert len(rows)==len(control) and all(row["key"]==g["key"] and row["refs"]==g["refs"] for row,g in zip(rows,control))
        assert abs(rescore(rows)["bleu"]-winner["dev_bleu"])<1e-9
        record["models"][name]=dict(epoch=winner["epoch"],step=winner["step"],lr=winner["lr"],dev_bleu=winner["dev_bleu"],
              best_sha256=sha(r/"best.pt"),bytes=(r/"best.pt").stat().st_size,dev_history_sha256=sha(r/"dev_history.json"),
              config_sha256=sha(r/"config.json"),vocab_sha256=sha(r/"vocab.json"),initial_sha256=cfg["initial_sha256"])
    assert configs[0]==configs[1]
    assert all(a==b for a,b in zip(*orders))
    record.update(matched_order_epochs=min(map(len,orders)),locked_utc=now())
    with LOCK.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(record,f,ensure_ascii=False,indent=2)
        f.write("\n")
    print(json.dumps(record,indent=2,ensure_ascii=False),flush=True)
    print("LOCK_SHA256",sha(LOCK),flush=True)

def test(lock_hash):
    assert LOCK.is_file() and sha(LOCK)==lock_hash
    record=load(LOCK)
    assert record["evaluation_script"]==sha(__file__)
    assert record["scripts"]==script_hashes() and record["params"]==HP
    assert sha(DATA/"audit.json")==record["corpus_sha256"]
    assert sha(DATA/"test.jsonl")==record["test_sha256"]
    for name in MODELS:
        r=RUNS/name
        m=record["models"][name]
        assert sha(r/"best.pt")==m["best_sha256"]
        assert sha(r/"config.json")==m["config_sha256"]
        assert sha(r/"dev_history.json")==m["dev_history_sha256"]
        assert sha(r/"vocab.json")==m["vocab_sha256"]
        assert not (r/"test_metrics.json").exists() and not (r/"test_predictions.jsonl").exists()
    env=setup()
    all_groups=group(read("test"))
    assert len(all_groups)==load(DATA/"audit.json")["splits"]["test"]["groups"]
    assert sum(g["key"]==key(DEMO) for g in all_groups)==1
    assert len({g["key"] for g in all_groups})==len(all_groups)
    marker=ROOT/"checks"/"test_started.json"
    with marker.open("x",encoding="utf-8",newline="\n") as f:
        json.dump(dict(started_utc=now(),lock_sha256=lock_hash,command=env["command"]),f,indent=2,ensure_ascii=False)
    summary={}
    for name,positions in MODELS.items():
        tick=perf_counter()
        r=RUNS/name
        ck=torch.load(r/"best.pt",map_location="cpu",weights_only=True)
        assert ck["config"]==load(r/"config.json")
        voc=load(r/"vocab.json")
        net,params,h=make_model(voc,positions)
        assert ck["config"]["initial_sha256"]==h and ck["config"]["parameters"]==params
        net.load_state_dict(ck["state_dict"],strict=True)
        begin=now()
        print(begin,name,"final test",len(all_groups),flush=True)
        met,rows,att=evaluate(net,all_groups,voc,trace=positions,show=True)
        jsonlines(r/"test_predictions.jsonl",rows)
        if positions:
            np.savez_compressed(r/"cross_attention.npz",**att)
        met.update(started_utc=begin,ended_utc=now(),best_epoch=ck["epoch"],lock_sha256=lock_hash,
                   checkpoint_sha256=sha(r/"best.pt"),predictions_sha256=sha(r/"test_predictions.jsonl"),
                   test_sha256=record["test_sha256"],wall_seconds=perf_counter()-tick)
        dump(r/"test_env.json",env)
        dump(r/"test_metrics.json",met)
        summary[name]=met
        print("FINAL",name,met,flush=True)
        del net,ck,att
    dump(ROOT/"checks"/"test_done.json",dict(finished_utc=now(),lock_sha256=lock_hash,models=summary))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["lock","test"])
    parser.add_argument("--lock-sha256")
    args=parser.parse_args()
    if args.stage=="lock": lock()
    else: test(args.lock_sha256)
