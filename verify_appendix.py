"""Validate the optional dev-only archive and re-score all selected dev predictions without a model."""
from pathlib import Path
import argparse, shutil, tarfile, json, math
from corpus import ROOT, DATA, sha, load, dump, read, group, now
from audit_results import compare, rows, near

APP=ROOT/"appendix"
ART=ROOT/"artifacts"
TMP=ROOT/".build"

def unpack(expected,logs_only=False):
    tar=TMP/("dev_logs.tar.gz" if logs_only else "dev_only.tar.gz")
    assert len(expected)==64 and expected==sha(tar)
    dest=TMP/("appendix-"+expected[:16])
    dest.mkdir(exist_ok=True)
    with tarfile.open(tar) as archive:
        assert all(member.isfile() or member.isdir() for member in archive.getmembers())
        archive.extractall(dest,filter="data")
    assert sha(APP/"plan.json")==sha(dest/"plan.json")
    manifest={}
    base=APP if logs_only else dest
    for line in (dest/"remote.sha256").read_text(encoding="utf-8").splitlines():
        digest,path=line.split("  ",1)
        assert path.startswith("runs/") and (APP/path).resolve().is_relative_to(APP.resolve())
        assert sha(base/path)==digest
        manifest[path]=digest
    assert set(manifest)=={f.relative_to(base).as_posix() for f in (base/"runs").rglob("*") if f.is_file()}
    for src in dest.rglob("*"):
        if src.is_file():
            rel=src.relative_to(dest)
            target=APP/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists(): assert sha(target)==sha(src),rel
            else: shutil.copyfile(src,target)
    evidence={}
    for path,digest in manifest.items():
        target=APP/path
        assert sha(target)==digest
        evidence[path]=dict(local_sha256=sha(target),remote_sha256=digest,bytes=target.stat().st_size)
    meta=dict(verified_utc=now(),archive_sha256=expected,files=evidence)
    if logs_only:
        meta["method"]="three early training backups plus dev_logs.tar.gz, checked against final remote.sha256"
        meta["early_archives"]={}
        for n in load(APP/"plan.json")["names"]:
            proof=load(ART/("backup_"+n+".json"))
            assert proof["remote_sha256"]==proof["local_sha256"]==sha(APP/"runs"/n/"best.pt")
            meta["early_archives"][n]=proof["archive_sha256"]
    dump(ART/"appendix_transfer.json",meta)

def verify():
    plan=load(APP/"plan.json")
    record=load(ART/"appendix_transfer.json")
    lock=load(ROOT/"locked.json")
    done=load(ROOT/"checks/test_done.json")
    assert plan["created_utc"]<lock["locked_utc"] and plan["test_data_excluded"] and plan["epochs"]==18
    assert not (APP/"data"/"test.jsonl").exists()
    for rel,h in plan["scripts_and_inputs"].items():
        assert sha((ROOT if rel.startswith("data/") else APP)/rel)==h
    for path,item in record["files"].items():
        assert sha(APP/path)==item["local_sha256"]==item["remote_sha256"]
    base=ROOT/"runs"/"完整"
    main=load(base/"config.json")
    original=load(base/"dev_history.json")[:18]
    best=max(original,key=lambda a:a["dev_bleu"])
    profiles={"完整":dict(epoch=best["epoch"],dev_bleu=best["dev_bleu"],parameters=main["parameters"],
                            train_seconds=sum(x["train_seconds"] for x in original))}
    dev=group(read("val"))
    vocab=load(DATA/"vocab.json")
    for name in plan["names"]:
        r=APP/"runs"/name
        assert not any(r.glob("test*"))
        cfg=load(r/"config.json")
        env=load(r/"env.json")
        assert cfg["positions"] and cfg["variant"]==name and cfg["heads"]==(1 if name=="等宽单头" else 4)
        assert cfg["parameters"]==main["parameters"]+(128*256 if name=="可学习位置" else 0)
        assert cfg["scaled_dot_product"]==(name!="不缩放点积")
        for k in ("seed","d_model","encoder_layers","decoder_layers","ffn","dropout","norm","activation","batch",
                  "lr_schedule","peak_lr","warmup_steps","max_output","target_weights_tied","beam","length_penalty",
                  "label_smoothing","adam_betas","adam_eps","clip_norm","source_vocab","target_vocab","steps_per_epoch"):
            assert cfg[k]==main[k],k
        assert env["start_utc"]>done["finished_utc"] and "910B3" in env["device_name"]
        assert env["dtype"]=="torch.float32" and not (env["hf32_matmul"] or env["hf32_conv"] or env["amp"])
        assert all(sha(r/"source"/f)==h==sha(APP/f) for f,h in env["scripts"].items())
        assert sha(r/"vocab.json")==sha(DATA/"vocab.json") and sha(r/"tokenizer.json")==sha(DATA/"tokenizer.json")
        hist=load(r/"dev_history.json")
        assert len(hist)==len(original)==cfg["max_epochs"]==18
        assert all(x["order_sha256"]==y["order_sha256"] and x["lr"]==y["lr"] for x,y in zip(hist,original))
        metrics=load(r/"dev_metrics.json")
        recheck=compare(rows(r/"dev_predictions.jsonl"),dev,vocab,metrics)
        timing=load(r/"timing.json")
        assert sha(r/"best.pt")==timing["checkpoint_sha256"]
        top=max(hist,key=lambda x:x["dev_bleu"])
        assert top["epoch"]==metrics["epoch"]==timing["best_epoch"]
        near(top["dev_bleu"],metrics["bleu"])
        near(top["dev_bleu"],timing["best_dev_bleu"])
        near(sum(h["train_seconds"] for h in hist),timing["train_seconds"])
        steps=rows(r/"train.jsonl")
        assert len(steps)==18*cfg["steps_per_epoch"] and all(math.isfinite(x["loss"]) and math.isfinite(x["grad_norm"]) for x in steps)
        n_train=load(DATA/"audit.json")["splits"]["train"]["pairs"]
        assert all(sum(s["examples"] for s in steps if s["epoch"]==i+1)==n_train for i in range(18))
        profiles[name]=dict(epoch=top["epoch"],dev_bleu=metrics["bleu"],delta_vs_full=metrics["bleu"]-best["dev_bleu"],
                            train_seconds=timing["train_seconds"],parameters=cfg["parameters"],
                            checkpoint_sha256=timing["checkpoint_sha256"],bytes=timing["bytes"],scoring=recheck)
    result=dict(plan=plan,models=profiles,verified_files=len(record["files"]),test_evaluated=False)
    dump(ART/"appendix.json",result)
    for name,profile in profiles.items():print(name,profile["epoch"],profile["dev_bleu"],profile["parameters"],profile["train_seconds"])
    print("Verified",len(record["files"]),"files. Dev only.")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--archive-sha256",help="Digest printed by dev_only.sh on the remote machine")
    ap.add_argument("--logs-only",action="store_true",help="Check against early backups and dev_logs.tar.gz")
    opt=ap.parse_args()
    if opt.archive_sha256:unpack(opt.archive_sha256,opt.logs_only)
    verify()
