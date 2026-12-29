"""Combine two verified early backups with a small SSH evaluation archive using the complete remote manifest."""
import argparse,shutil,tarfile
from corpus import ROOT,sha,load,dump,now
tmp=ROOT/".build"
ap=argparse.ArgumentParser()
ap.add_argument("remote_digest")
arg=ap.parse_args()
small=tmp/"evaluation_only.tar.gz"
assert sha(small)==arg.remote_digest
dest=tmp/("evaluation-"+arg.remote_digest[:16])
dest.mkdir(exist_ok=True)
with tarfile.open(small) as t:
    assert all(m.isfile() or m.isdir() for m in t.getmembers())
    t.extractall(dest,filter="data")
assert sha(ROOT/"locked.json")==sha(dest/"locked.json")
early={}
for model in ["完整","去位置编码"]:
    backup=load(ROOT/"artifacts"/("backup_"+model+".json"))
    assert backup["remote_sha256"]==backup["local_sha256"]==sha(ROOT/"runs"/model/"best.pt")
    early[model]=backup["archive_sha256"]
files={}
for line in (dest/"remote.sha256").read_text(encoding="utf8").splitlines():
    h,path=line.split("  ",1)
    target=ROOT/path
    assert target.resolve().is_relative_to(ROOT.resolve()) and path not in files
    fresh=dest/path
    if fresh.exists():assert sha(fresh)==h,path
    if target.exists():assert sha(target)==h,path
    else:
        assert fresh.is_file(),path
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(fresh,target)
    assert sha(target)==h
    files[path]={"remote_sha256":h,"bytes":target.stat().st_size,"local_sha256":sha(target)}
for model in early:
    complete=["best.pt","vocab.json","config.json","tokenizer.json","env.json","train.log","train.jsonl","dev_metrics.json",
              "dev_history.json","dev_predictions.jsonl","test_metrics.json","test_predictions.jsonl","timing.json"]
    assert all("runs/"+model+"/"+name in files for name in complete)
for required in ["data/test.jsonl","locked.json","checks/test_started.json","checks/test_done.json","checks/lock.log","runs/完整/cross_attention.npz"]:
    assert required in files,required
shutil.copyfile(dest/"remote.sha256",ROOT/"checks/remote.sha256")
dump(ROOT/"artifacts/transfer.json",dict(verified_utc=now(),method="two early training backups plus evaluation_only.tar.gz, checked using final full remote.sha256",
    early_archives=early,evaluation_archive_sha256=arg.remote_digest,manifest_sha256=sha(dest/"remote.sha256"),files=files))
print("Matched all",len(files),"remote entries. Two checkpoints verified.")
