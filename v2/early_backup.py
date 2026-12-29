"""Back up one finished model immediately. Re-check it again at lock and final delivery."""
import argparse, os, shutil, subprocess, tarfile, shlex, json
from pathlib import Path
from corpus import ROOT, sha, dump, now, load
parser=argparse.ArgumentParser()
parser.add_argument("name",choices=["完整","去位置编码","等宽单头","不缩放点积","可学习位置"])
parser.add_argument("--host",default=os.getenv("NMT_HOST"),required=not os.getenv("NMT_HOST"))
args=parser.parse_args()
name=args.name
base=Path("appendix") if name not in ("完整","去位置编码") else Path(".")
remote="transformer_repro/v2"+("/appendix" if base!=Path(".") else "")
options=["-o","BatchMode=yes","-o","ConnectTimeout=15","-o","ServerAliveInterval=15","-o","ServerAliveCountMax=3"]
os.chdir(ROOT)
r=Path("runs")/name
label={"完整":"complete","去位置编码":"no_position","等宽单头":"one_head","不缩放点积":"raw_scores","可学习位置":"learnable"}[name]
temp=Path(".build")/("first-"+label)
temp.mkdir(exist_ok=True)
cmd=f'cd "$HOME/{remote}" && test -s "runs/{name}/timing.json" && test -s "runs/{name}/train.log" && tar czf "first-{label}.tgz" "runs/{name}" && sha256sum "first-{label}.tgz" "runs/{name}/best.pt"'
out=subprocess.check_output(["ssh",*options,args.host,cmd]).decode("utf8").strip().splitlines()
archive,weight=[line.split()[0] for line in out[-2:]]
print("remote",name,weight,flush=True)
tgz=temp/"result.tar.gz"
subprocess.run(["scp","-q",*options,args.host+":"+remote+"/first-"+label+".tgz",str(tgz)],check=True)
assert sha(tgz)==archive
with tarfile.open(tgz) as f:
    assert all((m.isfile() or m.isdir()) and m.name.startswith(r.as_posix()) for m in f.getmembers())
    f.extractall(temp,filter="data")
timing=load(temp/r/"timing.json")
assert timing["checkpoint_sha256"]==weight==sha(temp/r/"best.pt")
dest=ROOT/base/r
dest.mkdir(parents=True,exist_ok=True)
for p in (temp/r).rglob("*"):
    if not p.is_file():continue
    q=dest/p.relative_to(temp/r)
    q.parent.mkdir(exist_ok=True,parents=True)
    if q.exists():
        assert sha(q)==sha(p),p
    else:
        shutil.copyfile(p,q)
assert sha(dest/"best.pt")==weight
proof=dict(time_utc=now(),model=name,remote_sha256=weight,local_sha256=sha(dest/"best.pt"),
           bytes=(dest/"best.pt").stat().st_size,archive_sha256=archive,local_path=str(dest/"best.pt"))
dump(ROOT/"artifacts"/("backup_"+name+".json"),proof)
print(json.dumps(proof,ensure_ascii=False))
print(json.dumps(timing,ensure_ascii=False))
