"""One explicit SSH transfer or inspection per invocation, with a separate, hash-gated test step.

Usage: python transfer.py --host USER_SSH_ALIAS upload
       python transfer.py --host USER_SSH_ALIAS bench
       python transfer.py --host USER_SSH_ALIAS status
       python transfer.py --host USER_SSH_ALIAS train
       python transfer.py --host USER_SSH_ALIAS lock
       python transfer.py --host USER_SSH_ALIAS test
       python transfer.py --host USER_SSH_ALIAS fetch
No automatic login, interactive prompts, desktop control, retry loops, or scheduled jobs.
"""
import argparse, os, subprocess, sys, shlex, tarfile, json, hashlib, shutil
from pathlib import Path
from corpus import ROOT,DATA,now,load,sha,dump
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
os.chdir(ROOT)
tmp=ROOT/".build"
p=argparse.ArgumentParser()
p.add_argument("--host",default=os.getenv("NMT_HOST"))
p.add_argument("task",choices=["probe","upload","bench","status","train","lock","test","fetch","inspect","backup"])
p.add_argument("--port",type=int,help="Only for an already-forwarded, existing SSH connection")
p.add_argument("--identity",type=Path)
p.add_argument("--known-hosts",type=Path)
p.add_argument("--read",default="checks/bench.log")
arg=p.parse_args()
if not arg.host or arg.host.startswith("-"): p.error("Pass --host or set NMT_HOST")
opts=["-o","BatchMode=yes","-o","ConnectTimeout=18","-o","ConnectionAttempts=1","-o","ServerAliveInterval=20","-o","ServerAliveCountMax=3"]
if arg.port: opts+=["-o",f"Port={arg.port}"]
if arg.identity: opts+=["-o","IdentitiesOnly=yes","-i",str(arg.identity)]
if arg.known_hosts: opts+=["-o","StrictHostKeyChecking=yes","-o","UserKnownHostsFile="+str(arg.known_hosts)]
folder="transformer_repro/v2"
def invoke(cmd, capture=False):
    res=subprocess.run(cmd,stdout=subprocess.PIPE if capture else None,check=True)
    if capture: return res.stdout.decode("utf-8")
def remote(text,capture=False):
    return invoke(["ssh",*opts,arg.host,'cd "$HOME/'+folder+'" || exit 1; '+text],capture)
def scp(path,dest,reverse=False):
    other=arg.host+":"+folder+"/"+str(dest)
    local=os.path.relpath(path,ROOT)
    paths=[other,local] if reverse else [local,other]
    invoke(["scp","-q",*opts,*paths])
def launch(stage,extra=""):
    assert stage in ["train","bench","test"]
    # Keep the manually started computation independent of the SSH session.
    st='checks/'+stage
    cmd=f'nohup bash remote.sh {stage} {extra} > checks/nohup_{stage}.log 2>&1 < /dev/null & pid=$!; echo "$pid" > {st}.pid; echo "{stage} PID=$pid"; date -Is'
    remote(cmd)
if arg.task=="probe":
    remote('source "$HOME/Ascend/cann-9.0.0/set_env.sh"; date -Is; npu-smi info; ls -la data')
elif arg.task=="upload":
    package=tmp/"train_input.tar.gz"
    manifest=load(ROOT/"artifacts"/"upload_manifest.json")
    assert sha(package)==manifest["training_archive_sha256"]
    for path,h in manifest["files"].items():
        assert sha((tmp if path.startswith("wheels/") else ROOT)/path)==h
    scp(package,"train_input.tar.gz")
    remote("set -e; test ! -e locked.json; test ! -e data/test.jsonl; test ! -e runs/完整; echo '"+sha(package)+"  train_input.tar.gz' | sha256sum -c -; tar xzf train_input.tar.gz; mkdir -p checks; bash remote.sh install; ls -la data")
elif arg.task in ("train","bench"):
    launch(arg.task)
elif arg.task=="status":
    remote("date -Is; for f in checks/*.pid; do if test -s \"$f\"; then echo \"$f\"; ps -p $(cat \"$f\") -o pid,etime,stat,comm || true; fi; done; for f in checks/nohup_*.log; do if test -s \"$f\"; then echo \"$f\"; tail -n 6 \"$f\"; fi; done; ls -lh runs/*/best.pt 2>/dev/null || true")
elif arg.task=="inspect":
    remote("tail -n 50 "+shlex.quote(arg.read))
elif arg.task=="lock":
    remote("if ! test -s locked.json; then bash remote.sh lock || exit 1; fi; sha256sum locked.json")
    scp(tmp/"locked.json","locked.json",True)
    assert sha(tmp/"locked.json")==remote("sha256sum locked.json",True).split()[0]
    if (ROOT/"locked.json").exists():
        assert sha(ROOT/"locked.json")==sha(tmp/"locked.json")
    else:
        shutil.copyfile(tmp/"locked.json",ROOT/"locked.json")
elif arg.task=="test":
    rec=load(ROOT/"locked.json")
    lock_hash=sha(ROOT/"locked.json")
    assert rec["test_sha256"]==sha(DATA/"test.jsonl")
    assert remote("test ! -e checks/test_started.json && sha256sum locked.json",True).split()[0]==lock_hash
    scp(DATA/"test.jsonl","data/test.jsonl")
    launch("test",lock_hash)
elif arg.task in ("fetch","backup"):
    stage="bundle" if arg.task=="fetch" else "backup"
    hash_remote=remote("bash remote.sh "+stage,True).strip().splitlines()[-1].split()[0]
    name="result.tar.gz" if stage=="bundle" else "backup.tar.gz"
    dest=tmp/name
    scp(dest,name,True)
    assert hash_remote==sha(dest)
    unpack=tmp/("verified-"+hash_remote[:16])
    unpack.mkdir(exist_ok=True)
    with tarfile.open(dest) as t:
        assert all(m.isfile() or m.isdir() for m in t.getmembers())
        t.extractall(unpack,filter="data")
    evidence={}
    for line in (unpack/"remote.sha256").read_text(encoding="utf-8").splitlines():
        digest,path=line.split("  ",1)
        f=(ROOT if path.startswith("data/") else unpack)/path
        assert f.resolve().is_relative_to(ROOT.resolve())
        assert sha(f)==digest, path
        evidence[path]={"remote_sha256":digest,"bytes":f.stat().st_size}
    assert sha(ROOT/"locked.json")==sha(unpack/"locked.json")
    for path,item in evidence.items():
        f=ROOT/path
        if f.exists() and sha(f)!=item["remote_sha256"]:
            raise ValueError("Refusing to replace an existing different file "+path)
        if not f.exists():
            f.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(unpack/path,f)
        item["local_sha256"]=sha(f)
        assert item["local_sha256"]==item["remote_sha256"]
    for path in ("runs/完整/best.pt","runs/去位置编码/best.pt"):
        print(path,evidence[path])
    record="transfer" if stage=="bundle" else "backup"
    shutil.copyfile(unpack/"remote.sha256",ROOT/("checks/remote.sha256" if stage=="bundle" else "checks/backup.sha256"))
    dump(ROOT/"artifacts"/(record+".json"),dict(verified_utc=now(),archive_sha256=hash_remote,files=evidence))
    print("verified",len(evidence),"files")
