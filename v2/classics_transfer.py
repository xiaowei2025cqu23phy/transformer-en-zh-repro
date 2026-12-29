"""SSH-only deployment, locking, test launch and checksum-verified return of the classic models."""
import argparse,os,shlex,subprocess,tarfile,shutil,json,sys
from pathlib import Path
from corpus import ROOT,DATA,load,dump,sha,now
PART=ROOT/"classics"
TMP=ROOT/".build"/"classics"
TMP.mkdir(exist_ok=True,parents=True)
ART=ROOT/"artifacts"/"classics"
ART.mkdir(exist_ok=True,parents=True)
os.chdir(ROOT)
FOLDER="transformer_repro/v2/classics"
p=argparse.ArgumentParser()
p.add_argument("task",choices=["upload","start","status","backup","lock","test","fetch"])
p.add_argument("name",choices=["GRU","CNN"],nargs="?")
p.add_argument("--host",default=os.getenv("NMT_HOST"))
args=p.parse_args()
if not args.host or args.host.startswith("-"):p.error("Set NMT_HOST to your configured SSH alias.")
conn=["-o","BatchMode=yes","-o","ConnectionAttempts=1","-o","ConnectTimeout=16","-o","ServerAliveInterval=15","-o","ServerAliveCountMax=3"]
def ssh(cmd,cd=True):
    if cd:cmd='cd "$HOME/'+FOLDER+'" || exit 1; '+cmd
    return subprocess.run(["ssh",*conn,args.host,cmd],stdout=subprocess.PIPE,check=True).stdout.decode("utf-8").strip()
def copy(local,name,down=True):
    other=args.host+":"+FOLDER+"/"+name
    path=os.path.relpath(local,ROOT)
    operands=[other,path] if down else [path,other]
    subprocess.run(["scp","-q",*conn,*operands],check=True)
def retrieve(fname,digest):
    dest=TMP/fname
    copy(dest,fname)
    assert sha(dest)==digest
    out=TMP/("checked-"+digest[:16])
    out.mkdir(exist_ok=True)
    with tarfile.open(dest,"r:gz") as tar:
        assert all(m.isdir() or m.isfile() for m in tar.getmembers())
        tar.extractall(out,filter="data")
    return out
def install(src,rel,digest):
    target=PART/rel
    assert target.resolve().is_relative_to(PART.resolve())
    if target.exists():
        if sha(target)!=digest:raise RuntimeError("Refusing to overwrite a different file "+rel)
    else:
        assert src.exists() and digest==sha(src)
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,target)
    assert sha(target)==digest
    return dict(remote_sha256=digest,local_sha256=sha(target),bytes=target.stat().st_size)
def launch(which):
    if which=="train":
        print(ssh("""set -e; test ! -d runs/GRU; test ! -f data/test.jsonl; sha256sum beam.py corpus.py engine.py gru.py scoring.py unit_checks.py run.sh plan.json > checks/gru_start.sha256; sha256sum cnn.py classics_plan.md > checks/cnn_start.sha256
nohup bash run.sh fit GRU > checks/GRU.out 2>&1 </dev/null & a=$!; echo "$a" > checks/GRU.pid
nohup bash next_model.sh > checks/CNN.out 2>&1 </dev/null & b=$!; echo "$b" > checks/CNN.pid; echo "$a $b"; date -Is"""))
    else:
        digest=sha(PART/"locked.json")
        print(ssh(f"""set -e; test ! -e checks/test_started.json; test ! -e checks/test.pid; echo '{digest}  locked.json' | sha256sum -c -
nohup bash run.sh test {digest} > checks/test.out 2>&1 </dev/null & p=$!; echo "$p" > checks/test.pid; echo "test $p"; date -Is"""))
def backup(name):
    assert name in ["GRU","CNN"]
    package=f"backup_{name}.tar.gz"
    print("Checking remote",name,flush=True)
    lines=ssh(f"set -e; test -s runs/{name}/timing.json; test -s runs/{name}/train.log; tar czf {package} runs/{name}; sha256sum {package} runs/{name}/best.pt").splitlines()
    archive,weight=[r.split()[0] for r in lines[-2:]]
    print("remote",name,weight,flush=True)
    items=retrieve(package,archive)
    folder=items/"runs"/name
    assert sha(folder/"best.pt")==weight==load(folder/"timing.json")["checkpoint_sha256"]
    for path in folder.rglob("*"):
        if path.is_file():install(path,path.relative_to(items).as_posix(),sha(path))
    dst=PART/"runs"/name/"best.pt"
    stamp=dict(name=name,verified_utc=now(),archive_sha256=archive,remote_sha256=weight,local_sha256=sha(dst),
               local_path=dst.relative_to(ROOT).as_posix(),bytes=dst.stat().st_size)
    print(stamp,flush=True)
    dump(ART/f"backup_{name}.json",stamp)
def fetch():
    for name in ["GRU","CNN"]:
        if not (ART/f"backup_{name}.json").exists():backup(name)
    lines=ssh("""set -eo pipefail; test -s checks/test_done.json; test -s checks/test.log
find runs data checks -type f ! -name '*.pid' ! -name '*.out' ! -name 'remote.sha256' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > remote.sha256
sha256sum *.py run.sh next_model.sh plan.json plan.sha256 locked.json classics_plan.md >> remote.sha256
tar czf evidence.tar.gz remote.sha256 *.py plan.json plan.sha256 locked.json classics_plan.md run.sh next_model.sh checks runs/*/test*; sha256sum evidence.tar.gz remote.sha256""").splitlines()
    digest,mhash=[r.split()[0] for r in lines[-2:]]
    dest=retrieve("evidence.tar.gz",digest)
    assert sha(dest/"remote.sha256")==mhash
    evidence={}
    for line in (dest/"remote.sha256").read_text(encoding="utf8").splitlines():
        h,f=line.split("  ",1)
        assert f not in evidence
        assert not f.startswith("data/") or sha(ROOT/f)==h
        source=ROOT/f if f.startswith("data/") else dest/f
        evidence[f]=install(source,f,h)
    install(dest/"remote.sha256","checks/remote.sha256",mhash)
    # The unmodified registration memo was also archived in the subdirectory.
    # Keep its original relative link valid without editing the remote source.
    install(ROOT/"classics_plan.json","classics_plan.json",sha(PART/"plan.json"))
    assert all("runs/"+name+"/best.pt" in evidence for name in ("GRU","CNN"))
    dump(ART/"transfer.json",dict(verified_utc=now(),archive_sha256=digest,manifest_sha256=mhash,files=evidence))
    print("Verified",len(evidence),"items, manifest",mhash)
    for name in ["GRU","CNN"]:print(name,load(PART/"runs"/name/"test_metrics.json")["bleu"],evidence["runs/"+name+"/best.pt"])
if args.task=="upload":
    # Execute only against a new copy of the experiment.
    assert sha(ROOT/"classics_plan.json")==sha(PART/"plan.json")
    assert sha(ROOT/"locked.json")==load(PART/"plan.json")["main_lock_sha256"]
    assert not (PART/"locked.json").exists() and not (PART/"runs").exists()
    pack=TMP/"classic_input.tar.gz"
    with tarfile.open(pack,"w:gz") as tar:
        for path in list(PART.glob("*.py"))+[PART/f for f in ("run.sh","next_model.sh","plan.json","plan.sha256")]:
            tar.add(path,arcname=path.name)
        tar.add(ROOT/"classics_plan.md",arcname="classics_plan.md")
        for f,h in load(PART/"plan.json")["data_sha256"].items():
            if f=="test.jsonl":continue
            assert sha(DATA/f)==h
            tar.add(DATA/f,arcname="data/"+f)
    print(ssh('set -e; cd "$HOME/transformer_repro/v2"; test -f locked.json; test -d .deps; mkdir classics; mkdir classics/checks',False))
    copy(pack,pack.name,False)
    print(ssh(f"set -e; echo '{sha(pack)}  {pack.name}' | sha256sum -c -; tar xzf {pack.name}; sha256sum -c plan.sha256"))
elif args.task=="start":launch("train")
elif args.task=="status":
    print(ssh("date -Is; for f in checks/GRU.out checks/CNN.out checks/test.out; do if test -f \"$f\"; then tail -n 5 \"$f\"; fi; done"))
elif args.task=="backup":backup(args.name)
elif args.task=="lock":
    print(ssh("set -eo pipefail; if ! test -s locked.json; then bash run.sh lock; fi; sha256sum locked.json"))
    copy(TMP/"locked.json","locked.json")
    checksum=ssh("sha256sum locked.json").split()[0]
    assert sha(TMP/"locked.json")==checksum
    lock=load(TMP/"locked.json")
    assert lock["plan_sha256"]==sha(ROOT/"classics_plan.json")==sha(PART/"plan.json")
    assert lock["main_lock_sha256"]==sha(ROOT/"locked.json")
    assert all(all(sha(PART/f)==h for f,h in m["scripts"].items()) for m in lock["models"].values())
    assert lock["evaluation_sha256"]==sha(PART/"evaluate.py")
    install(TMP/"locked.json","locked.json",checksum)
    print("Verified lock",checksum)
elif args.task=="test":
    lock=load(PART/"locked.json")
    assert sha(ROOT/"locked.json")==lock["main_lock_sha256"]
    assert lock["test_sha256"]==sha(DATA/"test.jsonl")
    assert lock["test_absent_from_classics"] and len(lock["models"])==2
    got=ssh("set -e; test ! -f checks/test_started.json; test ! -f checks/test.pid; sha256sum locked.json").split()[0]
    assert got==sha(PART/"locked.json")
    copy(DATA/"test.jsonl","data/test.jsonl",False)
    launch("test")
elif args.task=="fetch":fetch()
