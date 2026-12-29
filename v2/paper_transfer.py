"""SSH-only dev study. No test upload, no test entry point, serialized checksummed downloads."""
import argparse,os,shlex,subprocess,tarfile,shutil,json,sys
from pathlib import Path
from corpus import ROOT,DATA,load,dump,sha,now
PART=ROOT/"paper_checks"
TMP=ROOT/".build"/"paper"
ART=ROOT/"artifacts"/"paper_checks"
for path in (TMP,ART):path.mkdir(parents=True,exist_ok=True)
os.chdir(ROOT)
FOLDER="transformer_repro/v2/paper_checks"
p=argparse.ArgumentParser()
p.add_argument("task",choices=["upload","start","status","fetch","verify","collect"])
p.add_argument("--host",default=os.getenv("NMT_HOST"))
p.add_argument("--limit",type=int,default=99)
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
def install(src,rel,digest):
    target=PART/rel
    assert target.resolve().is_relative_to(PART.resolve()) and rel.startswith(("checks/","runs/"))
    assert sha(src/rel)==digest
    if target.exists():assert sha(target)==digest
    else:
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src/rel,target)
    assert sha(target)==digest
def get(job,digest):
    tag=job.replace("/","_")
    name=tag+".tar.gz"
    archive=TMP/(digest+".tar.gz")
    if not archive.exists() or sha(archive)!=digest:
        copy(archive,"packs/"+name)
    assert sha(archive)==digest
    out=TMP/("checked-"+digest[:16])
    out.mkdir(exist_ok=True)
    with tarfile.open(archive,"r:gz") as tar:
        assert all(m.isdir() or m.isfile() for m in tar.getmembers())
        tar.extractall(out,filter="data")
    record={}
    manifest="checks/"+tag+".sha256"
    for line in (out/manifest).read_text(encoding="utf8").splitlines():
        h,f=line.split("  ",1)
        assert f.startswith("runs/"+job+"/") and "test_" not in f
        assert f not in record
        install(out,f,h)
        record[f]=h
    install(out,manifest,sha(out/manifest))
    logfile="checks/"+tag+".log"
    install(out,logfile,record["runs/"+job+"/train.log"])
    folder=PART/"runs"/job
    t=load(folder/"timing.json")
    cfg=load(folder/"config.json")
    assert cfg["plan_sha256"]==sha(PART/"plan.json")
    assert cfg["seed"]==int(job.split("/")[0]) and cfg["variant"]==job.split("/")[1]
    assert t["epochs"]==18 and t["checkpoint_sha256"]==sha(folder/"best.pt")==record["runs/"+job+"/best.pt"]
    stamp=dict(job=job,verified_utc=now(),archive_sha256=digest,manifest_sha256=sha(out/manifest),files=len(record),
               local_sha256=sha(folder/"best.pt"),remote_sha256=record["runs/"+job+"/best.pt"],
               bytes=(folder/"best.pt").stat().st_size)
    (ART/"transfers").mkdir(exist_ok=True)
    dump(ART/"transfers"/(tag+".json"),stamp)
    print("verified",job,t["best_epoch"],round(t["best_dev_bleu"],5),stamp["local_sha256"],flush=True)
plan=load(PART/"plan.json")
tags={job.replace("/","_"):job for job in plan["queue"]}
if args.task=="upload":
    pack=ROOT/".build"/"paper_input.tar.gz"
    with tarfile.open(pack,"r:gz") as t:
        assert not any("test.jsonl" in f for f in t.getnames())
        assert all(t.extractfile(f).read()==((ROOT if f.startswith("data/") else PART)/f).read_bytes() for f in t.getnames())
    print(ssh('set -e; cd "$HOME/transformer_repro/v2"; test -d .deps; mkdir paper_checks',False))
    copy(pack,pack.name,False)
    print(ssh(f"set -e; echo '{sha(pack)}  {pack.name}' | sha256sum -c -; tar xzf {pack.name}; sha256sum -c input.sha256; bash -n dev.sh; test ! -e data/test.jsonl; date -Is"))
elif args.task=="start":
    print(ssh(f"""set -e
test ! -e dev.pid
test ! -e data/test.jsonl
test -s ../classics/checks/test_done.json
echo '{sha(PART/"input.sha256")}  input.sha256' | sha256sum -c -
sha256sum --quiet -c input.sha256
nohup bash dev.sh > dev.out 2>&1 </dev/null & p=$!; echo "$p" > dev.pid; echo "dev study $p"; date -Is"""))
elif args.task=="status":
    print(ssh("""date -Is; grep -c '^DONE ' dev.out; grep -E '^DONE |^BEGIN | DEV=|^DEV_ONLY_' dev.out | tail -4; tail -1 dev.out | cut -c1-260; test ! -e data/test.jsonl"""))
elif args.task=="collect":
    # One read-only SSH session. Send small provenance files first, then the missing packs.
    # A completed pack is validated before being admitted. Never retry automatically.
    pending=[tag for tag in tags if not (ART/"transfers"/(tag+".json")).exists()]
    assert len(tags)==26 and all("/" not in x and ".." not in x for x in tags)
    names=["checks/completed.sha256","dev.out"]+["packs/"+tag+".tar.gz" for tag in pending]
    offsets={}
    previous=PART/"checks/completed.sha256"
    if previous.exists():
        for line in previous.read_text(encoding="utf8").splitlines():
            key,path=line.split("  ",1)
            if path in names and path.startswith("packs/") and len(key)==64 and all(c in "0123456789abcdef" for c in key):
                temp=TMP/(key+".incoming")
                if temp.exists():offsets[path]=(key,temp.stat().st_size)
    commands=[]
    for name in names:
        q=shlex.quote(name)
        n=offsets.get(name,("",0))[1]
        commands.append(f"sha256sum {q}\nwc -c < {q}\ntail -c +{n+1} -- {q}\n")
    remote='cd "$HOME/'+FOLDER+'" || exit 1\n'+"""set -e
test ! -e data/test.jsonl
test "$(find runs -name timing.json | wc -l)" -eq 26
test "$(grep -c '^DONE ' dev.out)" -eq 26
grep -q '^DEV_ONLY_FINISHED ' dev.out
sha256sum --quiet -c input.sha256
sha256sum --quiet -c checks/completed.sha256
for f in checks/*_*.sha256; do sha256sum --quiet -c "$f"; done
sha256sum input.sha256
"""+"".join(commands)
    def head(stream,path):
        header=stream.readline(8192).decode("utf8").rstrip("\r\n")
        if not header:raise ConnectionError("SSH closed while waiting for "+path)
        h,f=header.split("  ",1)
        assert f==path and len(h)==64 and all(x in "0123456789abcdef" for x in h)
        return h
    files={}
    listing={}
    def receive(child):
        stream=child.stdout
        files["input.sha256"]=head(stream,"input.sha256")
        assert files["input.sha256"]==sha(PART/"input.sha256")
        for name in names:
            digest=head(stream,name)
            size=int(stream.readline(32).strip())
            assert 0<size<100_000_000
            ispack=name.startswith("packs/")
            if ispack:assert listing[name]==digest
            dest=(TMP/(digest+".tar.gz")) if ispack else PART/("checks/full.log" if name=="dev.out" else name)
            stage=TMP/(digest+".incoming")
            prev,offset=offsets.get(name,(digest,0))
            assert prev==digest and 0<=offset<=size
            if offset:
                assert stage.stat().st_size==offset
                print("Resuming",name,offset,"/",size,flush=True)
            left=size-offset
            with stage.open("ab" if offset else "wb") as save:
                while left:
                    piece=stream.read(min(1024*256,left))
                    if not piece:raise ConnectionError(f"{name} stopped after {size-left} of {size} bytes")
                    save.write(piece)
                    left-=len(piece)
            if sha(stage)!=digest or stage.stat().st_size!=size:
                stage.replace(TMP/(digest+".invalid"))
                raise ValueError("bad checksum, discard partial transfer and retry: "+name)
            if dest.exists() and not ispack:assert sha(dest)==digest
            os.replace(stage,dest)
            if ispack:
                tag=Path(name).name[:-7]
                assert tag in pending
                get(tags[tag],digest)
            else:
                files[name]=digest
                if name=="checks/completed.sha256":
                    lines=dest.read_text(encoding="utf8").splitlines()
                    listing.update({v.split("  ")[1]:v.split()[0] for v in lines})
                    assert len(lines)==len(tags) and set(listing)=={"packs/"+t+".tar.gz" for t in tags}
                    for tag in set(tags)-set(pending):
                        assert load(ART/"transfers"/(tag+".json"))["archive_sha256"]==listing["packs/"+tag+".tar.gz"]
                else:
                    log=dest.read_text(encoding="utf8")
                    assert log.count("DEV_ONLY_FINISHED")==1 and log.count(" DEV=")==26*18
                    assert [x.split()[1] for x in log.splitlines() if x.startswith("DONE ")]==plan["queue"]
                print("Verified",name,digest,size,flush=True)
        assert stream.read(1)==b"" and child.wait(timeout=25)==0
    with subprocess.Popen(["ssh","-T",*conn,args.host,remote],stdout=subprocess.PIPE,stdin=subprocess.DEVNULL) as child:
        try:receive(child)
        finally:
            if child.poll() is None:child.terminate()
    for tag,job in tags.items():
        stamp=load(ART/"transfers"/(tag+".json"))
        assert stamp["archive_sha256"]==listing["packs/"+tag+".tar.gz"]
        assert stamp["remote_sha256"]==stamp["local_sha256"]==sha(PART/"runs"/job/"best.pt")
    dump(ART/"attestation.json",dict(verified_utc=now(),files=files,jobs=len(tags),test_file_absent=True))
    print("Checked all",len(tags),"dev runs. Newly fetched",len(pending))
elif args.task=="fetch":
    lines=ssh("set -e; test ! -e data/test.jsonl; for x in packs/*.sha256; do test ! -f \"$x\" || cat \"$x\"; done")
    listing={line.split("  ")[1].split("/")[-1][:-7]:line.split()[0] for line in lines.splitlines()}
    assert set(listing)<=set(tags)
    completed=0; count=0
    for tag,job in tags.items():
        if tag not in listing:continue
        sig=listing[tag]
        file=ART/"transfers"/(tag+".json")
        if file.exists():
            assert load(file)["archive_sha256"]==sig
            completed+=1
        elif count<args.limit:
            get(job,sig)
            count+=1
            completed+=1
    print("Local",completed,"of",len(tags),"remote ready",len(listing),flush=True)
elif args.task=="verify":
    h=ssh("""set -e; test -s checks/completed.sha256; test ! -e data/test.jsonl; sha256sum --quiet -c input.sha256
sha256sum --quiet -c checks/completed.sha256; for f in checks/*_*.sha256; do sha256sum --quiet -c "$f"; done
sha256sum input.sha256 checks/completed.sha256 dev.out""")
    files={x.split("  ")[1]:x.split()[0] for x in h.splitlines()}
    assert sha(PART/"input.sha256")==files["input.sha256"]
    for f,to in [("checks/completed.sha256","checks/completed.sha256"),("dev.out","checks/full.log")]:
        path=TMP/Path(f).name
        copy(path,f)
        assert sha(path)==files[f]
        target=PART/to
        if target.exists():assert sha(target)==files[f]
        else:shutil.copyfile(path,target)
    assert "DEV_ONLY_FINISHED" in (PART/"checks/full.log").read_text(encoding="utf8")
    listing={x.split("  ")[1].split("/")[-1][:-7]:x.split()[0] for x in (PART/"checks/completed.sha256").read_text(encoding="utf8").splitlines()}
    assert set(listing)==set(tags)
    for tag in tags:assert listing[tag]==load(ART/"transfers"/(tag+".json"))["archive_sha256"]
    dump(ART/"attestation.json",dict(verified_utc=now(),files=files,jobs=len(tags),test_file_absent=True))
    print("Checked all",len(tags),"dev runs")
