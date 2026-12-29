"""Generate an isolated, dev-only trainer using the audited main update loop, optimizer and beam code."""
import os,sys,shutil,tarfile,hashlib
from pathlib import Path
from corpus import ROOT,DATA,load,dump,sha,now
P=ROOT/"paper_checks"
PLAN=load(P/"plan.json")
def replace(x,before,after):
    assert x.count(before)==1,before
    return x.replace(before,after)
def write(name,s):
    if name.endswith(".py"):compile(s,name,"exec")
    f=P/name
    if f.exists():assert f.read_text(encoding="utf8")==s,f
    else:f.write_bytes(s.encode("utf8"))
def create():
    assert all(sha(ROOT/k)==h for k,h in PLAN["anchors"].items())
    assert all(sha(DATA/k)==h for k,h in PLAN["inputs"].items())
    assert not (P/"data/test.jsonl").exists()
    for f in ("classics/beam.py","classics/gru.py","classics/cnn.py","scoring.py","corpus.py"):
        write(Path(f).name,(ROOT/f).read_text(encoding="utf8"))
    write("classic_specs.json",(ROOT/"classics_plan.json").read_text(encoding="utf8"))
    net=(ROOT/"appendix/network.py").read_text(encoding="utf8")
    net=replace(net,"NMT_APPENDIX","NMT_VARIANT")
    net=replace(net,"MAXIMUM = 128",'''if VARIANT=="前馈减半": INNER=512
if VARIANT=="关闭随机失活": DROP=0.
DK=32 if VARIANT=="查询键减半" else WIDTH//HEADS
MAXIMUM = 128''')
    net=replace(net,"self.query, self.key, self.value, self.out = [nn.Linear(WIDTH, WIDTH) for _ in range(4)]",
                 '''self.query, self.key = [nn.Linear(WIDTH, HEADS*DK) for _ in range(2)]
        self.value, self.out = [nn.Linear(WIDTH, WIDTH) for _ in range(2)]''')
    net=replace(net,"HEADS, WIDTH//HEADS).transpose", "HEADS, x.size(-1)//HEADS).transpose")
    net=replace(net,"else (WIDTH//HEADS) ** -0.5","else DK ** -0.5")
    write("network.py",net)
    src=(ROOT/"appendix/nmt_experiment.py").read_text(encoding="utf8")
    prefix=src[:src.index("from network import")]
    fit=src[src.index("def script_hashes"):src.index("@torch.no_grad()\ndef checks")]+src[src.index("def snapshot"):src.index("def main():")]
    fit=replace(fit,'net=Translator(len(voc["en"]),len(voc["zh"]),positions)','net=create_model(len(voc["en"]),len(voc["zh"]))')
    fit=replace(fit,'assert vocab(train)==voc','assert sha(DATA/"vocab.json")==PLAN["inputs"]["vocab.json"]')
    fit=replace(fit,'net,params,init=make_model(voc,MODELS[name])','net,params,init=make_model(voc,None)\n    assert params==PLAN["changes"][name]["parameters"]')
    fit=fit[:fit.index("    config=dict(**HP,positions=")]+'''    config=dict(**HP,parameters=params,initial_sha256=init)
    assert config["steps_per_epoch"]==math.ceil(len(data)/config["batch"])
'''+fit[fit.index("    snapshot(folder,env,config)"):]
    fit=fit[:fit.index('    if name=="完整":')]+fit[fit.index("    best=None"):]
    include='''from scoring import rescore
PLAN=load(ROOT/"plan.json")
TAG=sys.argv[1]
assert TAG in PLAN["queue"]
SEED,NAME=TAG.split("/")
os.environ["NMT_VARIANT"]=NAME
RUNS=ROOT/"runs"/SEED
LOCK=ROOT/"locked.json"
SRC=("corpus.py","scoring.py","trainer.py","plan.json","classic_specs.json","network.py","gru.py","cnn.py","beam.py","dev.sh")
HP=dict(PLAN["shared"],seed=int(SEED),variant=NAME,scope="dev only, epochs 1..18",plan_sha256=sha(ROOT/"plan.json"))
if NAME in ("GRU","CNN"):
    from beam import smooth_loss,translate
    if NAME=="GRU":
        from gru import Translator as create_model
    else:
        from cnn import Translator as create_model
    spec=load(ROOT/"classic_specs.json")["models"][NAME]
    HP.update({k:v for k,v in spec.items() if k!="parameters"})
    HP["model"]=NAME
else:
    from network import Translator,smooth_loss,translate,WIDTH,HEADS,INNER,DEPTH,DROP,DK
    HP.update(positions=NAME!="去位置编码",position_type="off" if NAME=="去位置编码" else "learned, sinusoidal initialization" if NAME=="可学习位置" else "fixed sinusoid",
         encoder_layers=DEPTH,decoder_layers=DEPTH,heads=HEADS,query_key_per_head=DK,value_per_head=WIDTH//HEADS,
         scaled_dot_product=NAME!="不缩放点积",norm="Post-LN",activation="ReLU",ffn=INNER,dropout=DROP,
         label_smoothing=0. if NAME=="关闭标签平滑" else .1)
    def create_model(ns,nt):
        return Translator(ns,nt,positions=HP["positions"])

'''
    final='''
if __name__=="__main__":
    assert not (DATA/"test.jsonl").exists()
    assert all(sha(DATA/f)==h for f,h in PLAN["inputs"].items())
    assert not (RUNS/NAME).exists()
    fit(NAME,setup())
'''
    write("trainer.py",prefix+include+fit+final)
    write("jobs.txt","".join(k+"\n" for k in PLAN["queue"]))
    shell=r'''#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
source "$HOME/Ascend/cann-9.0.0/set_env.sh" || exit 1
set -eo pipefail
export PYTHONPATH="$PWD/../.deps:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
test ! -e data/test.jsonl
mkdir -p checks packs
sha256sum -c input.sha256
while IFS= read -r job; do
    test ! -e data/test.jsonl
    tag="${job//\//_}"
    if test -s "packs/$tag.sha256"; then sha256sum -c "packs/$tag.sha256"; continue; fi
    if ! test -s "runs/$job/timing.json"; then
        echo "BEGIN $job $(date -Is)"
        python -u trainer.py "$job" </dev/null 2>&1 | tee "checks/$tag.log"
    fi
    test -s "runs/$job/timing.json"
    cp "checks/$tag.log" "runs/$job/train.log"
    find "runs/$job" -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "checks/$tag.sha256"
    tar czf "packs/$tag.tar.gz" "runs/$job" "checks/$tag.sha256" "checks/$tag.log"
    sha256sum "packs/$tag.tar.gz" > "packs/$tag.sha256"
    echo "DONE $job $(date -Is)"
done < jobs.txt
test ! -e data/test.jsonl
sha256sum -c input.sha256
cat packs/*.sha256 > checks/completed.sha256
echo "DEV_ONLY_FINISHED $(date -Is)"
'''
    write("dev.sh",shell)
    files={k:P/k for k in ("network.py","scoring.py","corpus.py","beam.py","gru.py","cnn.py","trainer.py","classic_specs.json","dev.sh","jobs.txt","plan.json","plan.md")}
    files.update({"data/"+f:DATA/f for f in PLAN["inputs"]})
    write("input.sha256","".join(f"{sha(path)}  {name}\n" for name,path in files.items()))
    files["input.sha256"]=P/"input.sha256"
    dest=ROOT/".build"/"paper_input.tar.gz"
    dest.parent.mkdir(exist_ok=True)
    with tarfile.open(dest,"w:gz",compresslevel=3) as tar:
        for name,path in files.items():tar.add(path,arcname=name)
    print("INPUT",sha(P/"input.sha256"),sha(dest),dest.stat().st_size)
if __name__=="__main__":create()
