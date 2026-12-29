"""Pre-register optional dev-only comparisons in a physically separate directory.

This creates an isolated variant of the training program, using the exact main-run
network, batch code, optimizer and decoder. These jobs never have a test stage.
All variants get the same 18-epoch window, including the recorded main baseline.
"""
from pathlib import Path
import hashlib,json, shutil,tarfile
from corpus import ROOT,DATA,sha,dump,now,load
DEST=ROOT/"appendix"
BUILD=ROOT/".build"
names=["等宽单头","不缩放点积","可学习位置"]
def change(src,a,b):
    assert src.count(a)==1,(a,src.count(a))
    return src.replace(a,b)
def main():
    assert not (ROOT/"locked.json").exists()
    assert not (DEST/"runs").exists()
    DEST.mkdir(exist_ok=True)
    net=(ROOT/"network.py").read_text(encoding="utf-8")
    net=change(net,"import math\n","import math\nimport os\nVARIANT = os.environ['NMT_APPENDIX']\n")
    net=change(net,"MAXIMUM = 128","if VARIANT=='等宽单头': HEADS=1\nMAXIMUM = 128")
    net=change(net,"((WIDTH//HEADS) ** -0.5)","(1. if VARIANT=='不缩放点积' else (WIDTH//HEADS) ** -0.5)")
    net=change(net,"    def embed(self, table, ids, offset=0):",'''        if VARIANT=="可学习位置":
            # Match the baseline's initial sinusoids and sharing. Only trainability changes.
            del self.pe
            self.pe=nn.Parameter(sinusoid())

    def embed(self, table, ids, offset=0):''')
    runner=(ROOT/"nmt_experiment.py").read_text(encoding="utf-8")
    runner=change(runner,'MODELS = {"完整":True,"去位置编码":False}','MODELS = {os.environ["NMT_APPENDIX"]:True}')
    runner=change(runner,'min_epochs=18,max_epochs=30,patience=6','min_epochs=18,max_epochs=18,patience=6')
    runner=change(runner,'examples=EXAMPLE_RULE,demo=DEMO','variant=os.environ["NMT_APPENDIX"],scope="dev only; best within epochs 1..18",\n          position_type="learnable shared sinusoid-initialized" if os.environ["NMT_APPENDIX"]=="可学习位置" else "fixed sinusoid",\n          scaled_dot_product=os.environ["NMT_APPENDIX"]!="不缩放点积"')
    runner=change(runner,'if MODELS[name]:','if name=="完整":')
    runner=change(runner,'assert args.name is not None and (CHECK/"bench.json").exists()','assert args.name==os.environ["NMT_APPENDIX"] and (ROOT/"plan.json").exists()')
    for f,s in [("network.py",net),("nmt_experiment.py",runner)]:
        compile(s,f,"exec")
        (DEST/f).write_bytes(s.encode("utf-8"))
    for f in ("scoring.py","corpus.py"):shutil.copyfile(ROOT/f,DEST/f)
    shell='''#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
source "$HOME/Ascend/cann-9.0.0/set_env.sh" || exit 1
set -eo pipefail
export PYTHONPATH="$PWD/../.deps:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 PYTHONUTF8=1
test ! -e data/test.jsonl
mkdir -p checks
sha256sum -c input.sha256
for variant in 等宽单头 不缩放点积 可学习位置; do
    if test -s "runs/$variant/timing.json"; then continue; fi
    export NMT_APPENDIX="$variant"
    python -u nmt_experiment.py train --name "$variant" 2>&1 | tee "checks/$variant.log"
    cp "checks/$variant.log" "runs/$variant/train.log"
done
find runs -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > remote.sha256
tar czf dev_only.tar.gz runs checks remote.sha256 plan.json
sha256sum dev_only.tar.gz
'''
    (DEST/"dev_only.sh").write_bytes(shell.encode("utf-8"))
    files={f:DEST/f for f in ["network.py","corpus.py","scoring.py","nmt_experiment.py","dev_only.sh"]}
    files.update({"data/"+f:DATA/f for f in ["train.jsonl","val.jsonl","vocab.json","tokenizer.json","audit.json"]})
    evidence=dict(created_utc=now(),names=names,epochs=18,score="dev only; highest BLEU of epochs 1..18",
         main_scope="first 18 epochs of complete model, reused without re-training",
         test_data_excluded=True,scripts_and_inputs={p:sha(f) for p,f in files.items()},
         changes=["256-wide single head instead of four 64-wide heads, still scaled",
                  "four heads, raw QK scores, no division by sqrt(64)",
                  "same shared sinusoid table as initialization, trainable instead of fixed"])
    dump(DEST/"plan.json",evidence)
    files["plan.json"]=DEST/"plan.json"
    (DEST/"input.sha256").write_bytes("".join(f"{sha(f)}  {p}\n" for p,f in files.items()).encode())
    files["input.sha256"]=DEST/"input.sha256"
    with tarfile.open(BUILD/"dev_only_input.tar.gz","w:gz",compresslevel=4) as tar:
        for name,path in files.items():tar.add(path,arcname=name)
    print("Frozen",evidence["created_utc"],sha(DEST/"plan.json"),sha(BUILD/"dev_only_input.tar.gz"))
if __name__=="__main__":
    main()
