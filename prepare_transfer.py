"""Verify only local preprocessing, prepare a compressed training bundle that excludes test data."""
from pathlib import Path
import json, tarfile
from corpus import ROOT,DATA,read,load,group,vocab,sha,dump,key,DEMO,POSITIONS
from scoring import score

def main():
    print("Corpus and metric check",flush=True)
    assert abs(score(["我爱中国。","今天天气真好！"],[["我爱中国。"],["天气真好！","今天天气真好！"]])["bleu"]-100)<1e-6
    assert score(["你好中国！"],[["今天下雨。"]])["bleu"]==0
    sets={}
    for k in ("train","val","test"):
        rows=read(k)
        if k=="train":
            assert vocab(rows)==load(DATA/"vocab.json")
        sets[k]={r["key"] for r in rows}
    assert not (sets["train"]&sets["val"] or sets["val"]&sets["test"] or sets["train"]&sets["test"])
    assert all(key(DEMO) not in sets[k] for k in ("train","val")) and key(DEMO) in sets["test"]
    assert len(sets["test"])>=max(POSITIONS)
    assert sha(ROOT/"corpus.py")==load(DATA/"audit.json")["parser_sha256"]
    files=[ROOT/f for f in ("corpus.py","network.py","scoring.py","nmt_experiment.py","final_eval.py","remote.sh")]
    for p in files:
        if p.suffix==".py":
            compile(p.read_bytes(),str(p),"exec")
        elif p.suffix==".sh":
            assert b'\r' not in p.read_bytes()
    files += [DATA/f for f in ("train.jsonl","val.jsonl","tokenizer.json","vocab.json","audit.json")]
    wheels=sorted((ROOT/".build"/"wheels").glob("*.whl"))
    assert len(wheels)==5
    dest=ROOT/".build"/"train_input.tar.gz"
    manifest={}
    with tarfile.open(dest,mode="w:gz",compresslevel=4) as tar:
        for f in files+wheels:
            p="wheels/"+f.name if f in wheels else f.relative_to(ROOT).as_posix()
            assert "test.jsonl" not in p and "archive" not in p
            tar.add(f,arcname=p)
            manifest[p]=sha(f)
    info=dict(training_archive_sha256=sha(dest),files=manifest,test_in_archive=False,bytes=dest.stat().st_size,
              schema_ok=True,split_disjoint=True,demo_held_out=True,bleu_perfect_and_zero_passed=True)
    print(json.dumps(info,ensure_ascii=False,indent=2))
    dump(ROOT/"artifacts"/"upload_manifest.json",info)
if __name__=="__main__":
    main()
