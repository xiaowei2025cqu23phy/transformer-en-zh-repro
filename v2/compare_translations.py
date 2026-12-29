"""Compare frozen translations by English phrase or group index; standard library only, no model invocation."""
import argparse,json
from corpus import ROOT,key,load,sha

def select(folder,phase,query):
    path=folder/(phase+"_predictions.jsonl")
    parent=folder.parents[1]
    if phase=="test":
        record=load(folder/"test_metrics.json")
        assert record["lock_sha256"]==sha(parent/"locked.json")
        assert record["predictions_sha256"]==sha(path)
    else:
        manifest=parent/"checks"/"remote.sha256"
        digests=dict(line.split("  ",1)[::-1] for line in manifest.read_text(encoding="utf8").splitlines())
        assert digests[path.relative_to(parent).as_posix()]==sha(path)
    with path.open(encoding="utf8") as f:
        for line in f:
            r=json.loads(line)
            if (r["id"]==query if isinstance(query,int) else r["key"]==query):
                return r

def lookup(phrase=None,index=None,phase=None):
    folders={"Transformer":ROOT/"runs/完整","GRU":ROOT/"classics/runs/GRU","CNN":ROOT/"classics/runs/CNN",
             "去掉位置编码":ROOT/"runs/去位置编码"}
    query=index if index is not None else key(phrase)
    for split in ([phase] if phase else ["test","dev"]):
        records={k:select(f,split,query) for k,f in folders.items()}
        sample=records["Transformer"]
        if sample is None:
            assert all(r is None for r in records.values())
            continue
        assert all(all(v[k]==sample[k] for k in ("key","en","refs","id","lines","attributions")) for v in records.values())
        return dict(split=split,id=sample["id"],english=sample["en"],refs=sample["refs"],
                    predictions={k:r["prediction"] for k,r in records.items()},credits=sample["attributions"])
    return None

if __name__=="__main__":
    ap=argparse.ArgumentParser(description="按原句或序号对照四份已保存的译文，不运行模型。")
    ap.add_argument("english",nargs="?")
    ap.add_argument("--id",type=int)
    ap.add_argument("--split",choices=["dev","test"])
    ap.add_argument("--json",action="store_true")
    options=ap.parse_args()
    if bool(options.english)==(options.id is not None):ap.error("请输入英文，或者给出 --id 序号。")
    if options.id is not None and not options.split:options.split="test"
    item=lookup(options.english,options.id,options.split)
    if not item:ap.error("没有匹配的已保存译文。")
    if options.json:print(json.dumps(item,ensure_ascii=False,indent=2))
    else:
        print(("测试集" if item["split"]=="test" else "开发集")+f"第 {item['id']} 句")
        print("英文　"+item["english"])
        print("参考　"+" / ".join(item["refs"]))
        for model,text in item["predictions"].items():
            print(model+"　"+text)
        print("来源与署名见原始语料，参考中文已转为简体。")
        print(*item["credits"],sep="\n")
