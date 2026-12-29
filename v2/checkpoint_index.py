"""Index the actual files independently of the 18-epoch analytical window."""
import argparse,csv,io
from corpus import ROOT,sha,load
ART=ROOT/"artifacts"
TARGET=ART/"checkpoints.csv"
def index(write=False):
    result=io.StringIO(newline="")
    out=csv.writer(result,lineterminator="\r\n")
    out.writerow(["用途","模型","种子","实际训练轮数","权重所对应轮次","参数量","字节数","权重相对路径","本地 SHA-256","远端 SHA-256","回传记录"])
    seen=set()
    total=0
    def row(label,path,evidence,entry,epochs):
        nonlocal total
        pt=ROOT/path
        assert pt.name=="best.pt" and path not in seen
        seen.add(path)
        size=pt.stat().st_size
        cfg=load(pt.parent/"config.json")
        t=load(pt.parent/"timing.json")
        hist=load(pt.parent/"dev_history.json")
        peak=max(hist,key=lambda v:v["dev_bleu"])
        assert len(hist)==epochs==t["epochs"] and t["best_epoch"]==peak["epoch"] and peak["dev_bleu"]==t["best_dev_bleu"]
        digest=sha(pt)
        assert digest==t["checkpoint_sha256"]==entry["local_sha256"]==entry["remote_sha256"]
        assert size==t["bytes"]
        total+=size
        out.writerow([label,pt.parent.name,cfg["seed"],epochs,t["best_epoch"],cfg["parameters"],size,path,digest,
                      entry["remote_sha256"],evidence.relative_to(ROOT).as_posix()])
    for prefix,name,title,epochs in (("","transfer.json","主实验",30),("classics/","classics/transfer.json","经典架构",30),
                                     ("appendix/","appendix_transfer.json","首轮开发集消融",18)):
        evidence=ART/name
        for rel,value in sorted(load(evidence)["files"].items()):
            if rel.endswith("/best.pt"):row(title,prefix+rel,evidence,value,epochs)
    assert len(seen)==7
    for tag in load(ROOT/"paper_checks/plan.json")["queue"]:
        evidence=ART/"paper_checks/transfers"/(tag.replace("/","_")+".json")
        row("三种子开发集复核","paper_checks/runs/"+tag+"/best.pt",evidence,load(evidence),18)
    assert len(seen)==33
    actual={p.relative_to(ROOT).as_posix() for part in ("runs","classics/runs","appendix/runs","paper_checks/runs") for p in (ROOT/part).rglob("best.pt")}
    assert seen==actual
    content=result.getvalue().encode("utf-8-sig")
    if write:TARGET.write_bytes(content)
    assert TARGET.read_bytes()==content
    print(len(seen),"checkpoints match all remote hashes,",total,"bytes.")
    return total
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--write",action="store_true")
    index(parser.parse_args().write)
