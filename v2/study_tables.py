"""Shared, read-only development tables. Reconstruct every statistic from the 33 histories."""
from __future__ import annotations
from math import fsum, sqrt, isclose
from corpus import ROOT, load, sha
P=ROOT/"paper_checks"
D=ROOT/"artifacts/paper_checks"
SETS=(
    ("完整", "完整 Transformer", "基准", "完整模型"),
    ("等宽单头", "四头改为等宽单头", "表 3(A)", "四头改单头"),
    ("查询键减半", "查询和键的维度减半", "表 3(B)", "查询和键减半"),
    ("前馈减半", "前馈层宽度减半", "表 3(C)", "前馈层减半"),
    ("关闭随机失活", "关闭随机失活（dropout）", "表 3(D)", "关闭 dropout"),
    ("关闭标签平滑", "关闭标签平滑", "表 3(D)", "关闭标签平滑"),
    ("可学习位置", "位置编码改为可学习", "表 3(E)", "可学习位置"),
    ("不缩放点积", "取消点积缩放", "自设", "不缩放点积"),
    ("去位置编码", "去掉两端的位置编码", "自设", "去掉位置编码"),
    ("GRU", "GRU（循环网络）", "表 2", "GRU"),
    ("CNN", "CNN（卷积网络）", "表 2", "CNN"),
)
NAMES=tuple(r[0] for r in SETS)
SEEDS=(2026,42,7)

def signed(v):
    return f"{v:+.2f}".replace("-","−")

def display(s):
    return f"{s['mean']:.2f} ± {s['sd']:.2f}"

def check_num(x,y):
    assert isclose(x,y,abs_tol=1e-10,rel_tol=0),(x,y)

def mean_sd(xs):
    mean=fsum(xs)/len(xs)
    return mean,sqrt(fsum((x-mean)**2 for x in xs)/(len(xs)-1))

def get_study():
    plan=load(P/"plan.json")
    stats=load(D/"summary.json")
    cells=load(D/"runs.json")
    att=load(D/"attestation.json")
    assert att["jobs"]==26 and att["test_file_absent"]
    assert att["files"]=={"input.sha256":sha(P/"input.sha256"),"checks/completed.sha256":sha(P/"checks/completed.sha256"),"dev.out":sha(P/"checks/full.log")}
    packs={line.split("  ")[1]:line.split("  ")[0] for line in (P/"checks/completed.sha256").read_text(encoding="utf8").splitlines()}
    assert len(packs)==len(plan["queue"])==26
    runfiles=list((P/"runs").glob("*/*/timing.json"))
    assert len(runfiles)==len(list((P/"runs").glob("*/*/best.pt")))==len(list((D/"transfers").glob("*.json")))==26
    assert {t.parent.relative_to(P/"runs").as_posix() for t in runfiles}==set(plan["queue"])
    assert stats["plan_sha256"]==sha(P/"plan.json") and stats["inputs_sha256"]==sha(P/"input.sha256")
    assert stats["complete"] and not stats["unverified"] and stats["dev_only"] and stats["no_new_test"]
    assert stats["new_fits"]==26 and stats["reused"]==7 and stats["records"]==33
    assert stats["verified_steps"]==93600 and stats["verified_dev_rows"]==80028
    assert tuple(stats["models"])==NAMES and tuple(stats["seeds"])==SEEDS
    assert len(cells)==33 and set(cells)==set(plan["queue"])|set(plan["reuse_first_18"])
    assert set(cells)=={f"{s}/{k}" for s in SEEDS for k in NAMES}
    assert not list(P.rglob("test*.json*"))
    raw={"best":{},"last":{}}
    for k in NAMES:
        peaks,finals=[],[]
        for s in SEEDS:
            tag=f"{s}/{k}"
            folder=ROOT/plan["reuse_first_18"].get(tag,"paper_checks/runs/"+tag)
            record=cells[tag]
            assert (ROOT/record["path"]).resolve()==folder.resolve()
            assert sha(folder/"dev_history.json")==record["history_sha256"]
            h=load(folder/"dev_history.json")[:18]
            assert len(h)==18 and all(row["epoch"]==i and row["step"]==i*200 and row["dev"]["sentences"]==3078 for i,row in enumerate(h,1))
            assert [row["dev_bleu"] for row in h]==record["dev"]
            if tag in plan["queue"]:
                tr=load(D/"transfers"/(tag.replace("/","_")+".json"))
                t=load(folder/"timing.json")
                assert tr["archive_sha256"]==packs["packs/"+tag.replace("/","_")+".tar.gz"]
                assert tr["job"]==tag and tr["bytes"]==t["bytes"]==(folder/"best.pt").stat().st_size
                assert sha(folder/"best.pt")==record["weights"]["sha256"]==tr["local_sha256"]==tr["remote_sha256"]==t["checkpoint_sha256"]
                assert t["best_epoch"]==record["best_epoch"] and t["best_dev_bleu"]==record["best_dev"]
                assert record["weights"]["strict_load"] and record["weights"]["finite"]
                assert record["training"]["verified_steps"]==3600 and record["scoring"]["sentence_count"]==3078
                assert max(abs(record["scoring"][metric]-record["best_dev"]) for metric in ("sacrebleu","independent","stored"))<1e-8
                env=load(folder/"env.json")
                assert "910B3" in env["device_name"] and not env["amp"] and not env["hf32_conv"] and not env["hf32_matmul"]
                assert env["sacrebleu"]=="2.5.1" and record["weights"]["dtype"]=="float32"
                assert sha(folder/"vocab.json")==sha(ROOT/"data/vocab.json")
                assert sha(folder/"tokenizer.json")==sha(ROOT/"data/tokenizer.json")
            best=max(h,key=lambda row:row["dev_bleu"])
            assert best["epoch"]==record["best_epoch"] and best["dev_bleu"]==record["best_dev"]
            assert h[-1]["dev_bleu"]==record["epoch18"]
            peaks.append(best["dev_bleu"])
            finals.append(h[-1]["dev_bleu"])
        raw["best"][k]=peaks
        raw["last"][k]=finals
    for section,rows in raw.items():
        for k,values in rows.items():
            r=stats[section][k]
            deltas=[x-ref for x,ref in zip(values,rows["完整"],strict=True)]
            assert r["scores"]==values and r["paired"]==deltas
            for field,x in zip(("mean","sd","mean_delta","sd_delta"),(*mean_sd(values),*mean_sd(deltas)),strict=True):
                check_num(r[field],x)
            assert r["positive"]==sum(v>0 for v in deltas) and r["negative"]==sum(v<0 for v in deltas)
    return stats,cells

def main_table(stats):
    data=stats["best"]
    rows=[]
    for name,title,ref,_ in SETS:
        r=data[name]
        rows.append([title,ref,display(r),signed(r["mean_delta"]) if name!="完整" else "—"])
    return rows

# Slide 11 includes a baseline, six Table 3 variants and both custom controls.
# Each of the 27 seed-level observations is traceable to its saved history.
SLIDE_SETS=SETS[:9]
def slide_data():
    p=load(P/"plan.json")
    assert tuple(p["seeds"])==SEEDS
    rows={}
    for name,_,ref,label in SLIDE_SETS:
        values=[]
        evidence=[]
        for seed in SEEDS:
            tag=f"{seed}/{name}"
            folder=ROOT/p["reuse_first_18"].get(tag,"paper_checks/runs/"+tag)
            f=folder/"dev_history.json"
            h=load(f)[:18]
            assert len(h)==18 and all(r["step"]==i*200 and r["epoch"]==i and r["dev"]["sentences"]==3078 for i,r in enumerate(h,1))
            assert load(folder/"config.json")["seed"]==seed
            peak=max(h,key=lambda r:r["dev_bleu"])
            if tag in p["queue"]:
                tagfile=tag.replace("/","_")
                stamp=load(D/"transfers"/(tagfile+".json"))
                manifest=P/"checks"/(tagfile+".sha256")
                assert stamp["manifest_sha256"]==sha(manifest)
                assert sha(f)+"  "+f.relative_to(P).as_posix() in manifest.read_text(encoding="utf8").splitlines()
                assert peak["dev_bleu"]==load(folder/"dev_metrics.json")["bleu"]
            values.append(peak["dev_bleu"])
            evidence.append(dict(seed=seed,epoch=peak["epoch"],path=f.relative_to(ROOT).as_posix(),sha256=sha(f)))
        gaps=[a-b for a,b in zip(values,rows["完整"]["scores"] if rows else values,strict=True)]
        rows[name]=dict(scores=values,mean=mean_sd(values)[0],mean_delta=mean_sd(gaps)[0],paired=gaps,
                        source=evidence,ref=ref,label=label)
    return dict(seeds=list(SEEDS),split="dev",epochs=18,metric="max char BLEU, then paired mean",rows=rows,
                plan_sha256=sha(P/"plan.json"))
