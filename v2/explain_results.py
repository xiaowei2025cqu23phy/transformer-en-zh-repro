"""Describe the already-recorded BLEU factors and paired outputs. Never run inference here."""
from corpus import ROOT,load,sha,dump,read
from audit_results import rows,near
from collections import Counter
import math
ART=ROOT/"artifacts"
s=load(ART/"summary.json")
out={}
records={}
for name,m in s["models"].items():
    metrics=m["test"]
    assert sha(ROOT/m["predictions"])==metrics["predictions_sha256"]
    raw=rows(ROOT/m["predictions"])
    records[name]=raw
    chars=sum(len(r["prediction"]) for r in raw)
    n=len(raw)
    assert n==metrics["sentences"] and chars==metrics["hyp_chars"]
    lengths=[min(map(len,r["refs"]),key=lambda L:(abs(L-len(r["prediction"])),L)) for r in raw]
    ref=sum(lengths)
    assert ref==metrics["effective_ref_chars"]
    bp=math.exp(min(0.,1-ref/chars))
    precisions=[h/g for h,g in zip(metrics["counts"],metrics["totals"])]
    geometric=100*math.prod(precisions)**.25
    near(bp,metrics["brevity_penalty"])
    near(geometric*bp,metrics["bleu"])
    out[name]=dict(mean_chars=chars/n,chars=chars,reference_chars=ref,bp=bp,geometric_mean_pct=geometric,
        bleu=metrics["bleu"],sentences=n,source_unknown=sum(bool(r["source_unk"]) for r in raw))
f,a=out["完整"],out["去位置编码"]
# Symmetric product decomposition of p1*b1-p2*b2, avoiding arbitrary order of substitution.
bp_part=(f["bp"]-a["bp"])*(f["geometric_mean_pct"]+a["geometric_mean_pct"])/2
overlap_part=(f["geometric_mean_pct"]-a["geometric_mean_pct"])*(f["bp"]+a["bp"])/2
near(bp_part+overlap_part,s["delta_bleu"])
pairs=list(zip(records["完整"],records["去位置编码"]))
assert all(l["key"]==r["key"] and l["refs"]==r["refs"] for l,r in pairs)
same=sum(l["prediction"]==r["prediction"] for l,r in pairs)
word_counts=Counter(word for x in read("train") for word in x["key"].split())
bag=Counter(tuple(sorted(r["key"].split())) for r,_ in pairs)
comparison=dict(models=out,identical_translations=same,different_translations=len(pairs)-same,
                equal_bag_distinct_order_in_test=sum(c>1 for c in bag.values()),
                char_difference_per_sentence=f["mean_chars"]-a["mean_chars"],
                length_factor_points_symmetric=bp_part,overlap_factor_points_symmetric=overlap_part,
                definition="BLEU = G * BP. Difference = mean(G) * delta(BP) + mean(BP) * delta(G). Descriptive, no causal attribution.",
                train_token_count_furniture=word_counts["furniture"])
print(comparison)
dump(ART/"score_factors.json",comparison)
