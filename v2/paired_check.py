"""Post-hoc descriptive uncertainty from saved paired strings only. Never rerun a model.

Use one shared vector of test-group indices for every model. A draw retains all references of
the English group. Recompute corpus-level clipped counts, not mean sentence BLEU. The intervals
describe variation in sentence sampling only, conditional on the frozen checkpoints.
"""
from pathlib import Path
import numpy as np
import json
from corpus import ROOT,load,dump,sha
from audit_results import independent_bleu,rows
ART=ROOT/"artifacts"/"classics"
SEED=4207
DRAWS=2000
GROUP=40

def vector(row):
    j=independent_bleu([row])
    return [*j["counts"],*j["totals"],j["hyp_chars"],j["effective_ref_chars"]]

def evaluate(x):
    hits,total,h,r=x[...,:4],x[...,4:8],x[...,8],x[...,9]
    assert np.all(hits>0) and np.all(total>0) and np.all(h>0)
    return 100*np.exp(np.minimum(0.,1-r/h)+np.log(hits/total).mean(axis=-1))

def compare(check=False):
    source=load(ART/"summary.json")
    names=["Transformer","GRU","CNN"]
    data=[]
    keys=[]
    files={}
    for name in names:
        folder=ROOT/source["models"][name]["path"]
        path=folder/"test_predictions.jsonl"
        r=rows(path)
        files[name]=sha(path)
        assert files[name]==load(folder/"test_metrics.json")["predictions_sha256"]
        k=[(j["id"],j["key"],j["refs"]) for j in r]
        if keys:assert keys==k
        else:keys=k
        data.append(np.array([vector(j) for j in r],dtype=np.int32))
    values=np.stack(data,axis=1)
    n=len(keys)
    assert n==3010
    raw=evaluate(values.sum(axis=0))
    assert all(abs(v-source["models"][k]["test_bleu"])<1e-9 for k,v in zip(names,raw))
    rng=np.random.Generator(np.random.PCG64(SEED))
    groups=[]
    for _ in range(DRAWS//GROUP):
        subset=rng.integers(n,size=(GROUP,n),dtype=np.int32)
        groups.append(evaluate(values[subset].sum(axis=1)))
    scores=np.concatenate(groups,axis=0)
    assert scores.shape==(DRAWS,len(names))
    intervals={}
    for i,j in [(1,0),(2,0),(1,2)]:
        diff=scores[:,i]-scores[:,j]
        bounds=np.quantile(diff,[.025,.975],method="linear").tolist()
        intervals[names[i]+" - "+names[j]]=dict(delta=float(raw[i]-raw[j]),p025=bounds[0],p975=bounds[1],includes_zero=bounds[0]<=0<=bounds[1])
    out=dict(method="paired percentile bootstrap; identical English group draws with replacement, all references. No retraining or decoding.",
             draws=DRAWS,seed=SEED,rng="PCG64",groups=n,quantiles=[.025,.975],predictions_sha256=files,differences=intervals)
    if check:
        existing=load(ART/"paired_bootstrap.json")
        assert all(out[k]==existing[k] for k in out if k!="differences")
        for k,v in intervals.items():
            assert all(abs(existing["differences"][k][m]-w)<1e-9 for m,w in v.items())
    else:dump(ART/"paired_bootstrap.json",out)
    print(intervals)
if __name__=="__main__":
    import sys
    compare("--check" in sys.argv)
