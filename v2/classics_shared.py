"""Reuse the locked, tested batching/optimizer/beam implementation for the two new model families.
This generator never alters the original files. The generated sources are frozen with the new runs.
"""
from corpus import ROOT,load,sha
DEST=ROOT/"classics"
plan=load(DEST/"plan.json")
for f,h in plan["main_training_sources"].items():assert sha(ROOT/f)==h
n=(ROOT/"network.py").read_text(encoding="utf8")
m=(ROOT/"nmt_experiment.py").read_text(encoding="utf8")
def save(f,src):
    target=DEST/f
    assert not (DEST/"runs").exists()
    compile(src,f,"exec")
    target.write_bytes(src.encode())
def change(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
beam='''"""Same beam selection and label smoothing as the main translation run."""
import torch
from torch.nn import functional
from corpus import PAD,BOS,EOS,UNK
MAXIMUM=128

'''+n[n.index("def smooth_loss"):]
beam=beam[:beam.index("    memory, mask = model.encode(source)")]+'    bank,cache=model.start(source,beam)\n'+beam[beam.index("    vocab_size = model.tgt"):]
beam=change(beam,"        logits, cross, updated = model.decode_step(seq[:, -1:].contiguous(), step, projected, mask, cache)","        logits, updated = model.step(seq[:,-1].contiguous(),step,bank,cache)")
beam=beam[:beam.index("        cache = [tuple(z.index_select")]+"        cache=[z.index_select(0,parent) for z in updated]\n"+beam[beam.index("        if (step+1) % 4"):]
beam=change(beam,"    trail = None","    assert not trace")
beam=change(beam,"    att = None if trail is None else trail.view(b, beam, trail.size(1), -1).cpu().numpy()","    att = None")
beam=change(beam," When requested, trace exactly the attention used to emit each token.","")
save("beam.py",beam)
eng=m[:m.index("from network import ")]
eng=eng.replace('"""Run from v2 on an Ascend 910B3. No torch.nn.Transformer, pretrained weights or CPU training."""','"""Train the registered GRU and CNN on the same 910B3 with the original minibatch and decoding protocol."""')
eng+='''from beam import smooth_loss,translate
from scoring import score,rescore
PLAN=load(ROOT/"plan.json")
MODEL_NAMES=tuple(PLAN["models"].keys())
RUNS=ROOT/"runs"
CHECK=ROOT/"checks"
LOCK=ROOT/"locked.json"
HP=PLAN["hyperparameters"]
def sources(name):
    return ("corpus.py","scoring.py","beam.py","engine.py","unit_checks.py",name.lower()+".py","run.sh","plan.json")
def script_hashes(name):
    return {f:sha(ROOT/f) for f in sources(name)}
def arch(name):
    if name=="GRU":
        from gru import Translator
    elif name=="CNN":
        from cnn import Translator
    else:raise ValueError(name)
    return Translator
def setup(name):
'''
eng+=m[m.index("    import torch_npu"):m.index("    # No test paths accessed")]
eng=change(eng,"scripts=script_hashes()","scripts=script_hashes(name),model=name")
eng=change(eng,"def make_model(voc, positions):","def make_model(voc, name):")
eng=change(eng,'net=Translator(len(voc["en"]),len(voc["zh"]),positions)','net=arch(name)(len(voc["en"]),len(voc["zh"]))')
eng=change(eng,'    initial=hashlib.sha256()','    assert params==PLAN["models"][name]["parameters"],params\n    initial=hashlib.sha256()')
eng+='''    assert not (DATA/"test.jsonl").exists()
    for f,h in PLAN["data_sha256"].items():
        if f!="test.jsonl":assert sha(DATA/f)==h,f
'''
eng+=m[m.index("    # No test paths accessed"):m.index("@torch.no_grad()\ndef checks")]
eng=change(eng,'    assert vocab(train)==voc','    assert len(voc["en"])==HP["source_vocab"] and len(voc["zh"])==HP["target_vocab"]')
eng+='''def benchmark(name,env):
    from unit_checks import checks
    CHECK.mkdir(exist_ok=True)
    dump(CHECK/(name+"_bench_env.json"),env)
    data,dev,voc=read_fit()
    net,params,init=make_model(voc,name)
    print("params",params,"device",env["device_name"],flush=True)
    tests=checks(net,name,batch(data,[0,1,2,3])[:2])
    dump(CHECK/(name+"_correctness.json"),tests)
    net.train()
    opt=adam(net)
    samples=[]
    sync()
    order=batch_order(data,1)
    for i,ids in enumerate(order[:8],1):
        t=perf_counter()
        src,tgt,_=batch(data,ids)
        loss,norm=update(net,opt,src,tgt,i)
        sync()
        samples.append(dict(step=i,seconds=perf_counter()-t,batch=len(ids),width=src.size(1),loss=loss.item(),grad_norm=norm.item()))
        print(samples[-1],flush=True)
        assert math.isfinite(loss.item()) and math.isfinite(norm.item())
    met,_,_=evaluate(net,dev[:HP["decode_batch"]],voc,show=True)
    speed=[x["seconds"] for x in samples[2:]]
    info=dict(steps=samples,mean_after_warmup=float(np.mean(speed)),median_after_warmup=float(np.median(speed)),
        p90_after_warmup=float(np.percentile(speed,90)),per_epoch=len(order),parameters=params,initial=init,
        smoke_dev=met,peak_mib=torch.npu.max_memory_allocated()/2**20,end_utc=now(),checks=tests)
    dump(CHECK/(name+"_bench.json"),info)
    print("bench_done",name,{k:v for k,v in info.items() if k!="steps"},flush=True)

'''
eng+=m[m.index("def snapshot"):m.index("def main():")]
eng=change(eng,'    for f in SRC:\n','    for f in sources(config["model"]):\n')
eng=change(eng,"net,params,init=make_model(voc,MODELS[name])","net,params,init=make_model(voc,name)")
eng=eng[:eng.index("    config=dict(**HP,positions=")]+'''    config=dict(**HP,**PLAN["models"][name],model=name,initial_sha256=init,plan_sha256=sha(ROOT/"plan.json"))
    assert init==load(CHECK/(name+"_bench.json"))["initial"]
    assert env["scripts"]==load(CHECK/(name+"_bench_env.json"))["scripts"]
'''+eng[eng.index("    snapshot(folder,env,config)"):]
eng=eng[:eng.index('    if MODELS[name]:')]+eng[eng.index("    best=None"):]
eng+='''def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("operation",choices=["bench","train"])
    ap.add_argument("name",choices=MODEL_NAMES)
    args=ap.parse_args()
    assert not LOCK.exists() and not (DATA/"test.jsonl").exists()
    assert (ROOT/"plan.sha256").read_text(encoding="utf8").split()[0]==sha(ROOT/"plan.json")
    env=setup(args.name)
    if args.operation=="bench":
        benchmark(args.name,env)
    else:
        assert (CHECK/(args.name+"_bench.json")).exists()
        fit(args.name,env)
if __name__=="__main__":main()
'''
save("engine.py",eng)
print("frozen derivatives",sha(DEST/"engine.py"),sha(DEST/"beam.py"))
