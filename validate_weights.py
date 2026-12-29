"""Read-only local checks of real PyTorch checkpoints. No model calls, optimizer or input sentences."""
import argparse,os,importlib.util
from zipfile import ZipFile
from pathlib import Path
import torch
from corpus import ROOT, DATA, sha, load, dump
from network import Translator

def validate(name,extra):
    folder=(ROOT/"appendix" if extra else ROOT)/"runs"/name
    tf=load(ROOT/"artifacts"/("appendix_transfer.json" if extra else "transfer.json"))
    config=load(folder/"config.json")
    timing=load(folder/"timing.json")
    path=folder/"best.pt"
    stamp=tf["files"]["runs/"+name+"/best.pt"]
    size=path.stat().st_size
    digest=sha(path)
    assert digest==timing["checkpoint_sha256"]==stamp["remote_sha256"]==stamp["local_sha256"]
    assert size==stamp["bytes"]==timing["bytes"]
    with ZipFile(path) as archive:
        assert archive.testzip() is None
    ck=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
    assert ck["config"]==config and ck["epoch"]==timing["best_epoch"]
    assert ck["step"]==timing["best_step"] and ck["lr"]==timing["best_lr"]
    assert ck["dev_bleu"]==timing["best_dev_bleu"]
    assert ck["vocab_sha256"]==sha(folder/"vocab.json")==sha(DATA/"vocab.json")
    tensors=ck["state_dict"]
    assert all(p.dtype==torch.float32 and bool(torch.isfinite(p).all()) for p in tensors.values())
    count=sum(p.numel() for p in tensors.values())
    assert count==config["parameters"]
    # Check names and tensor shapes without allocating a second set of weights or running a forward pass.
    architecture=Translator
    if extra:
        source=folder/"source"/"network.py"
        assert sha(source)==load(ROOT/"appendix/plan.json")["scripts_and_inputs"]["network.py"]
        previous=os.environ.get("NMT_APPENDIX")
        try:
            os.environ["NMT_APPENDIX"]=name
            spec=importlib.util.spec_from_file_location("nmt_dev_only",source)
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            assert module.HEADS==config["heads"] and module.VARIANT==name
            architecture=module.Translator
        finally:
            if previous is None:os.environ.pop("NMT_APPENDIX",None)
            else:os.environ["NMT_APPENDIX"]=previous
    with torch.device("meta"):
        arch=architecture(config["source_vocab"],config["target_vocab"],config["positions"])
    arch.load_state_dict(tensors,strict=True,assign=True)
    assert sum(p.numel() for p in arch.parameters())==count
    if not extra:
        assert digest==load(ROOT/"locked.json")["models"][name]["best_sha256"]
    result=dict(path=path.relative_to(ROOT).as_posix(),bytes=size,sha256=digest,remote_match=True,crc_ok=True,
                finite_fp32=True,tensors=len(tensors),parameters=count,epoch=ck["epoch"],dev_bleu=ck["dev_bleu"],
                strict_load=True,scope="dev_only" if extra else "main",vocab_sha256=ck["vocab_sha256"],inference_calls=0)
    print(name,result)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--appendix",action="store_true")
    option=parser.parse_args()
    torch.set_num_threads(1)
    profiles={name:validate(name,False) for name in ("完整","去位置编码")}
    if option.appendix:
        for name in load(ROOT/"appendix"/"plan.json")["names"]:profiles[name]=validate(name,True)
    outfile=ROOT/"artifacts"/"weight_checks.json"
    if outfile.exists() and not option.appendix:
        saved=load(outfile)["models"]
        assert all(saved[k]["sha256"]==v["sha256"] and saved[k]["parameters"]==v["parameters"] for k,v in profiles.items())
        print("Verified against existing weight checks without modifying the evidence.")
    else:
        dump(outfile,dict(local_torch=str(torch.__version__),models=profiles))
