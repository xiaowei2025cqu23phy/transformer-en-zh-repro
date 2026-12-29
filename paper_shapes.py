"""CPU-free architecture counts and frozen source checks before the dev-only transfer."""
import importlib,os,sys
from corpus import ROOT,DATA,load,sha
P=ROOT/"paper_checks"

def model(name):
    if str(P) not in sys.path:sys.path.insert(0,str(P))
    import torch
    os.environ["NMT_VARIANT"]=name
    with torch.device("meta"):
        if name in ("GRU","CNN"):
            return importlib.import_module(name.lower()).Translator(4216,2362)
        if "network" in sys.modules:del sys.modules["network"]
        network=importlib.import_module("network")
        assert network.HEADS==(1 if name=="等宽单头" else 4)
        assert network.DK==(32 if name=="查询键减半" else 256//network.HEADS)
        assert network.INNER==(512 if name=="前馈减半" else 1024)
        assert network.DROP==(0. if name=="关闭随机失活" else .1)
        return network.Translator(4216,2362,positions=name!="去位置编码")

def validate():
    for line in (P/"input.sha256").read_text(encoding="utf8").splitlines():
        digest,f=line.split("  ",1)
        assert "test.jsonl" not in f and sha((ROOT if f.startswith("data/") else P)/f)==digest
    for k,spec in load(P/"plan.json")["changes"].items():
        net=model(k)
        params=sum(p.numel() for p in net.parameters())
        assert spec["parameters"]==params,(k,spec["parameters"],params)
        if k not in ("GRU","CNN"):
            layer=net.enc[0].self_attn
            assert layer.query.out_features==layer.key.out_features==(128 if k=="查询键减半" else 256)
            assert layer.value.out_features==256
        print(k,params)
if __name__=="__main__":validate()
