"""Use either locked RNN/CNN checkpoint. Never rerun inference on development or test input."""
from __future__ import annotations
import argparse,json,sys,importlib
from corpus import ROOT,key,load,sha,encode,UNK
P=ROOT/"classics"

def get_row(folder,word_key,lock):
    for phase in ("test","dev"):
        path=folder/(phase+"_predictions.jsonl")
        if phase=="test":
            score=load(folder/"test_metrics.json")
            assert score["lock_sha256"]==sha(P/"locked.json")
            assert score["checkpoint_sha256"]==lock["best_sha256"]
            assert score["predictions_sha256"]==sha(path)
        else:
            assert lock["files"][path.name]==sha(path)
        count=0
        found=None
        with path.open(encoding="utf8") as stream:
            for line in stream:
                row=json.loads(line)
                if row["key"]==word_key:
                    assert found is None
                    found=row
                count+=1
        assert count==load(folder/(phase+"_metrics.json"))["sentences"]
        if found is not None:return phase,found
    return None,None

def main():
    ap=argparse.ArgumentParser(description="用已锁定的 GRU 或 CNN 翻译一条新英文。遇到开发、测试集原句时只读回原有预测。")
    ap.add_argument("english")
    ap.add_argument("--model",choices=["GRU","CNN","both"],default="both")
    ap.add_argument("--lookup",action="store_true")
    opt=ap.parse_args()
    phrase=opt.english.strip()
    word_key=key(phrase)
    if not word_key or len(phrase.splitlines())!=1:ap.error("请输入一条英文短句。")
    lock=load(P/"locked.json")
    assert sha(ROOT/"locked.json")==lock["main_lock_sha256"]
    models=["GRU","CNN"] if opt.model=="both" else [opt.model]
    saved={}
    for name in models:
        part=P/"runs"/name
        saved[name]=get_row(part,word_key,lock["models"][name])
    phase,row=saved[models[0]]
    assert all(p==phase for p,_ in saved.values())
    if row is not None:
        print(("测试集" if phase=="test" else "开发集")+f"第 {row['id']} 句，读取保存的译文")
        print("英文　"+row["en"])
        for name in models:print(name+"　"+saved[name][1]["prediction"])
        print("参考　"+" / ".join(row["refs"]))
        return
    if opt.lookup:
        print("开发集和测试集中没有这句话。")
        return
    if len(word_key.split())>126:ap.error("请换一句不超过 126 个分词项的英文。")
    assert sha(P/"corpus.py")==sha(ROOT/"corpus.py")
    for name in models:
        assert all(sha(P/f)==h for f,h in lock["models"][name]["scripts"].items())
    try:
        import torch,torch_npu
    except ImportError:
        ap.error("新句推理需要已配置的远端 Ascend 910B3。本地可以加 --lookup 读取已有译文。")
    sys.path.insert(0,str(P))
    from beam import translate
    torch.set_num_threads(2)
    torch.npu.set_device("npu:0")
    assert "910B3" in torch.npu.get_device_name(0)
    torch.npu.matmul.allow_hf32=False
    torch.npu.conv.allow_hf32=False
    torch.set_default_dtype(torch.float32)
    print("单句推理",torch.npu.get_device_name(0))
    print("英文　"+phrase)
    for name in models:
        winner=lock["models"][name]
        part=P/"runs"/name
        for file in ("best.pt","config.json","vocab.json","tokenizer.json"):
            assert sha(part/file)==winner["files"][file]
        config=load(part/"config.json")
        voc=load(part/"vocab.json")
        ck=torch.load(part/"best.pt",map_location="cpu",weights_only=True)
        assert ck["epoch"]==winner["epoch"] and ck["config"]==config
        assert ck["vocab_sha256"]==sha(part/"vocab.json")
        net=importlib.import_module(name.lower()).Translator(len(voc["en"]),len(voc["zh"]))
        net.load_state_dict(ck["state_dict"],strict=True)
        net.to("npu:0").eval()
        ids=encode(word_key.split(),{t:i for i,t in enumerate(voc["en"])})
        src=torch.tensor([ids],dtype=torch.long,device="npu:0")
        result,ended,_=translate(net,src,beam=config["beam"],alpha=config["length_penalty"],max_len=config["max_output"])[0]
        print(name+f"　第 {winner['epoch']} 轮　"+"".join(voc["zh"][i] for i in result))
        if UNK in ids:print(f"{ids.count(UNK)} 个输入项不在词表中。")
        if not ended:print("已达到生成长度上限。")
        del ck,net
if __name__=="__main__":main()
