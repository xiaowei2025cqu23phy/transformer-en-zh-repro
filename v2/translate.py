"""Review a stored dev/test sentence, or translate one new English sentence on the 910B3.

The review path uses only the Python standard library and the hash-checked predictions.
The live path never writes to the training or evaluation directories.
"""
from corpus import ROOT,sha,key,load,encode,UNK
import argparse,sys,json

def main():
    parser=argparse.ArgumentParser(description="查一条已保存的译文，或在远端用锁定的权重翻译一句新英文。")
    parser.add_argument("english")
    parser.add_argument("--model",choices=["完整","去掉位置编码","去位置编码"],default="完整")
    parser.add_argument("--lookup",action="store_true",help="只查已保存的预测，不加载模型")
    opt=parser.parse_args()
    text=opt.english.strip()
    k=key(text)
    if not k or len(text.splitlines())!=1:parser.error("请给出一行英文。")
    name="完整" if opt.model=="完整" else "去位置编码"
    label="完整模型" if opt.model=="完整" else "去掉位置编码"
    folder=ROOT/"runs"/name
    locked=load(ROOT/"locked.json")
    win=locked["models"][name]
    for phase,desc in [("test","测试集"),("dev","开发集")]:
        path=folder/(phase+"_predictions.jsonl")
        if phase=="test":
            met=load(folder/"test_metrics.json")
            assert met["lock_sha256"]==sha(ROOT/"locked.json")
            assert met["predictions_sha256"]==sha(path)
        else:
            manifest=ROOT/"checks"/"remote.sha256"
            if not manifest.is_file():manifest=ROOT/"remote.sha256"
            digests={r.split("  ",1)[1]:r.split("  ",1)[0] for r in manifest.read_text(encoding="utf8").splitlines()}
            assert digests[path.relative_to(ROOT).as_posix()]==sha(path)
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                row=json.loads(line)
                if row["key"]==k:
                    print(f"{desc}第 {row['id']} 句，读取保存的预测")
                    print("英文　"+row["en"])
                    print(label+"　"+row["prediction"])
                    print("参考　"+" / ".join(row["refs"]))
                    return
    if opt.lookup:
        print("这句话没有收录在开发集或测试集的已保存预测中。")
        return
    if len(k.split())>126:
        parser.error("超出模型的输入长度。请换一句短英文。")
    for f,h in locked["scripts"].items():assert sha(ROOT/f)==h
    model_path=folder/"best.pt"
    assert sha(model_path)==win["best_sha256"]
    assert sha(folder/"vocab.json")==win["vocab_sha256"] and sha(folder/"config.json")==win["config_sha256"]
    import torch
    try:
        import torch_npu
    except ImportError:
        parser.error("新句推理需要在已配置的远端 Ascend 910B3 上运行。本地可加 --lookup 查现成译文。")
    from network import Translator,translate
    torch.set_num_threads(2)
    torch.npu.set_device("npu:0")
    assert "910B3" in torch.npu.get_device_name(0)
    torch.npu.matmul.allow_hf32=False
    torch.npu.conv.allow_hf32=False
    torch.set_default_dtype(torch.float32)
    vocab=load(folder/"vocab.json")
    cfg=load(folder/"config.json")
    ck=torch.load(model_path,map_location="cpu",weights_only=True)
    assert ck["epoch"]==win["epoch"] and ck["config"]==cfg
    model=Translator(len(vocab["en"]),len(vocab["zh"]),cfg["positions"])
    model.load_state_dict(ck["state_dict"],strict=True)
    model.to("npu:0").eval()
    ids=encode(k.split(),{s:i for i,s in enumerate(vocab["en"])})
    src=torch.tensor([ids],dtype=torch.long,device="npu:0")
    tokens,ended,_=translate(model,src,beam=cfg["beam"],alpha=cfg["length_penalty"],max_len=cfg["max_output"])[0]
    print(f"单句推理，{torch.npu.get_device_name(0)}，第 {win['epoch']} 轮权重")
    print("英文　"+text)
    print(label+"　"+"".join(vocab["zh"][i] for i in tokens))
    if UNK in ids:print(f"有 {ids.count(UNK)} 个输入项不在词表中。")
    if not ended:print("译文达到生成上限。")
if __name__=="__main__":main()
