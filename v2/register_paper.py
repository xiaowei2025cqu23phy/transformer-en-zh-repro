"""Register the dev-only matrix in a separate namespace before the new held-out comparison."""
from corpus import ROOT,DATA,load,dump,sha,now
from pathlib import Path
import datetime
PART=ROOT/"paper_checks"
variants={
 "完整":("参照","四个头，每头 64 维。两端各两层，前馈层 1,024 维。",5370368),
 "等宽单头":("表 3(A)","四头改为单头，总维数仍为 256，点积除以 16。",5370368),
 "查询键减半":("表 3(B)","每头查询、键从 64 维降到 32 维。值仍为 64 维，点积除以 √32。",5370368-6*2*128*257),
 "前馈减半":("表 3(C)","各前馈子层的中间宽度从 1,024 降到 512。",5370368-4*512*513),
 "关闭随机失活":("表 3(D)","所有 dropout 概率从 0.1 改为 0。标签平滑仍为 0.1。",5370368),
 "关闭标签平滑":("表 3(D)","标签平滑从 0.1 改为 0。dropout 仍为 0.1。",5370368),
 "可学习位置":("表 3(E)","用原共享正弦表初始化，允许位置参数随梯度更新。",5370368+128*256),
 "不缩放点积":("自设，见 §3.2.1","所有注意力点积均不除以 √64。",5370368),
 "去位置编码":("自设","两端不加位置向量。",5370368),
 "GRU":("表 2 的比较思路","沿用已登记的双向 GRU 编码器及注意力解码器。",5169152),
 "CNN":("表 2 的比较思路","沿用已登记的门控一维卷积及逐层交叉注意力。",5364224)}
seeds=[2026,42,7]
def register():
    assert not (ROOT/"classics/locked.json").exists()
    assert not (PART/"plan.json").exists()
    PART.mkdir(exist_ok=True)
    reuse={
      "2026/完整":"runs/完整","2026/去位置编码":"runs/去位置编码",
      **{"2026/"+k:"appendix/runs/"+k for k in ("等宽单头","可学习位置","不缩放点积")},
      "42/GRU":"classics/runs/GRU","42/CNN":"classics/runs/CNN"}
    queue=["42/完整","2026/查询键减半","2026/前馈减半","2026/关闭随机失活","2026/关闭标签平滑",
           "2026/GRU","2026/CNN","7/完整","7/GRU","7/CNN"]
    queue += [f"{s}/{v}" for v in variants for s in (42,7) if f"{s}/{v}" not in queue and f"{s}/{v}" not in reuse]
    assert len(set(queue))==len(queue)==26 and len(reuse)==7
    assert set(queue)|set(reuse)=={f"{s}/{v}" for s in seeds for v in variants}
    h=load(ROOT/"classics_plan.json")["hyperparameters"].copy()
    h.update(min_epochs=18,max_epochs=18,patience=18)
    del h["seed"]
    a=dict(registered_utc=now(),scope="dev-only, descriptive, fixed grid, no test, no tuning or checkpoint replacement",
           seeds=seeds,changes={k:dict(corresponds=r,description=d,parameters=p) for k,(r,d,p) in variants.items()},
           shared=h,dev_groups=3078,train_pairs=25562,queue=queue,reuse_first_18=reuse,
           statistics="peak dev in epochs 1..18, earliest tie. Also report epoch 18. Means, sample SD, paired differences to same-seed complete Transformer; no significance claim.",
           coverage="No new weights for history-only cells. No changes to official main, appendix or classic scores.",
           inputs={f:sha(DATA/f) for f in ("train.jsonl","val.jsonl","audit.json","vocab.json","tokenizer.json")},
           anchors={f:sha(ROOT/f) for f in ["locked.json","appendix/plan.json","classics_plan.json","network.py","nmt_experiment.py",
                         "appendix/nmt_experiment.py","appendix/network.py","classics/gru.py","classics/cnn.py","classics/beam.py","scoring.py","corpus.py"]})
    dump(PART/"plan.json",a)
    text="""# 开发集复核登记

登记时间 %s（UTC）。计划文件 [plan.json](plan.json) 的 SHA-256 为 §%s§。登记时主实验及原三项开发比较已结束，新架构还未锁定或读取测试集。这是追加探索，不能用来替换主实验分数。

## 先固定比较范围

固定种子 2026、42、7。每个设置仅比较前 18 轮，每轮 200 步，同一批次上限和原始分桶、学习率与束搜索配置。统计开发集最高字符级 BLEU，同分取最早轮，另列固定第 18 轮。用相同种子减去完整 Transformer 的得分，再列三个差值、平均数和样本标准差。三个种子只描述波动，不作总体显著性判断。

复用已有或已排定的七条曲线，包括种子 2026 的两组主模型、三项开发比较，种子 42 的 GRU 和 CNN。对这些曲线只读取前 18 轮日志，不将 30 轮的最终权重当作 18 轮权重。其余 26 组从零训练，独立保存权重。只部署训练集、开发集、词表、分词配置和校验记录，脚本无测试入口。任何开发集结果都不触发新一轮测试。

| 设置 | 对应 | 唯一变化或家族 | 参数 |
|---|---|---|---:|
"""%(a["registered_utc"],sha(PART/"plan.json"))
    text+="".join(f"| {k} | {r} | {d} | {p:,} |\n" for k,(r,d,p) in variants.items())
    text+="\n表号参见 Vaswani 等（2017）[Attention Is All You Need](https://arxiv.org/abs/1706.03762) 第 8–9 页。对应实验思路，数据、模型尺寸和计分口径与原论文不同。GRU、CNN 是整套架构比较，不能解释为单因素消融。\n"
    (PART/"plan.md").write_text(text.replace("§%","%").replace("§"+sha(PART/"plan.json")+"§",chr(96)+sha(PART/"plan.json")+chr(96)),encoding="utf8",newline="\n")
    print(a["registered_utc"],sha(PART/"plan.json"),len(queue))
if __name__=="__main__":register()
