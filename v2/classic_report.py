"""Generate the compact architecture appendix and its supporting numerical audit."""
from corpus import ROOT,sha,load,dump
C=ROOT/"artifacts"/"classics"
PART=ROOT/"classics"
ORDER=["Transformer","GRU","CNN"]

def appendix_b():
    s=load(C/"summary.json")
    plan=load(C/"sampling_plan.json")
    boot=load(C/"paired_bootstrap.json")
    assert plan["script"]==sha(ROOT/"paired_check.py") and plan["created_utc"]<s["locked_utc"]
    assert plan["seed"]==boot["seed"] and plan["draws"]==boot["draws"]
    assert plan["comparisons"]==list(boot["differences"]) and plan["groups"]==boot["groups"]
    assert s["lock_sha256"]==sha(PART/"locked.json") and s["main_lock_sha256"]==sha(ROOT/"locked.json")
    m=s["models"]
    table=["| 模型 | 参数量 | 最佳轮 | 开发 BLEU | 测试 BLEU | 纯训练秒数 |",
           "|---|---:|---:|---:|---:|---:|"]
    for n in ORDER:
        model=m[n]
        folder=model["path"]
        assert model["test_bleu"]==load(ROOT/folder/"test_metrics.json")["bleu"]
        assert model["parameters"]==load(ROOT/folder/"config.json")["parameters"]
        assert model["train_seconds"]==load(ROOT/folder/"timing.json")["train_seconds"]
        cell={"Transformer":"完整 Transformer","GRU":"带注意力的 GRU（RNN）","CNN":"门控卷积（CNN）"}[n]
        table.append(f"| [{cell}]({folder}/dev_history.json) | {model['parameters']:,} | {model['best_epoch']} | {model['dev_bleu']:.2f} | [{model['test_bleu']:.2f}]({folder}/test_metrics.json) | {model['train_seconds']:.2f} |")
    rank=sorted(ORDER,key=lambda k:-m[k]["test_bleu"])
    lead=m[rank[0]]["test_bleu"]-m[rank[1]]["test_bleu"]
    diffs=boot["differences"]
    a,b=rank[:2]
    pair=a+" - "+b
    if pair in diffs:
        lo,hi=diffs[pair]["p025"],diffs[pair]["p975"]
    else:
        rev=diffs[b+" - "+a]
        lo,hi=-rev["p975"],-rev["p025"]
    qualifier="区间跨过零，换一批句子可能会换名次。" if lo<=0<=hi else "区间没有跨过零，但未计入训练随机性。"
    robustness=""
    study=ROOT/"artifacts/paper_checks/summary.json"
    if study.exists():
        rep=load(study)
        assert rep["dev_only"] and rep["records"]+len(rep["unverified"])==33 and rep["epochs"]==18
        g=rep["best"]["GRU"]["scores"]
        c=rep["best"]["CNN"]["scores"]
        assert any(x>y for x,y in zip(g,c)) and any(x<y for x,y in zip(g,c))
        robustness=" 三个种子的[前 18 轮开发集复核](paper_checks/results.md)中，两种架构都曾领先。"
    weightrows=[]
    for name in ("GRU","CNN"):
        t=m[name]
        w=t["weights"]
        weightrows.append(f"| [{name}]({w['path']}) | {w['bytes']:,} | {t['best_lr']:.8f} | {t['test_seconds']:.2f} | §{w['sha256']}§ |")
    return f"""
## 附录 B　和经典 RNN、CNN 的对照

**{rank[0]} 与 {rank[1]} 只差 {lead:.2f} 分。** 三种模型用同一批英文、同一词表和同一字符级 BLEU。每组实际训练 30 轮，共 6,000 步。用时只算训练，不含开发集评测。

{chr(10).join(table)}

[三条开发曲线](artifacts/classics/dev_curves.png) · [测试分数图](artifacts/classics/test_bleu.png) · [同一组九句译文](artifacts/classics/examples.md) · [原始精度数据表](artifacts/classics/architecture_comparison.csv)

[原论文](https://arxiv.org/abs/1706.03762)第 8 页表 2 将 GNMT + RL、ConvS2S 和 Transformer 放在一起比较。这里只借用架构比较思路，比较小型英中短句模型，不复现 WMT 成绩。架构、参数量和随机初始化都可能影响结果，不能把分差归因于某一个组件。

- **GRU** 逐词读入英文，双向编码和单向解码各两层，隐藏状态 256 维。每个中文字生成前，解码器用当前状态给源词分配权重。910B3 的融合算子不接受本实验的 FP32 权重，因此直接实现标准 GRU 门控，并核对输出和梯度。
- **CNN** 每端四层宽度为 3 的一维卷积。编码器看左右邻词，解码器只看当前位置和左侧两项。各层用门控和残差，解码器逐层关注英文。相较于 ConvS2S，这里用固定正弦位置、层归一化和简化输出层。两种模型的交叉注意力都用 §softmax(QKᵀ / 16 + mask) V§。

**选模和测试。** 新模型种子都为 42，原 Transformer 保留 2026。两个新模型每轮的样本顺序相同。三者沿用同一优化器、预热、束宽与评分规则。新模型按开发集最高分[共同锁定](classics/locked.json)，之后才在子目录放入同一测试文件，各推理一次。原 Transformer 直接引用主实验结果。

从已保存的 {boot['groups']:,} 组译文中配对重抽样 {boot['draws']:,} 次。{a} 减 {b} 的 BLEU 分差为 {lead:+.2f}，95% 百分位区间为 [{lo:+.2f}, {hi:+.2f}]。{qualifier}{robustness} [抽样方案](artifacts/classics/sampling_plan.json) · [全部差值](artifacts/classics/paired_bootstrap.json)

| 最佳权重 | 字节数 | 当轮末学习率 | 测试推理秒数 | 本地与远端共同 SHA-256 |
|---|---:|---:|---:|---|
{chr(10).join(weightrows)}

[训练前登记](classics_plan.md) · [GRU 日志](classics/runs/GRU/train.log) · [CNN 日志](classics/runs/CNN/train.log) · [测试日志](classics/checks/test.log) · [逐文件核验](artifacts/classics/transfer.json) · [两种计分实现](artifacts/classics/bleu_check.json) · [命令](README.md)
""".replace("§",chr(96))
