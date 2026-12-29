"""Summarize the full, registered paired dev-only study. No partial material or test results."""
from corpus import ROOT,load,sha,dump
from pathlib import Path
import csv
from study_tables import SETS,get_study,display
D=ROOT/"artifacts/paper_checks"
P=ROOT/"paper_checks"

def table(header,rows):
    def row(cells):return "| "+" | ".join(map(str,cells))+" |"
    return "\n".join([row(header),row(["---"]+["---:"]*(len(header)-1)),*[row(v) for v in rows]])
def label(k):
    return {"完整":"完整 Transformer","查询键减半":"查询和键宽度减半","前馈减半":"前馈层宽度减半",
            "关闭随机失活":"关闭 dropout","关闭标签平滑":"关闭标签平滑","可学习位置":"位置改为可学习",
            "等宽单头":"四头改成单头","不缩放点积":"取消点积缩放","去位置编码":"去掉位置编码"}.get(k,k)
def fixed(x):
    return f"{x:.2f}"
def delta(x):
    return f"{x:+.2f}".replace("-","−")
def heatmap(stats):
    import numpy as np
    from figures import plt,save,NAVY,BLUE,DARK,GREY
    from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
    names=[k for k in stats["models"] if k!="完整"]
    values=np.array([stats["best"][k]["paired"]+[stats["best"][k]["mean_delta"]] for k in names],dtype=float)
    colors=LinearSegmentedColormap.from_list("delta",["#AC3336","#F8FAFD","#175595"])
    # Numeric labels retain full scale. Saturate beyond two BLEU to keep small variations legible.
    fig,ax=plt.subplots(figsize=(11.5,7.6))
    fig.subplots_adjust(left=.27,right=.965,bottom=.104,top=.772)
    fig.text(.05,.912,"换一个随机种子，分差方向还一样吗？",size=22,weight="bold",color=NAVY)
    fig.text(.052,.85,"每格是相对同种子完整 Transformer 的开发集 BLEU 分差，比较前 18 轮最高分。",size=13.6,color=GREY)
    ax.imshow(values,aspect="auto",cmap=colors,vmin=-2,vmax=2,interpolation="nearest")
    ax.set_xticks(range(4),[f"种子 {s}" for s in stats["seeds"]]+["平均分差"],color=NAVY,weight="bold",size=13.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)),[label(k) for k in names],color=DARK,size=13.5)
    ax.set_xticks(np.arange(0.5,4,1),minor=True)
    ax.set_yticks(np.arange(0.5,len(names),1),minor=True)
    ax.grid(which="minor",color="white",lw=2.5)
    ax.axhline(len(names)-2.5,color="white",lw=6)
    ax.axvline(2.5,color="white",lw=6)
    ax.tick_params(axis="both",which="both",length=0,pad=10)
    for i,row in enumerate(values):
        for j,value in enumerate(row):
            ax.text(j,i,delta(value),ha="center",va="center",size=14.2,weight="bold" if j==3 else "normal",
                    color="white" if value<=-1.35 or value>=1.34 else DARK)
    ax.spines[:].set_visible(False)
    fig.text(.05,.039,"蓝色为正，红色为负。绝对差达到 2 分时颜色最深。最后两行是整套架构比较。",size=12,color=GREY)
    save(fig,"paper_checks/paired_dev")
def write():
    plan=load(P/"plan.json")
    stats,cells=get_study()
    paper=load(D/"paper_map.json")
    assert stats["largest_bleu_error"]<1e-8
    assert all(not (P/f).exists() for f in ("data/test.jsonl","locked.json","checks/test_done.json"))
    assert all(sha(ROOT/r["path"]/"dev_history.json")==r["history_sha256"] for r in cells.values())
    seeds=stats["seeds"]
    variants=stats["models"]
    cols=[str(s) for s in seeds]
    scores=stats["best"]
    last=stats["last"]
    bykey=lambda s,k:cells[str(s)+"/"+k]
    with (D/"aligned_scores.csv").open("w",encoding="utf-8-sig",newline="") as out:
        rows=csv.writer(out)
        rows.writerow(["设置","种子","参数量","最佳轮","前18轮最高开发BLEU","对应完整模型","相差","第18轮开发BLEU","同轮相差","前18轮训练秒数","记录来源","曲线路径","该窗口权重路径","该窗口权重SHA256"])
        for k in stats["planned_settings"]:
            for i,s in enumerate(seeds):
                item=bykey(s,k)
                w=item.get("weights",{})
                if k in ("等宽单头","可学习位置","不缩放点积") and s==2026:
                    weight=ROOT/item["path"]/"best.pt"
                    w=dict(path=weight.relative_to(ROOT).as_posix(),sha256=sha(weight))
                rows.writerow([k,s,item["parameters"],item["best_epoch"],item["best_dev"],scores["完整"]["scores"][i],
                    item["best_dev"]-scores["完整"]["scores"][i],item["epoch18"],item["epoch18"]-last["完整"]["scores"][i],item["train_seconds"],
                    "新训练" if "weights" in item else "已有曲线",item["path"]+"/dev_history.json",
                    w.get("path","仅取曲线"),w.get("sha256","")])
    # Both selection rules are reported for every seed. A paired gap is always
    # relative to the full model with the same seed and the same rule.
    primary=table(["设置","对应",*["种子 "+v for v in cols],"均值 ± 标准差","平均分差"],[
        [label(k),ref,*[f"{bykey(s,k)['best_dev']:.2f}（{bykey(s,k)['best_epoch']}）" for s in seeds],
         display(scores[k]),delta(scores[k]["mean_delta"]) if k!="完整" else "—"] for k,_,ref,_ in SETS])
    endpoint=table(["设置",*["种子 "+v for v in cols],"均值 ± 标准差","平均分差"],[
        [label(k),*map(fixed,last[k]["scores"]),display(last[k]),delta(last[k]["mean_delta"]) if k!="完整" else "—"] for k in variants])
    def with_gap(r):
        return [*map(delta,r["paired"]),delta(r["mean_delta"])+" ± "+fixed(r["sd_delta"])]
    paired=table(["设置","2026","42","7","分差均值 ± 标准差","高于基准次数"],[
        [label(k),*with_gap(scores[k]),f"{scores[k]['positive']} / 3"] for k in variants[1:]])
    paired_last=table(["设置","2026","42","7","分差均值 ± 标准差"],[
        [label(k),*with_gap(last[k])] for k in variants[1:]])
    details=table(["改了什么","原论文位置","本实验具体做法","参数量"],[
          [label(k),f"第 {r['page']} 页，{r['location']}",plan["changes"][k]["description"],f"{plan['changes'][k]['parameters']:,}"] for k,r in paper["comparisons"].items()])
    heatmap(stats)
    learn=scores["可学习位置"]
    scale=scores["不缩放点积"]
    heads=scores["等宽单头"]
    diff=[g-c for g,c in zip(scores["GRU"]["scores"],scores["CNN"]["scores"])]
    assert scale["negative"]==heads["negative"]==scores["去位置编码"]["negative"]==3
    assert min(diff)<0<max(diff)
    assert min(scale["paired"])<=max(scale["paired"])<0
    assert all(scores[k]["mean_delta"]>scale["mean_delta"] for k in variants if k!="不缩放点积")
    ref=paper["url"]
    body=f"""# 换个随机种子，结论会变吗？

**11 种设置 × 3 个种子，共 33 条开发集曲线。** 每次比较同一批 {plan['dev_groups']:,} 句英文。每轮 200 步，前 18 轮共 3,600 步。同一种子下，各模型的分桶和批次顺序完全一致。

- **取消点积缩放影响最大。** 三次分别少了 {'、'.join(f'{-v:.2f}' for v in scale['paired'])} 分，平均少 {-scale['mean_delta']:.2f} 分。
- **去掉位置编码，三次都降分。** 三次分别少了 {'、'.join(f'{-v:.2f}' for v in scores['去位置编码']['paired'])} 分。按各自最高分比较，平均少 {-scores['去位置编码']['mean_delta']:.2f} 分。都取第 18 轮，平均少 {-last['去位置编码']['mean_delta']:.2f} 分。
- **四头合成一头，三次都降分。** 总宽度不变时平均少 {-heads['mean_delta']:.2f} 分。位置编码改为可学习后，三次分差为 {'、'.join(map(delta,learn['paired']))}，平均为 {delta(learn['mean_delta'])}。
- **循环和卷积模型的排序会变。** GRU 减 CNN 的分差依次为 {'、'.join(map(delta,diff))}。两者比较的是整套架构。

本次只做开发集探索。没有重新挑选主实验权重，也没有再次运行测试。三个种子用于观察波动，不作总体显著性判断。

![每个种子相对同种子完整模型的开发集分差](../artifacts/paper_checks/paired_dev.png)

## 1. 前 18 轮的最高分

各格显示字符级 BLEU，括号内是达到最高分的轮次。按未舍入分数选取，同分取最早轮。均值后的数字是三个种子的样本标准差，分数越高越好。

{primary}

### 同种子下的分差

用该设置的最高分减去同一种子完整 Transformer 的最高分。正值表示提高，负值表示降低。表内分差和均值都由未舍入数据计算，显示时保留两位小数。

{paired}

## 2. 都取第 18 轮

固定轮次后，各组不能再从 18 个分数中选最高值。这样能检查上面的结论是否依赖选模时点。

{endpoint}

### 同一轮、同一种子的分差

每个数都减去同一种子完整 Transformer 在第 18 轮的得分。

{paired_last}

## 3. 和论文的对应关系

[Vaswani 等，Attention Is All You Need（2017）]({ref}) 第 9 页表 3 用开发集比较单项改动，第 8 页表 2 比较不同架构。本实验沿用这些问题，语料和模型规模按本次英译中短句实验设定。完整模型有 {plan['changes']['完整']['parameters']:,} 个参数。

{details}

查询和键、前馈层缩窄时，参数量和部分初始值也随形状改变。可学习位置从原正弦表开始训练。两个自设对照只借用相关章节的动机。GRU 和 CNN 的简化见[训练前登记](../classics_plan.md)。

## 4. 核验和复用

按[追加计划](plan.md)复用 7 条曲线，另从零训练 26 组。种子 2026 的完整模型和去位置编码、种子 42 的 GRU 和 CNN 来自四次 30 轮训练，只读前 18 轮日志，不把较晚的正式权重当作 18 轮最佳权重。其余三条复用曲线来自种子 2026 的三项独立消融。

新增 26 组均有 18 轮记录、权重、配置、词表、逐句开发预测和训练日志。已逐包核对远端与本地 SHA-256，检查了 {stats['verified_steps']:,} 步训练日志。权重严格加载、FP32 有限性及维度校验均通过。用 SacreBLEU 2.5.1 和独立字符计数对 {stats['verified_dev_rows']:,} 条最佳轮译文复算，最大绝对差为 {stats['largest_bleu_error']:.2g}。

[逐组原始分数与权重路径](../artifacts/paper_checks/aligned_scores.csv) · [逐轮曲线](../artifacts/paper_checks/runs.json) · [统计汇总](../artifacts/paper_checks/summary.json) · [回传核验](../artifacts/paper_checks/attestation.json) · [论文对照索引](../artifacts/paper_checks/paper_map.json) · [复核命令](../README.md) · [主报告](../report.md)
"""
    (P/"results.md").write_text(body,encoding="utf8",newline="\n")
    print("Recorded",len(cells),"development curves")
if __name__=="__main__":write()
