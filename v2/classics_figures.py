"""Write the three model curves and the zero-based, like-for-like test comparison."""
from figures import ROOT,ART,load,plt,save,BLUE,RED,NAVY,GREY,DARK,LINE,ticker
from corpus import sha,dump
from pathlib import Path
import csv
ARTC=ART/"classics"
C=load(ARTC/"summary.json")
M=C["models"]
order=["GRU","CNN","Transformer"]
colors={"GRU":"#006E71","CNN":"#B4571F","Transformer":"#235BA3"}
names={"GRU":"GRU（循环）","CNN":"CNN（卷积）","Transformer":"Transformer"}
assert C["lock_sha256"]==sha(ROOT/"classics/locked.json")

def frame(title,subtitle):
    fig,ax=plt.subplots(figsize=(11.2,5.7))
    fig.subplots_adjust(left=.082,right=.97,top=.77,bottom=.165)
    fig.text(.071,.89,title,fontsize=21,weight="bold",color=NAVY)
    fig.text(.072,.819,subtitle,fontsize=12.4,color=GREY)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.grid(axis="y",color=LINE,lw=1)
    ax.tick_params(axis="both",length=0,pad=8)
    ax.set_axisbelow(True)
    return fig,ax

def curves():
    fig,ax=frame("每轮训练后，翻译同一组英文","开发集字符级 BLEU　·　圆点标出各自最高分")
    for name,ls in zip(order,["-",(0,(5,2)),(0,(1.5,1.2))]):
        m=M[name]
        h=load(ROOT/m["path"]/"dev_history.json")
        assert len(h)==30 and max(h,key=lambda x:x["dev_bleu"])["epoch"]==m["best_epoch"]
        ax.plot([r["epoch"] for r in h],[r["dev_bleu"] for r in h],ls=ls,lw=2.5,color=colors[name],
                label=f"{name}    {m['dev_bleu']:.2f}")
        ax.scatter(m["best_epoch"],m["dev_bleu"],s=90,ec="white",lw=1.5,color=colors[name],zorder=5)
    ax.set_yticks(range(0,46,10))
    ax.set_ylim(0,44)
    ax.set_xlim(.5,30.5)
    ax.set_xticks([1,5,10,15,20,25,30])
    ax.set_xlabel("训练轮次",labelpad=8,color=GREY)
    ax.legend(frameon=False,loc="lower right",fontsize=12.5,ncol=1,labelspacing=.7)
    save(fig,"classics/dev_curves")

def scores():
    fig,ax=frame("三种模型翻译同一批英文",f"测试集字符级 BLEU　·　{C['splits']['test']['groups']:,} 句　·　括号内为参数量")
    for i,k in enumerate(order):
        y=M[k]["test_bleu"]
        assert y==load(ROOT/M[k]["path"]/"test_metrics.json")["bleu"]
        ax.bar(i,y,width=.51,color=colors[k])
        ax.text(i,y+1.25,f"{y:.2f}",size=20,ha="center",va="bottom",color=NAVY,weight="bold")
    ax.set_xticks(list(range(3)),[f"{names[k]}\n（{M[k]['parameters']/10000:.1f} 万）" for k in order],color=DARK)
    ax.set_xlim(-.6,2.6)
    ax.set_ylim(0,50)
    ax.set_yticks(range(0,51,10))
    save(fig,"classics/test_bleu")

def raw_table():
    with (ARTC/"architecture_comparison.csv").open("w",encoding="utf-8-sig",newline="") as dest:
        writer=csv.writer(dest)
        writer.writerow(["模型","种子","参数量","总轮数","最佳轮","最佳步","最佳轮末学习率","开发集BLEU","测试集BLEU",
                         "纯训练秒数","开发集累计秒数","测试推理秒数","权重路径","权重字节数","权重SHA256","测试输出路径"])
        for name in order:
            m=M[name]
            model=ROOT/m["path"]
            timing=load(model/"timing.json")
            assert timing["checkpoint_sha256"]==sha(model/"best.pt")
            writer.writerow([name,m["seed"],m["parameters"],m["epochs"],m["best_epoch"],m["best_step"],m["best_lr"],
                             m["dev_bleu"],m["test_bleu"],m["train_seconds"],m["dev_seconds"],m["test_seconds"],
                             m["path"]+"/best.pt",timing["bytes"],timing["checkpoint_sha256"],m["path"]+"/test_predictions.jsonl"])
def examples():
    def safe(txt):return str(txt).replace("|","&#124;").replace("\n"," ")
    lines=["# 同一句英文，三种模型怎么译？","",
        "沿用主实验锁定的八个测试位置，加上预先指定的提问。参考只展示不同的简体译法，评测保留全部有效参考。","",
        "| 编号 | 英文 | 人工参考 | GRU | CNN | Transformer |","|---:|---|---|---|---|---|"]
    for item in C["examples"]:
        lines.append("| "+" | ".join(safe(v) for v in [item["id"],item["en"]," ／ ".join(item["refs"]),*[item["translations"][n] for n in order]])+" |")
    lines.extend(["","[原始英文、贡献者及句子编号](../../deliverables/译例署名.md) · [ManyThings](https://www.manythings.org/anki/cmn-eng.zip) · [Tatoeba](https://tatoeba.org/) · [CC BY 2.0 France](https://creativecommons.org/licenses/by/2.0/fr/)。参考经 OpenCC 转简，三列模型输出保持原样。",""])
    (ARTC/"examples.md").write_text("\n".join(lines),encoding="utf8",newline="\n")
if __name__=="__main__":
    curves()
    scores()
    examples()
    raw_table()
