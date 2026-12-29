"""Render the verified, saved evidence as standalone PNG figures for the report."""
import math, os, sys, textwrap
from pathlib import Path
from corpus import ROOT,load,dump
ART=ROOT/"artifacts"
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".build"/"mpl_config"))
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager,ticker,colors
import numpy as np
from PIL import Image
NAVY="#1E3762"
BLUE="#225BA2"
RED="#B63438"
GREY="#60758D"
LINE="#D5E0ED"
DARK="#142942"
FONT=next((str(x) for x in (Path("C:/Windows/Fonts/msyh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")) if x.exists()),None)
if not FONT:raise SystemExit("Need Microsoft YaHei or Noto Sans CJK")
font_manager.fontManager.addfont(FONT)
family=font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update({"font.family":family,"axes.unicode_minus":False,"figure.facecolor":"white",
                     "text.color":DARK,"xtick.color":GREY,"ytick.color":GREY,"axes.labelcolor":DARK,"font.size":13})
def save(fig,name):
    path=ART/(name+".png")
    fig.savefig(path,dpi=170,facecolor="white")
    plt.close(fig)
    with Image.open(path) as im:
        print(path.name,im.size)

def dev_curve(summary):
    fig,ax=plt.subplots(figsize=(11.6,5.6))
    fig.subplots_adjust(left=.085,right=.97,bottom=.165,top=.79)
    fig.text(.074,.895,"每轮训练后，翻译同一组英文",size=21,weight="bold",color=NAVY)
    n=summary["corpus"]["splits"]["val"]["groups"]
    fig.text(.075,.827,f"开发集共 {n:,} 句，圆点标出各自最高分",size=12.5,color=GREY)
    max_ep=0
    top_y=0.
    best=[]
    for k,label,color,linestyle in (("完整","完整模型",BLUE,"-"),("去位置编码","去掉位置编码",RED,"--")):
        model=summary["models"][k]
        hist=model["history"]
        x=[a["epoch"] for a in hist]; y=[a["dev_bleu"] for a in hist]
        if k=="完整":
            x=[0]+x
            y=[summary["baseline_dev"]["bleu"]]+y
        imax=int(np.argmax(y))
        top_y=max(top_y,max(y))
        max_ep=max(max_ep,x[-1])
        ax.plot(x,y,color=color,lw=2.8,ls=linestyle,label=label)
        ax.scatter([x[imax]],[y[imax]],s=105,color=color,edgecolor="white",linewidth=1.4,zorder=10)
        best.append((x[imax],y[imax],color))
    ax.legend(loc="lower right",frameon=False,ncol=1,fontsize=12)
    for j,(ep,y,c) in enumerate(best):
        tight=abs(best[0][1]-best[1][1])<4 and abs(best[0][0]-best[1][0])<7
        dy=-24 if j==1 and tight else 13
        ax.annotate(f"第 {ep} 轮   {y:.2f}",xy=(ep,y),xytext=(-4 if ep>max_ep*.65 else 0,dy),textcoords="offset points",
                    fontsize=12.5,color=c,weight="bold",ha="right" if ep>max_ep*.65 else "center",
                    bbox=dict(facecolor="white",alpha=.9,edgecolor="none",pad=1.3))
    ax.set_xlim(-.25,max_ep+.45)
    ax.set_ylim(0,max(10,math.ceil((top_y+8)/5)*5))
    ax.set_xlabel("训练轮次",labelpad=7)
    ax.set_ylabel("字符级 BLEU",labelpad=9)
    xtick=2 if max_ep<27 else 3
    ax.set_xticks(list(range(0,max_ep+1,xtick)))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(10 if top_y>=30 else 5))
    ax.tick_params(length=0,labelsize=11,pad=6)
    ax.spines[["left","right","top"]].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=LINE,lw=.8)
    save(fig,"dev_curve")

def comparison(summary):
    f=summary["models"]["完整"]["test"]["bleu"]
    c=summary["models"]["去位置编码"]["test"]["bleu"]
    n=summary["corpus"]["splits"]["test"]["groups"]
    fig,ax=plt.subplots(figsize=(10.8,4.7))
    fig.subplots_adjust(left=.225,right=.94,bottom=.19,top=.71)
    fig.text(.071,.873,"同一批英文，只改变位置编码",fontsize=21,weight="bold",color=NAVY)
    fig.text(.072,.785,f"测试集 {n:,} 句，完整模型{'高' if f>=c else '低'} {abs(f-c):.2f} 个 BLEU 点",size=13,color=GREY)
    ax.barh([1,0],[f,c],height=.47,color=[BLUE,RED])
    ax.set_yticks([1,0],["完整模型","去掉位置编码"],fontsize=15,color=DARK)
    limit=math.ceil((max(f,c)*1.2+1)/5)*5
    ax.set_xlim(0,limit)
    ax.set_ylim(-.55,1.55)
    for y,val,color in [(1,f,BLUE),(0,c,RED)]:
        ax.text(val+limit*.018,y,f"{val:.2f}",color=color,va="center",fontsize=19,weight="bold")
    ax.tick_params(length=0,pad=9)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(10 if limit>35 else 5))
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=LINE,lw=.9)
    ax.set_xlabel("字符级 BLEU",labelpad=8)
    save(fig,"bleu_comparison")

def heatmap(summary):
    att=load(ART/"attention.json")
    a=np.array(att["weights"])
    # Show all source positions, including boundary symbols, and do not renormalize.
    cols=["开始"]+att["source_labels"][1:-1]+["结束"]
    rows=att["output"]
    top=math.ceil(a.max()*10)/10
    cmap=colors.LinearSegmentedColormap.from_list("attention",["#F2F6FC","#B2D1EC","#5E98CD","#1C5798","#102F5C"])
    fig,ax=plt.subplots(figsize=(10.1, max(5.65,2.6+len(rows)*.53)))
    fig.subplots_adjust(left=.13,right=.91,bottom=.145,top=.745)
    fig.text(.07,.90,"写下每个字时，模型更关注哪里？",color=NAVY,size=20,weight="bold")
    fig.text(.071,.836,"末层交叉注意力，四个头取平均。每行合计 100%，颜色越深，权重越大。",size=12.25,color=GREY)
    im=ax.imshow(a,cmap=cmap,vmin=0,vmax=top,aspect="auto",interpolation="nearest")
    ax.set_xticks(range(len(cols)),cols,fontsize=14,color=DARK)
    ax.set_yticks(range(len(rows)),rows,fontsize=15,color=DARK)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=8)
    ax.set_xticks(np.arange(-.5,len(cols),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(rows),1),minor=True)
    ax.grid(which="minor",color="white",linewidth=1.6)
    ax.tick_params(which="minor",length=0)
    for i,row in enumerate(a):
        j=int(np.argmax(row))
        ax.text(j,i,f"{row[j]:.0%}",color="white" if row[j]/top>=.5 else NAVY,weight="bold",ha="center",va="center",size=12)
    ax.spines[:].set_visible(False)
    cb=fig.colorbar(im,ax=ax,pad=.035,aspect=20,shrink=.97,format=ticker.PercentFormatter(xmax=1,decimals=0))
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0,labelsize=11)
    fig.text(.13,.055,"数字只标出每行最高权重。开始、结束是英文序列两端的标记。",color=GREY,size=11)
    save(fig,"attention")

def example_table(summary):
    examples=summary["examples"]
    fig,ax=plt.subplots(figsize=(16.5,2.1+len(examples)*.92))
    ax.set_axis_off()
    fig.subplots_adjust(left=.028,right=.975,top=.87,bottom=.078)
    fig.text(.033,.935,"同一句英文，两种模型怎样翻？",color=NAVY,weight="bold",size=23)
    fig.text(.034,.89,"首行为事先指定的问题，其后按测试集固定序号列出。参考列展示第一条简体参考译文。",size=13,color=GREY)
    content=[]
    def wrap_en(s):
        return "\n".join(textwrap.wrap(s,width=38,break_long_words=False))
    def wrap_zh(s):
        return "\n".join(s[i:i+16] for i in range(0,len(s),16))
    for r in examples:
        content.append([str(r["id"]),wrap_en(r["en"]),wrap_zh(r["refs"][0]),wrap_zh(r["prediction"]),wrap_zh(r["no_position"])])
    table=ax.table(cellText=content,colLabels=["序号","英文原句","参考中文","完整模型","去掉位置编码"],
                   colWidths=[.061,.296,.213,.215,.215],cellLoc="left",colLoc="left",bbox=[0,0,1,1])
    table.auto_set_font_size(False)
    table.set_fontsize(12.3)
    h=[1.25]+[max(1.25,max(s.count("\n")+1 for s in line)+.46) for line in content]
    for (i,j),cell in table.get_celld().items():
        cell.PAD=.06
        cell.set_height(h[i]/sum(h))
        cell.set_facecolor(NAVY if i==0 else ("#F1F5FB" if i%2 else "#FFFFFF"))
        cell.set_edgecolor("white")
        cell.set_linewidth(.85)
        t=cell.get_text()
        t.set_color("white" if i==0 else (BLUE if j==3 else DARK))
        if i==0:t.set_weight("bold")
    fig.text(.034,.028,"Tatoeba / ManyThings，CC BY 2.0 France。贡献者和原句编号见 examples.json。",size=11.5,color=GREY)
    save(fig,"translations")

if __name__=="__main__":
    s=load(ART/"summary.json")
    for f in (dev_curve,comparison,heatmap,example_table):
        f(s)
