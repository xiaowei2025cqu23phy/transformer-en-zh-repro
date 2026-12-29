"""Trace the scope of each comparison to the exact user-supplied PDF, without redistributing the file."""
from corpus import ROOT,load,sha,dump
from pathlib import Path
import subprocess,sys
folder=ROOT/"artifacts/paper_checks"
plan=load(ROOT/"paper_checks/plan.json")
def build(source):
    digest=sha(source)
    assert digest=="bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697"
    text=subprocess.run(["pdftotext","-layout",str(source),"-"],capture_output=True,check=True).stdout.decode("utf8")
    pages=text.split(chr(12))
    assert "Table 2:" in pages[7] and "GNMT + RL" in pages[7] and "ConvS2S" in pages[7]
    assert "Table 3:" in pages[8] and all("("+c+")" in pages[8] for c in "ABCDE")
    assert "3.2.1" in pages[3] and "Scaled Dot-Product" in pages[3] and "Positional Encoding" in pages[5]
    items=[
       ("表 3(A)",9,"注意力头数","总宽度不变时比较头数。","等宽单头"),
       ("表 3(B)",9,"键的维度","查询与键同步缩小，值保持原宽。","查询键减半"),
       ("表 3(C)",9,"模型容量","选取前馈层宽度这一项，改为原来的一半。","前馈减半"),
       ("表 3(D)",9,"随机失活","单独关闭 dropout。","关闭随机失活"),
       ("表 3(D)",9,"标签平滑","单独关闭标签平滑。","关闭标签平滑"),
       ("表 3(E)",9,"位置表示","以正弦表为初值，允许表内参数更新。","可学习位置"),
       ("自设，见第 3.2.1 节",4,"点积缩放","原文讨论缩放的原因，本实验去掉除数。","不缩放点积"),
       ("自设，见第 3.5 节",6,"位置编码","原文解释如何加入位置，本实验同时移除两端的位置信息。","去位置编码"),
       ("表 2",8,"循环翻译模型","用带注意力的双向 GRU 代表循环模型，不复刻 GNMT 和强化学习。","GRU"),
       ("表 2",8,"卷积翻译模型","用简化的门控卷积模型代表卷积家族，细节见登记。","CNN")]
    assert {k for a,b,c,d,k in items}==set(plan["changes"])-{"完整"}
    ref=dict(title="Attention Is All You Need",authors="Vaswani et al.",year=2017,
             url="https://arxiv.org/abs/1706.03762",supplied_pdf_sha256=digest,
             note="页码以下发论文 PDF 为准。表 2 比较架构家族，表 3 使用开发集比较单项改动。本实验不直接对齐语言、规模、计分单位或预算。",
             comparisons={name:dict(location=where,page=page,component=what,scope=why) for where,page,what,why,name in items})
    dump(folder/"paper_map.json",ref)
    print("paper matched",digest,len(items))
if __name__=="__main__":
    build(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/".build/reference-paper.pdf")
