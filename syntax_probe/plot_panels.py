"""Render two slide figures and a single-example appendix from summary.json."""
from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
WIDTH = 2880
NAVY, BLUE, INK, MUTED = "#203864", "#245892", "#172F47", "#435E77"
LINE, WHITE = "#C5D6E7", "#FFFFFF"
RAMP = [(239, 245, 252), (157, 197, 231), (71, 129, 187),
        (37, 88, 149), (22, 53, 99)]


@lru_cache(None)
def font(size, bold=False, latin=False):
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    names = ([windows / ("arialbd.ttf" if bold else "arial.ttf"),
              Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold
                                                          else "DejaVuSans.ttf")]
             if latin else [])
    names += [windows / ("msyhbd.ttc" if bold else "msyh.ttc"),
              Path("/usr/share/fonts/opentype/noto") / ("NotoSansCJK-Bold.ttc" if bold
                                                      else "NotoSansCJK-Regular.ttc"),
              Path("/System/Library/Fonts/PingFang.ttc")]
    for name in names:
        if name.is_file():
            return ImageFont.truetype(str(name), size)
    raise FileNotFoundError("Need Microsoft YaHei, Noto Sans CJK or PingFang to render Chinese.")


def shade(weight):
    assert 0 <= weight <= 1
    v = weight * (len(RAMP) - 1)
    k = min(int(v), len(RAMP) - 2)
    return tuple(round(a + (v-k)*(b-a)) for a, b in zip(RAMP[k], RAMP[k+1]))


def contrast_text(rgb):
    # Compare contrast to white and very dark blue for each annotated cell.
    def lum(c):
        a = c / 255
        return a / 12.92 if a <= .04045 else ((a+.055)/1.055)**2.4
    y = sum(lum(c)*coef for c, coef in zip(rgb, (.2126, .7152, .0722)))
    return WHITE if y <= .18 else "#071B30"


class Figure:
    def __init__(self, height):
        self.im = Image.new("RGB", (WIDTH, height), WHITE)
        self.draw = ImageDraw.Draw(self.im)

    def label(self, x, y, text, size=44, color=INK, *, bold=False, left=False, width=None):
        """Place by visible ink center so CJK and Latin share a visual midline."""
        latin = text.isascii()
        while True:
            face = font(size, bold, latin)
            a, b, c, d = face.getbbox(text)
            if width is None or c-a <= width:
                break
            size -= 1
            if size < 34:
                raise ValueError(f"Too little space for {text!r} ({width} px)")
        x0 = round(x - a if left else x-(a+c)/2)
        y0 = round(y-(b+d)/2)
        assert 0 <= x0+a and x0+c <= WIDTH and 0 <= y0+b and y0+d <= self.im.height, text
        self.draw.text((x0, y0), text, fill=color, font=face)
        return x0+c

    def rule(self, y, strong=False):
        self.draw.line((18, y, WIDTH-18, y), fill=BLUE if strong else LINE,
                       width=5 if strong else 3)

    def legend(self, x, y):
        self.label(x-52, y, "0%", 39, MUTED)
        for k in range(391):
            self.draw.line((x+k, y-14, x+k, y+14), fill=shade(k/390))
        self.label(x+462, y, "100%", 39, MUTED)

    def translation(self, x, y, case, steps, size=52):
        # Preserve the unmodified prediction, emphasizing only the plotted characters.
        for step, char in enumerate(case["target_tokens"], 1):
            emph = step in steps
            face = font(size, emph)
            self.draw.text((x, y), char, anchor="lm", font=face, fill=BLUE if emph else INK)
            x += size
        return x

    def heat_row(self, values, xs, yy, height):
        first, second = sorted(range(len(values)), key=lambda j: -values[j])[:2]
        for j, w in enumerate(values):
            lo, hi = round(xs[j])+2, round(xs[j+1])-3
            fill = shade(w)
            self.draw.rectangle((lo, yy+2, hi, yy+height-3), fill=fill)
            if j in (first, second):
                self.label((lo+hi)/2, yy+height/2, f"{w*100:.1f}", 49 if j == first else 45,
                           contrast_text(fill), bold=j == first, width=hi-lo-8)

    def grid(self, case, steps, y, label_x, start, stop, height, votes_x=None):
        src = case["source_tokens"]
        values = case["cross_attention"]["mean"]
        rows = case["cross_attention"]["rows"]
        # Each column is a genuine input position, including repeated tokens and
        # both boundary symbols. Only cell widths adapt to label length.
        sizes = [max(63 if t in ("'", ",", "?", ".") else 116,
                     font(42, False, True).getlength(t)+30) for t in src]
        extra = (stop-start-sum(sizes))/len(sizes)
        xs = [start]
        for w in sizes:
            xs.append(xs[-1]+w+extra)
        for j, token in enumerate(src):
            self.label((xs[j]+xs[j+1])/2, y-49, token, 42,
                       MUTED if token in ("<bos>", "<eos>") else INK,
                       width=xs[j+1]-xs[j]-8)
        for i, t in enumerate(steps):
            row = rows[t-1]
            yy = y+i*height
            mid = yy+height/2
            self.label(label_x, mid, row["token"], 55, NAVY, bold=True)
            if votes_x is not None:
                self.label(votes_x, mid, f'{row["heads_matching_top1"]} / 4', 48, NAVY, bold=True)
            self.heat_row(values[t-1], xs, yy, height)

    def save(self, name):
        self.im.save(HERE / name, dpi=(240, 240))
        print(name, self.im.size)


def main_figure(cases):
    fig = Figure(1056)
    fig.label(35, 50, "测试组与模型译文", 44, NAVY, bold=True, left=True)
    fig.label(846, 50, "生成字", 41, NAVY, bold=True)
    fig.label(958, 50, "解码器末层交叉注意力 · 四头均值（%）", 43, NAVY, bold=True, left=True)
    fig.legend(2080, 50)
    fig.label(2752, 50, "一致的头数", 41, NAVY, bold=True)
    fig.rule(99, True)
    # Two consecutive target characters per example. 也 gives local context for 不.
    for i, (number, steps) in enumerate(((138, (4, 5)), (27, (4, 5)), (123, (1, 2)))):
        case = cases[number]
        top = 100 + i*288
        end = fig.label(36, top+56, case["phenomenon"], 52, NAVY, bold=True, left=True)
        fig.label(end+36, top+56, f"#{number}", 45, BLUE, bold=True, left=True)
        fig.label(36, top+143, case["en"], 46, MUTED, left=True, width=720)
        right = fig.translation(36, top+225, case, steps)
        assert right <= 775
        fig.grid(case, steps, top+104, 846, 954, 2632, 80, 2752)
        fig.rule(top+288)
    fig.label(36, 1010, "每行标出最高值（粗体）和次高值。右列统计四个头中有几个将该行最深色的英文位置排在首位。",
              41, MUTED, left=True)
    fig.save("attention_panels.png")


def before_figure(cases):
    fig = Figure(1056)
    fig.label(34, 48, "时间从句中的 before", 50, NAVY, bold=True, left=True)
    fig.label(650, 48, "解码器末层交叉注意力 · 四头均值（%） · 每行标出最高值（粗体）和次高值",
              41, MUTED, left=True)
    fig.legend(2324, 48)
    fig.rule(96, True)
    for i, number in enumerate((228, 126)):
        case = cases[number]
        step = case["focus_steps"][0]
        row = case["cross_attention"]["rows"][step-1]
        assert row["token"] == "前"
        top = 98+482*i
        fig.label(34, top+62, f"#{number}", 49, BLUE, left=True, bold=True)
        fig.label(198, top+62, case["en"], 48, INK, left=True, width=1170)
        fig.label(1420, top+62, "模型", 41, MUTED, left=True)
        phrase = range(step-2, step+1) if number == 228 else (step, step+1)
        right = fig.translation(1530, top+60, case, phrase, 49)
        assert right <= 2010
        fig.label(2075, top+62, "参考", 41, MUTED, left=True)
        fig.label(2188, top+62, case["refs"][0], 45, INK, left=True, width=665)
        fig.label(108, top+157, "生成字", 41, MUTED, bold=True)
        fig.grid(case, (step, step+1), top+206, 108, 198, 2850, 79)
        fig.label(34, top+419, "生成“前”时各头的最高权重", 42, NAVY, left=True, bold=True)
        for k, h in enumerate(row["head_top1"]):
            src = case["source_tokens"]
            name = h["token"]
            if src.count(name) > 1:
                name = f'第{src[:h["position"]+1].count(name)}个 {name}'
            x = 636 + k*560
            fig.draw.line((x-42, top+390, x-42, top+448), fill=LINE, width=3)
            fig.label(x, top+419, f"H{k+1}", 42, MUTED, bold=True, left=True)
            end = fig.label(x+85, top+419, name, 45, BLUE, bold=True, left=True, width=224)
            fig.label(end+31, top+419, f'{h["weight"]:.1%}', 47, INK, left=True)
        if i == 0:
            fig.rule(top+482)
    fig.save("attention_before.png")


def encoder_figure(case):
    """One English query, all four heads in their original order, then decoder means."""
    fig = Figure(1056)
    enc = case["encoder_self_attention"]
    query = enc["query_position"]
    src = case["source_tokens"]
    assert src[query] == "how" and len(src) == 8
    fig.label(35, 58, "#70", 52, BLUE, left=True, bold=True)
    fig.label(185, 58, case["en"], 54, NAVY, left=True, bold=True)
    fig.label(1075, 58, "模型", 43, MUTED, left=True)
    fig.translation(1200, 56, case, case["focus_steps"], 53)
    fig.label(1700, 58, "参考", 43, MUTED, left=True)
    fig.label(1825, 58, case["refs"][0], 50, INK, left=True)
    fig.legend(2324, 58)
    fig.rule(119, True)
    xs = [845+250*j for j in range(len(src)+1)]
    for j, token in enumerate(src):
        fig.label((xs[j]+xs[j+1])/2, 183, token, 48, NAVY, bold=True)
    fig.label(35, 178, "注意力类型", 44, NAVY, bold=True, left=True)
    fig.label(673, 178, "各头 / 生成字", 44, NAVY, bold=True)
    fig.label(35, 301, "编码器自注意力", 53, NAVY, bold=True, left=True)
    fig.label(35, 402, "以英文 how 为查询", 46, INK, left=True)
    tops = [r["token"] for r in enc["rows"][query]["head_top1"]]
    assert tops[0] == tops[1] == tops[2]
    fig.label(35, 517, f"H1 至 H3 首位均为 {tops[0]}", 43, BLUE, left=True)
    fig.label(35, 594, f"H4 首位为 {tops[3]}", 43, BLUE, left=True)
    rows = [enc["mean"][query]] + [h[query] for h in enc["per_head"]]
    for i, values in enumerate(rows):
        yy = 235+86*i
        fig.label(673, yy+43, "四头均值" if i == 0 else f"H{i}", 45, NAVY, bold=i == 0)
        fig.heat_row(values, xs, yy, 86)
    fig.rule(706)
    fig.label(35, 799, "解码器交叉注意力", 53, NAVY, bold=True, left=True)
    fig.label(35, 883, "生成字的四头均值", 46, INK, left=True)
    for i, step in enumerate(case["focus_steps"]):
        yy = 750+86*i
        fig.label(673, yy+43, case["target_tokens"][step-1], 52, NAVY, bold=True)
        fig.heat_row(case["cross_attention"]["mean"][step-1], xs, yy, 86)
    fig.rule(960)
    fig.label(35, 1008, "两种注意力均取各自末层，列为同一句的英文位置。每行标出最高值（粗体）和次高值，单位为 %。",
              41, MUTED, left=True)
    fig.save("encoder_how.png")


def render(summary):
    cases = {case["id"]: case for case in summary["cases"]}
    main_figure(cases)
    before_figure(cases)
    encoder_figure(cases[70])


if __name__ == "__main__":
    render(json.loads((HERE / "summary.json").read_text(encoding="utf-8")))
