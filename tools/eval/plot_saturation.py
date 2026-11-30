#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
画 EXP-20261130-01 的主图：内部饱和率 vs 输入像素越界率（对数横轴）

读 results/指标表_20261130.csv，出
results/figures/fig_饱和率_vs_像素越界_20261130.png

用法：python plot_saturation.py --csv ../results/指标表_20261130.csv --out ../results/figures
"""
import argparse
import csv
import math
import os

from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    r"C:/Windows/Fonts/msyh.ttc",
    r"C:/Windows/Fonts/simhei.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]

ORDER = ["normal", "tunnel_3x", "tunnel_6x", "headlight_8x", "headlight_20x",
         "hardglare_5x", "gain_2x_clip", "gain_4x_clip", "dark_0.3x",
         "gain_2x_noclip", "gain_4x_noclip"]

LABEL = {
    "normal": "正常帧（基准）",
    "tunnel_3x": "隧道口 3×",
    "tunnel_6x": "隧道口 6×",
    "headlight_8x": "对向车灯 8×",
    "headlight_20x": "对向车灯 20×",
    "hardglare_5x": "强眩光 5×",
    "gain_2x_clip": "全局提亮 2×（截断）",
    "gain_4x_clip": "全局提亮 4×（截断）",
    "dark_0.3x": "压暗 0.3×",
    "gain_2x_noclip": "提亮 2×（不截断）",
    "gain_4x_noclip": "提亮 4×（不截断）",
}
PHYSICAL = {"normal", "tunnel_3x", "tunnel_6x", "headlight_8x", "headlight_20x",
            "hardglare_5x", "gain_2x_clip", "gain_4x_clip", "dark_0.3x"}

W, H = 1400, 940
PAD_L, PAD_R, PAD_T, PAD_B = 300, 330, 168, 124
ROW_H = 56
C_PHYS = (36, 96, 158)       # 物理条件：蓝
C_NONPHYS = (222, 122, 38)   # 非物理对照：橙
C_GREY = (110, 110, 110)
C_LIGHT = (222, 226, 232)


def load_font(size):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def read_csv(path):
    d = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            d.setdefault(r["config"], {})[r["metric"]] = float(r["value"])
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--lo", type=float, default=-3.0, help="log10 下限（%%）")
    ap.add_argument("--hi", type=float, default=1.0, help="log10 上限（%%）")
    a = ap.parse_args()

    data = read_csv(a.csv)
    os.makedirs(a.out, exist_ok=True)

    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = load_font(34)
    f_sub = load_font(19)
    f_lab = load_font(21)
    f_val = load_font(20)
    f_tick = load_font(17)
    f_note = load_font(17)

    d.text((PAD_L, 34), "真实过曝下，内部饱和率不动，动的是像素越界率", font=f_title, fill=(20, 20, 20))
    d.text((PAD_L, 86), "EXP-20261130-01　yolov8n · 5 张实拍 · 73 个张量池化 · 横轴为对数刻度",
           font=f_sub, fill=C_GREY)

    x0, x1 = PAD_L, W - PAD_R
    span = x1 - x0

    # 右列表头
    d.text((x1 + 22, PAD_T - 40), "输入像素越界率", font=f_tick, fill=C_GREY)

    def sx(v):
        return x0 + (math.log10(max(v, 10 ** a.lo)) - a.lo) / (a.hi - a.lo) * span

    # 网格与刻度
    for e in range(int(a.lo), int(a.hi) + 1):
        v = 10.0 ** e
        px = sx(v)
        d.line([(px, PAD_T - 8), (px, H - PAD_B + 6)], fill=C_LIGHT, width=2)
        t = ("%.3f%%" % v) if v < 0.01 else ("%.2f%%" % v if v < 1 else "%.0f%%" % v)
        tw = d.textlength(t, font=f_tick)
        d.text((px - tw / 2, H - PAD_B + 14), t, font=f_tick, fill=C_GREY)

    # 正常帧基准线
    base = data["normal"]["内部激活饱和率"]
    bx = sx(base)
    for yy in range(PAD_T, H - PAD_B, 12):
        d.line([(bx, yy), (bx, yy + 6)], fill=(190, 60, 60), width=2)

    # 条形
    y = PAD_T
    for key in ORDER:
        if key not in data:
            continue
        v = data[key]["内部激活饱和率"]
        pix = data[key]["输入像素越界率"]
        color = C_PHYS if key in PHYSICAL else C_NONPHYS
        bx2 = sx(v)
        d.rectangle([x0, y + 14, max(bx2, x0 + 3), y + 42], fill=color)
        d.text((PAD_L - 16 - d.textlength(LABEL.get(key, key), font=f_lab), y + 18),
               LABEL.get(key, key), font=f_lab, fill=(30, 30, 30))
        # 右侧标注像素越界率
        txt = ("%5.2f%%" % pix) if pix < 1 else ("%5.1f%%" % pix)
        d.text((W - PAD_R + 22, y + 18), txt, font=f_val, fill=(60, 60, 60))
        y += ROW_H

    # 图例与说明
    ly = H - PAD_B + 40
    d.rectangle([PAD_L, ly + 4, PAD_L + 20, ly + 22], fill=C_PHYS)
    d.text((PAD_L + 30, ly), "物理条件（相机按满量程截断）", font=f_note, fill=(40, 40, 40))
    d.rectangle([PAD_L + 330, ly + 4, PAD_L + 350, ly + 22], fill=C_NONPHYS)
    d.text((PAD_L + 360, ly), "非物理对照（允许数值 > 1）", font=f_note, fill=(40, 40, 40))
    d.text((PAD_L + 690, ly), "红色虚线：正常帧水平", font=f_note, fill=(190, 60, 60))
    d.text((PAD_L, ly + 34),
           "注：像素越界率从 0.01% 涨到 96.6%（约 4 个数量级），物理条件下内部饱和率始终在 0.002%–0.008% 之间。",
           font=f_note, fill=C_GREY)

    p = os.path.join(a.out, "fig_饱和率_vs_像素越界_20261130.png")
    img.save(p, optimize=True)
    print("写出", p, "%.0f KB" % (os.path.getsize(p) / 1024))


if __name__ == "__main__":
    main()
