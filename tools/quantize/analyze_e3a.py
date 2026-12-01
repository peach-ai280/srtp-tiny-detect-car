#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
analyze_e3a.py —— 在 per_frame_coco.csv 上补对照信号，重算 AUC，画 ROC

为什么要这一步：E3a 只回答"饱和率能不能挑出错帧"，但审稿人和 E4 会问第二句
——"它是不是另外某个量的马甲"。所以至少要把两个最便宜的对照放进来：

  亮度（整图均值）        如果饱和率和亮度 AUC 几乎一样，那它就是测光表
  像素越界率（≥250/255）  如果它和饱和率同分，那饱和率没有额外信息

这两个量都不需要额外推理，读图就有。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw

from exp_e3a import auc_score, roc_points


def brightness(path: str):
    im = Image.open(path).convert("L").resize((160, 160), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    return float(a.mean() / 255.0), float((a >= 250).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="exp_e3a.py 的输出目录")
    ap.add_argument("--imgdir", required=True)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.dir, "per_frame_coco.csv"),
                                    encoding="utf-8-sig")))
    for r in rows:
        p = os.path.join(args.imgdir, r["file"])
        b, c = brightness(p) if os.path.exists(p) else (float("nan"), float("nan"))
        r["bright"] = b
        r["cliprate"] = c

    # 把补列后的逐帧表写回去（另存，不改原始）
    out_csv = os.path.join(args.dir, "per_frame_plus.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def col(k):
        return np.array([float(r[k]) for r in rows])

    signals: Dict[str, np.ndarray] = {
        "饱和率(层均值)": col("sat_mean"),
        "饱和率(最大层)": col("sat_max"),
        "1-最高置信度": 1.0 - col("max_conf"),
        "整图亮度": col("bright"),
        "像素越界率(>=250)": col("cliprate"),
    }
    labels = {
        "严格(漏检或误检)": col("wrong_strict").astype(int),
        "中等(漏检>=30%或有误检)": col("wrong_mid").astype(int),
        "漏检过半": col("wrong_miss").astype(int),
        "有误检": col("wrong_anyfp").astype(int),
    }

    table = {}
    for ln, y in labels.items():
        table[ln] = {}
        for sn, s in signals.items():
            a = auc_score(y, s)
            table[ln][sn] = round(float(a), 4)

    # 相关系数（饱和率 vs 对照），用 Spearman（秩）
    def spearman(a, b):
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        return float(np.corrcoef(ra, rb)[0, 1])

    corr = {}
    s_sat = signals["饱和率(层均值)"]
    for k, v in signals.items():
        if k.startswith("饱和率"):
            continue
        corr[k] = round(spearman(s_sat, v), 3)

    prim = "漏检过半"
    curves = []
    for sn in ["饱和率(层均值)", "1-最高置信度", "整图亮度", "像素越界率(>=250)"]:
        fx, fy = roc_points(labels[prim], signals[sn])
        idx = np.linspace(0, len(fx) - 1, min(400, len(fx))).astype(int)
        curves.append((sn, fx[idx], fy[idx], table[prim][sn]))
    draw(curves, os.path.join(args.dir, "roc_plus.png"), prim)

    res = {"n": len(rows), "primary_label": prim, "auc": table,
           "spearman_vs_sat": corr,
           "n_pos": {k: int(v.sum()) for k, v in labels.items()}}
    with open(os.path.join(args.dir, "auc_plus.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print("n=%d  主口径=%s (正例 %d)" % (len(rows), prim, res["n_pos"][prim]))
    print("\n%-22s %8s %8s %8s %8s" % ("信号", "严格", "中等", "漏检过半", "有误检"))
    for sn in signals:
        print("%-22s %8.4f %8.4f %8.4f %8.4f"
              % (sn, table["严格(漏检或误检)"][sn], table["中等(漏检>=30%或有误检)"][sn],
                 table["漏检过半"][sn], table["有误检"][sn]))
    print("\n与饱和率(层均值)的 Spearman 相关：")
    for k, v in corr.items():
        print("  %-20s %+.3f" % (k, v))
    print("\n产出：%s" % out_csv)
    print("      %s" % os.path.join(args.dir, "auc_plus.json"))
    print("      %s" % os.path.join(args.dir, "roc_plus.png"))


def draw(curves, path, title, W=760, H=580):
    img = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(img)
    L, T, R, B = 90, 50, W - 210, H - 80
    d.rectangle([L, T, R, B], outline=(60, 60, 60))
    for k in range(1, 5):
        d.line([L, T + (B - T) * k / 5, R, T + (B - T) * k / 5], fill=(225, 225, 225))
        d.line([L + (R - L) * k / 5, T, L + (R - L) * k / 5, B], fill=(225, 225, 225))
    d.line([L, B, R, T], fill=(170, 170, 170))
    colors = [(200, 40, 40), (40, 90, 190), (30, 140, 70), (170, 60, 170)]
    for i, (lab, fx, fy, av) in enumerate(curves):
        c = colors[i % len(colors)]
        pts = [(L + (R - L) * float(a), B - (B - T) * float(b)) for a, b in zip(fx, fy)]
        if len(pts) > 1:
            d.line(pts, fill=c, width=3)
        y = T + 18 + i * 26
        d.line([R + 16, y, R + 46, y], fill=c, width=3)
        d.text((R + 54, y - 6), "%s %.3f" % (lab, av), fill=(30, 30, 30))
    d.text((L, B + 26), "FPR", fill=(30, 30, 30))
    d.text((L - 60, T - 32), "TPR", fill=(30, 30, 30))
    d.text((L, T - 32), "E3a ROC / label=%s" % title, fill=(30, 30, 30))
    img.save(path)


if __name__ == "__main__":
    main()
