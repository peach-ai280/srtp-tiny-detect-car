#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
INT8 激活饱和率测量（PC 端）

对应实验：EXP-20261130-01
用途：回答一个问题——真实光学退化（过曝/眩光/隧道口）发生时，
      网络内部的 INT8 激活会不会被推到量化范围之外（即"饱和"）。

做法：
  1. 把 ONNX 里每个 Conv / Add 的输出都挂成图输出，一次前向拿到全部层激活。
  2. 用一批"正常"图做标定，逐张量取 max|x|，得该层标尺 scale = max|x| / 127
     （激活按 per-tensor 对称量化，与 TFLM / CMSIS-NN 的常见做法一致）。
  3. 对每种输入条件跑一遍，统计每个张量里 |x| >= 126.5*scale 的元素占比，
     这些元素写回 int8 时会被截到 ±127，即"饱和"。

⚠ 本脚本量的是"越界比例"，截断误差不会向下游传播（真机会）。
  所以输出是下界，不是全量化仿真的结果。

用法：
  python exp_saturation.py --model models/yolov8n.onnx --images imgs/ --out out/
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper
from PIL import Image

TAP_OPS = ("Conv", "Add")
CLIP_K = 126.5  # round(x/scale) >= 127  <=>  x >= 126.5*scale


# ---------------------------------------------------------------- 预处理
def letterbox(img, size, color=114):
    w, h = img.size
    s = min(size / w, size / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    im = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (color, color, color))
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas, dtype=np.float32) / 255.0


def to_nchw(a):
    return np.transpose(a, (2, 0, 1))[None, ...]


# ---------------------------------------------------------------- 退化条件
def _blob(yy, xx, cy, cx, sigma, amp):
    return amp * np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2)))


def cond_gain(g, clip):
    def f(a):
        v = a * g
        return np.clip(v, 0.0, 1.0) if clip else v
    return f


def cond_tunnel(amp):
    """隧道口：一块矩形区域过曝，边界锐利，区域外不动"""
    def f(a):
        out = a.copy()
        h, w, _ = a.shape
        y0, y1 = int(h * 0.05), int(h * 0.55)
        x0, x1 = int(w * 0.30), int(w * 0.95)
        out[y0:y1, x0:x1] = np.clip(out[y0:y1, x0:x1] * amp + 0.55, 0, 1)
        return out
    return f


def cond_headlight(amp, sigma_frac):
    """对向车灯：小半径高幅值光斑 + 衰减"""
    def f(a):
        h, w, _ = a.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        g = _blob(yy, xx, h * 0.55, w * 0.25, sigma_frac * max(h, w), amp)
        return np.clip(a + g[..., None], 0, 1)
    return f


def cond_hardglare(amp):
    """强眩光：小半径核心 + 大面积散射底噪"""
    def f(a):
        h, w, _ = a.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        core = _blob(yy, xx, h * 0.30, w * 0.60, 0.06 * max(h, w), amp)
        halo = _blob(yy, xx, h * 0.30, w * 0.60, 0.35 * max(h, w), amp * 0.35)
        return np.clip(a * 1.15 + (core + halo)[..., None] + 0.05, 0, 1)
    return f


CONDS = [
    ("normal", lambda a: a.copy(), "正常帧（基准）"),
    ("gain_2x_clip", cond_gain(2.0, True), "全局提亮 2 倍，按满量程截断（真实相机行为）"),
    ("gain_4x_clip", cond_gain(4.0, True), "全局提亮 4 倍，按满量程截断"),
    ("gain_2x_noclip", cond_gain(2.0, False), "全局提亮 2 倍，不截断（实验室对照，非物理）"),
    ("gain_4x_noclip", cond_gain(4.0, False), "全局提亮 4 倍，不截断（实验室对照，非物理）"),
    ("tunnel_3x", cond_tunnel(3.0), "隧道口：局部矩形过曝 3 倍"),
    ("tunnel_6x", cond_tunnel(6.0), "隧道口：局部矩形过曝 6 倍"),
    ("headlight_8x", cond_headlight(8.0, 0.05), "对向车灯：小光斑 8 倍"),
    ("headlight_20x", cond_headlight(20.0, 0.04), "对向车灯：小光斑 20 倍"),
    ("hardglare_5x", cond_hardglare(5.0), "强眩光：核心 5 倍 + 大面积散射"),
    ("dark_0.3x", lambda a: a * 0.3, "压暗到 0.3 倍（反向对照）"),
]


# ---------------------------------------------------------------- 图改造
def build_tap_model(src, dst):
    if os.path.exists(dst):
        return dst
    m = onnx.load(src)
    g = m.graph
    exist = {o.name for o in g.output}
    n_tap = 0
    for n in g.node:
        if n.op_type in TAP_OPS and n.output and n.output[0] not in exist:
            g.output.append(helper.make_empty_tensor_value_info(n.output[0]))
            n_tap += 1
    m = onnx.shape_inference.infer_shapes(m, strict_mode=False)
    onnx.save(m, dst)
    print("[tap] 挂出 %d 个张量 -> %s" % (n_tap, dst))
    return dst


def main():
    ap = argparse.ArgumentParser(description="INT8 激活饱和率测量")
    ap.add_argument("--model", required=True, help="输入 ONNX 模型")
    ap.add_argument("--images", required=True, help="正常图目录（标定集）")
    ap.add_argument("--out", default="out", help="输出目录")
    ap.add_argument("--size", type=int, default=640, help="网络输入边长")
    ap.add_argument("--input-name", default=None, help="输入张量名，默认取模型第一个输入")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tap = build_tap_model(args.model, os.path.join(args.out, "tap_model.onnx"))

    sess = ort.InferenceSession(tap, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    iname = args.input_name or sess.get_inputs()[0].name
    print("[ort] 输入=%s  输出张量=%d" % (iname, len(names)))

    files = sorted(f for f in os.listdir(args.images)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not files:
        sys.exit("图目录为空：%s" % args.images)
    arrs = [letterbox(Image.open(os.path.join(args.images, f)).convert("RGB"), args.size)
            for f in files]
    print("[data] %d 张图，输入 %dx%d" % (len(arrs), args.size, args.size))

    def run(a):
        return sess.run(names, {iname: to_nchw(a)})

    # ---- 标定 ----
    cal = {n: 0.0 for n in names}
    for i, a in enumerate(arrs, 1):
        for n, v in zip(names, run(a)):
            cal[n] = max(cal[n], float(np.abs(v).max()))
        print("\r[cal] %d/%d" % (i, len(arrs)), end="")
    print()
    scale = {n: (cal[n] / 127.0 if cal[n] > 0 else 1e-6) for n in names}
    clip_lv = {n: CLIP_K * scale[n] for n in names}

    # ---- 逐条件测量 ----
    rows, summary = [], []
    for cname, fn, desc in CONDS:
        agg = {n: [0, 0] for n in names}
        mx = {n: 0.0 for n in names}
        pix_hit = 0
        for a in arrs:
            b = fn(a)
            pix_hit += int((b >= 0.999).sum())
            for n, v in zip(names, run(b)):
                av = np.abs(v)
                agg[n][0] += int((av >= clip_lv[n]).sum())
                agg[n][1] += av.size
                mx[n] = max(mx[n], float(av.max()))
        for n in names:
            sat, tot = agg[n]
            rows.append(dict(cond=cname, layer=n, sat=sat, numel=tot,
                             rate=sat / tot, max_abs=mx[n],
                             clip=clip_lv[n], ratio=mx[n] / clip_lv[n]))
        s = sum(agg[n][0] for n in names)
        t = sum(agg[n][1] for n in names)
        first = "/model.0/conv/Conv_output_0"
        summary.append(dict(cond=cname, desc=desc,
                            pixel_clip=pix_hit / (len(arrs) * args.size * args.size * 3),
                            sat=s, numel=t, rate=s / t,
                            n_layers_over_1pct=sum(1 for n in names if agg[n][0] / agg[n][1] > 0.01),
                            max_ratio=max(mx[n] / clip_lv[n] for n in names),
                            layer0_rate=(agg[first][0] / agg[first][1]) if first in agg else None,
                            layer0_ratio=(mx[first] / clip_lv[first]) if first in agg else None))
        print("[run] %-16s 像素越界 %6.2f%%  内部饱和 %7.4f%%" %
              (cname, summary[-1]["pixel_clip"] * 100, summary[-1]["rate"] * 100))

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(dict(model=os.path.abspath(args.model), n_images=len(arrs),
                       size=args.size, clip_k=CLIP_K,
                       images=files, summary=summary), fp, indent=1, ensure_ascii=False)
    with open(os.path.join(args.out, "per_layer.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== 汇总 ===")
    print("%-16s %11s %11s %11s" % ("条件", "像素越界", "内部饱和", "第1层饱和"))
    for s in summary:
        l0 = "%.4f%%" % (s["layer0_rate"] * 100) if s["layer0_rate"] is not None else "-"
        print("%-16s %10.2f%% %10.4f%% %11s" %
              (s["cond"], s["pixel_clip"] * 100, s["rate"] * 100, l0))
    print("\n写出 %s/{summary.json, per_layer.csv}" % args.out)


if __name__ == "__main__":
    main()
