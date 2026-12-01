#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EXP-20261130-01 审计补测：结论对"标定方式"有多敏感

背景：v1 只用了 max 标定，就得出"过曝不会把内部激活推出量化范围"。
      而 v1 自己的"异常与怀疑"第 4 条写过：换成 99.99% 分位标定会更高。
      写了没算——这个脚本就是把它算出来。

三组标定，6 个测试条件，同一模型同一批图：

  A  cal = 正常图,  max        -> 复现 v1（必须对上 0.0081%）
  B  cal = 压暗 0.3×, max      -> 模拟"标定集偏暗、上线遇亮"
  C  cal = 正常图,  p99.99     -> 真机常用分位标定

输出 out/audit_calib.json，以及终端汇总表。

用法：
  python audit_calib.py --model models/yolov8n.onnx --images imgs/ --out out_audit/
"""
import argparse
import json
import os

import numpy as np
import onnxruntime as ort
from PIL import Image

from exp_saturation import (CLIP_K, build_tap_model, cond_gain, cond_hardglare,
                            cond_headlight, cond_tunnel, letterbox, to_nchw)

L1 = "/model.0/conv/Conv_output_0"   # 唯一直接吃像素的一层
STRIDE_CAP = 400_000                 # 分位标定时每个张量最多取这么多元素

CONDS = [
    ("normal", lambda a: a.copy()),
    ("gain_2x_clip", cond_gain(2.0, True)),
    ("gain_4x_clip", cond_gain(4.0, True)),
    ("tunnel_6x", cond_tunnel(6.0)),
    ("headlight_20x", cond_headlight(20.0, 0.04)),
    ("hardglare_5x", cond_hardglare(5.0)),
]


def main():
    ap = argparse.ArgumentParser(description="标定敏感性审计")
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="out_audit")
    ap.add_argument("--size", type=int, default=640)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tap = build_tap_model(args.model, os.path.join(args.out, "tap_model.onnx"))
    sess = ort.InferenceSession(tap, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    iname = sess.get_inputs()[0].name

    files = sorted(f for f in os.listdir(args.images)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not files:
        raise SystemExit("图目录为空：%s" % args.images)
    arrs = [letterbox(Image.open(os.path.join(args.images, f)).convert("RGB"), args.size)
            for f in files]
    print("[data] %d 张图，%d 个张量" % (len(arrs), len(names)))

    def run(a):
        return dict(zip(names, sess.run(names, {iname: to_nchw(a)})))

    def calib(outs, mode):
        out = {}
        for n in names:
            if mode == "max":
                m = max(float(np.abs(o[n]).max()) for o in outs)
            else:
                vs = []
                for o in outs:
                    v = np.abs(o[n]).ravel()
                    vs.append(v[::max(1, v.size // STRIDE_CAP)])
                m = float(np.percentile(np.concatenate(vs), mode))
            out[n] = m / 127.0 if m > 0 else 1e-6
        return out

    normal_outs = [run(a) for a in arrs]
    dark_outs = [run(a * 0.3) for a in arrs]   # 压暗标定集

    calibs = [
        ("A_cal_normal_max", calib(normal_outs, "max")),
        ("B_cal_dark_max", calib(dark_outs, "max")),
        ("C_cal_normal_p9999", calib(normal_outs, 99.99)),
    ]

    res = {}
    for cname, scale in calibs:
        clip_lv = {n: CLIP_K * scale[n] for n in names}
        res[cname] = {}
        for cond, fn in CONDS:
            agg = {n: [0, 0] for n in names}
            mx = {n: 0.0 for n in names}
            for a in arrs:
                for n, v in run(fn(a)).items():
                    av = np.abs(v)
                    agg[n][0] += int((av >= clip_lv[n]).sum())
                    agg[n][1] += av.size
                    mx[n] = max(mx[n], float(av.max()))
            s = sum(agg[n][0] for n in names)
            t = sum(agg[n][1] for n in names)
            res[cname][cond] = dict(
                sat=s / t,
                l1_sat=agg[L1][0] / agg[L1][1],
                l1_ratio=mx[L1] / clip_lv[L1],
                max_ratio=max(mx[n] / clip_lv[n] for n in names),
            )
            print("[%-20s] %-14s 内部 %8.4f%%  第1层 %8.4f%%  第1层越界 %5.2f×" % (
                cname, cond, s / t * 100, agg[L1][0] / agg[L1][1] * 100,
                res[cname][cond]["l1_ratio"]))

    with open(os.path.join(args.out, "audit_calib.json"), "w", encoding="utf-8") as fp:
        json.dump(dict(model=os.path.abspath(args.model), n_images=len(arrs),
                       images=files, clip_k=CLIP_K, result=res),
                  fp, indent=1, ensure_ascii=False)
    print("\n写出 %s/audit_calib.json" % args.out)


if __name__ == "__main__":
    main()
