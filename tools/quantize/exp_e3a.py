#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
exp_e3a.py —— E3a：公开数据上算饱和率，出第一个 AUC

对应《实验总手册》5.2 的六步：
  1. 官方 YOLO 权重 -> ONNX
  2. INT8 静态量化，校准集从 COCO train 抽 200 张（不能用 val）
  3. 在 COCO val2017 子集上跑推理
  4. 每个 Conv 输出后数 ==127 和 ==-128 的个数 / 该层元素总数
  5. 每帧一行存 csv：文件名、饱和率、预测框数、最高置信度、这一帧对不对
  6. 画 ROC，算 AUC

与 EXP-20261130-01 的区别（那次是 v1/v2 的预实验，不是 E3a）：
  * 那次用 float 张量 + 门限 126.5*scale 近似；这次直接在 QDQ 模型的
    QuantizeLinear 输出（int8）上数 ==127 / ==-128，跟手册写法一致。
  * 那次没有"这一帧对不对"这一列，所以画不出 ROC；这次补上。
  * 那次标定集 = 测试集；这次校准只从 train 抽，测试只用 val。

用法：
  python exp_e3a.py --model models/yolov8n.onnx \
      --ann coco/annotations/instances_val2017.json \
      --imgdir coco/val2017 \
      --calib-dir coco/calib_train \
      --limit 800 --out out_e3a

注意：--size 由 ONNX 固定输入决定；若模型是固定 640，就只能在 640 上跑。
      项目 T16 定的是 192，两者不是同一个模型，见报告里的"口径未定"一节。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageDraw
from onnx import TensorProto, helper


# --------------------------------------------------------------------------
# 图像预处理 / 后处理
# --------------------------------------------------------------------------
MEAN = 0.0
STD = 255.0
PAD = 114


def letterbox(path: str, size: int) -> Tuple[np.ndarray, float, int, int, Tuple[int, int]]:
    """返回 (1,3,S,S) float32、缩放比、pad、原图尺寸"""
    im = Image.open(path).convert("RGB")
    w0, h0 = im.size
    r = min(size / w0, size / h0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    im2 = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (PAD, PAD, PAD))
    pw, ph = (size - nw) // 2, (size - nh) // 2
    canvas.paste(im2, (pw, ph))
    x = np.asarray(canvas, dtype=np.float32) / STD  # 0..1
    x = np.transpose(x, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(x), r, pw, ph, (w0, h0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> List[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / np.maximum(1e-9, areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thr]
    return keep


def decode(out: np.ndarray, r: float, pw: int, ph: int, w0: int, h0: int,
           conf: float, iou_thr: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    out: (1,84,N) -> boxes(n,4) xyxy 原图坐标, cls(n,), score(n,)
    返回还附带 max_conf / mean_conf(>conf 的框) 供对照信号用
    """
    p = out[0].T  # (N,84)
    cls_scores = p[:, 4:]
    cls = cls_scores.argmax(1)
    sc = cls_scores[np.arange(len(p)), cls]
    max_conf = float(sc.max()) if len(sc) else 0.0
    m = sc >= conf
    if not m.any():
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64), np.zeros((0,), np.float32), max_conf, 0.0

    b = p[m, :4].copy()
    cx, cy, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    x1 = (cx - bw / 2 - pw) / r
    y1 = (cy - bh / 2 - ph) / r
    x2 = (cx + bw / 2 - pw) / r
    y2 = (cy + bh / 2 - ph) / r
    x1 = np.clip(x1, 0, w0); x2 = np.clip(x2, 0, w0)
    y1 = np.clip(y1, 0, h0); y2 = np.clip(y2, 0, h0)
    boxes = np.stack([x1, y1, x2, y2], 1).astype(np.float32)
    cs = cls[m]
    ss = sc[m]
    keep: List[int] = []
    for c in np.unique(cs):  # 逐类 NMS
        idx = np.where(cs == c)[0]
        k = nms(boxes[idx], ss[idx], iou_thr)
        keep.extend(idx[k].tolist())
    keep = np.array(sorted(keep), dtype=np.int64)
    return boxes[keep], cs[keep], ss[keep], max_conf, float(ss.mean())


def iou_mat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-9, aa[:, None] + bb[None, :] - inter)


def match(pred_b: np.ndarray, pred_c: np.ndarray, pred_s: np.ndarray,
          gt_b: np.ndarray, gt_c: np.ndarray, iou_thr: float) -> Tuple[int, int, int]:
    """贪心匹配，返回 (tp, fp, fn)"""
    if len(gt_b) == 0:
        return 0, len(pred_b), 0
    if len(pred_b) == 0:
        return 0, 0, len(gt_b)
    order = pred_s.argsort()[::-1]
    used = np.zeros(len(gt_b), bool)
    tp = fp = 0
    M = iou_mat(pred_b, gt_b)
    for i in order:
        cand = np.where((gt_c == pred_c[i]) & (~used) & (M[i] >= iou_thr))[0]
        if cand.size:
            j = cand[np.argmax(M[i, cand])]
            used[j] = True
            tp += 1
        else:
            fp += 1
    return tp, fp, int((~used).sum())


# --------------------------------------------------------------------------
# 量化
# --------------------------------------------------------------------------
class CalibReader:
    def __init__(self, files: List[str], input_name: str, size: int):
        self.files = files
        self.input_name = input_name
        self.size = size
        self.i = 0

    def get_next(self):
        if self.i >= len(self.files):
            return None
        f = self.files[self.i]
        self.i += 1
        x, *_ = letterbox(f, self.size)
        return {self.input_name: x}

    def rewind(self):
        self.i = 0


def quantize(model_in: str, model_out: str, calib: List[str], input_name: str,
             size: int, method: str, op_types: str = "conv",
             per_channel: bool = False, percentile: float = 99.99) -> None:
    args_percentile = percentile
    """
    op_types='conv' 只量化 Conv —— 与手册 5.2「每个 Conv 输出」对齐，且必须。
    若量化全图（'all'），检测头那个 Concat 会把框坐标(0..640)和类别分数(0..1)
    拉到同一个 scale，类别分数全部归零，模型直接瘫痪（2026-12-01 实测）。
    per_channel=True 在 ORT 1.32 下会把模型写到 opset 12，而 DQ 的 axis 属性
    在 opset 12 里不存在，加载即报错，故默认关闭。
    """
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    cm = {"minmax": CalibrationMethod.MinMax,
          "percentile": CalibrationMethod.Percentile,
          "entropy": CalibrationMethod.Entropy}[method]
    extra = {}
    if method == "percentile":
        extra = {"CalibPercentile": percentile}
    # 必须对称：否则 ORT 用 zero_point=-128 的非对称编码，
    # ==-128 数到的是"激活零点"而不是"溢出"（2026-12-01 实测虚高 8%）
    extra["ActivationSymmetric"] = True
    reader = CalibReader(calib, input_name, size)
    t0 = time.time()
    kwargs = dict(
        model_input=model_in,
        model_output=model_out,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=False,
        calibrate_method=cm,
        extra_options=extra,
    )
    if op_types == "conv":
        kwargs["op_types_to_quantize"] = ["Conv"]
    quantize_static(**kwargs)
    print("[quant] %s -> %s  (%.1fs, method=%s, n_calib=%d, ops=%s, per_channel=%s)"
          % (model_in, model_out, time.time() - t0, method, len(calib), op_types, per_channel))


def add_taps(qmodel: str, out_path: str) -> Tuple[List[str], int, int]:
    """把每个 QuantizeLinear 的 int8 输出暴露成 graph output

    返回 (taps, zero_point 为 0 的个数, 总个数)。后者要写进 summary.json，
    因为"是否对称"决定了 ==±127 数到的是溢出还是零点——这是结果可不可用的前提，
    不能只在屏幕上打印一次就过去了（2026-12-01 曾因此得出虚假的 8.35% 饱和率）。
    """
    m = onnx.load(qmodel)
    try:
        m = onnx.shape_inference.infer_shapes(m)
    except Exception as e:  # pragma: no cover
        print("[taps] shape_inference 失败，退化为按名称收集:", e)
    vi: Dict[str, object] = {}
    for coll in (m.graph.value_info, m.graph.output, m.graph.input):
        for v in coll:
            vi[v.name] = v

    existing = {o.name for o in m.graph.output}
    inits = {i.name: i for i in m.graph.initializer}
    taps: List[str] = []
    n_zp0 = n_zp = 0
    for node in m.graph.node:
        if node.op_type != "QuantizeLinear":
            continue
        name = node.output[0]
        if name in existing:
            continue
        v = vi.get(name)
        if v is None:
            continue
        tt = v.type.tensor_type
        shape = [d.dim_value for d in tt.shape.dim]
        if len(shape) != 4 or shape[2] * shape[3] < 16:
            continue
        # 校验对称性：zp 必须是 0，否则 ==±127 数的不是溢出
        zp = 0
        if len(node.input) > 2 and node.input[2] in inits:
            zp = int(onnx.numpy_helper.to_array(inits[node.input[2]]).ravel()[0])
        n_zp += 1
        n_zp0 += int(zp == 0)
        m.graph.output.append(
            helper.make_tensor_value_info(name, tt.elem_type, shape))
        existing.add(name)
        taps.append(name)
    onnx.save(m, out_path)
    print("[taps] 暴露 %d 个 int8 张量 -> %s" % (len(taps), out_path))
    print("[taps] 对称(zero_point=0) %d/%d" % (n_zp0, n_zp))
    if n_zp0 < n_zp:
        print("  !! 存在非对称张量，==-128 会是零点而非溢出，饱和率不可用")
    return taps, n_zp0, n_zp


# --------------------------------------------------------------------------
# AUC / ROC
# --------------------------------------------------------------------------
def auc_score(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC，带结处理"""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s), np.float64)
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def roc_points(y: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tps = np.cumsum(ys)
    fps = np.cumsum(1 - ys)
    P = max(1, int(y.sum()))
    N = max(1, int((1 - y).sum()))
    return fps / N, tps / P


def draw_roc(curves, path: str, W: int = 720, H: int = 560):
    """纯 PIL 画 ROC，不依赖 matplotlib"""
    img = Image.new("RGB", (W, H), (250, 250, 250))
    d = ImageDraw.Draw(img)
    L, T, R, B = 90, 50, W - 190, H - 80
    d.rectangle([L, T, R, B], outline=(60, 60, 60))
    for k in range(1, 5):
        d.line([L, T + (B - T) * k / 5, R, T + (B - T) * k / 5], fill=(225, 225, 225))
        d.line([L + (R - L) * k / 5, T, L + (R - L) * k / 5, B], fill=(225, 225, 225))
    d.line([L, B, R, T], fill=(170, 170, 170))
    colors = [(200, 40, 40), (40, 90, 190), (30, 140, 70), (150, 90, 10)]
    for idx, (label, fx, fy, aucv) in enumerate(curves):
        c = colors[idx % len(colors)]
        pts = [(L + (R - L) * float(a), B - (B - T) * float(b)) for a, b in zip(fx, fy)]
        if len(pts) > 1:
            d.line(pts, fill=c, width=3)
        y = T + 18 + idx * 26
        d.line([R + 16, y, R + 46, y], fill=c, width=3)
        d.text((R + 54, y - 6), "%s %.3f" % (label, aucv), fill=(30, 30, 30))
    d.text((L, B + 26), "FPR", fill=(30, 30, 30))
    d.text((L - 60, T - 32), "TPR", fill=(30, 30, 30))
    d.text((L, T - 32), "E3a  ROC  (COCO val2017 subset, INT8 QDQ)", fill=(30, 30, 30))
    img.save(path)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--imgdir", required=True)
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--calib-method", default="minmax",
                    choices=["minmax", "percentile", "entropy"])
    ap.add_argument("--op-types", default="conv", choices=["conv", "all"])
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--percentile", type=float, default=99.99)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=0, help="0=按模型固定输入")
    ap.add_argument("--skip-fp32", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.dirname(args.out.rstrip("/\\")) or ".", exist_ok=True)

    # ---- 输入形状 ----
    m0 = onnx.load(args.model)
    inp = m0.graph.input[0]
    iname = inp.name
    dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    fixed = dims[2] if len(dims) == 4 and dims[2] > 0 else 0
    size = args.size or fixed or 640
    if fixed and args.size and args.size != fixed:
        print("!! 模型输入固定 %d，忽略 --size %d" % (fixed, args.size))
        size = fixed
    print("[cfg] input=%s shape=%s 使用 size=%d" % (iname, dims, size))

    # ---- 测试集与校准集 ----
    with open(args.ann, "r", encoding="utf-8") as f:
        ann = json.load(f)
    # YOLO 输出 0..79，COCO category_id 是 1..90 且中间有空洞（12/26/29/30…），
    # 必须按 id 升序映射，直接用 index+1 会让 tp 恒为 0（2026-12-01 实测踩过）
    cat_ids = sorted(c["id"] for c in ann["categories"])
    if len(cat_ids) != 80:
        print("!! 类别数 %d != 80，映射可能不对" % len(cat_ids))
    gt_map: Dict[int, list] = {}
    for a in ann["annotations"]:
        if a.get("iscrowd", 0):
            continue
        gt_map.setdefault(a["image_id"], []).append(a)
    ids = sorted([i["id"] for i in ann["images"]
                  if i["id"] in gt_map
                  and os.path.exists(os.path.join(args.imgdir, "%012d.jpg" % i["id"]))])
    ids = ids[: args.limit]
    print("[cfg] 测试帧 %d，全部有 GT" % len(ids))

    calib = sorted([os.path.join(args.calib_dir, f) for f in os.listdir(args.calib_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))])[: args.n_calib]
    if len(calib) < 20:
        sys.exit("校准集不足 20 张：%s" % args.calib_dir)
    print("[cfg] 校准帧 %d（来自 train 分片，非 val）" % len(calib))

    # ---- 量化 + 插桩 ----
    qpath = os.path.join(args.out, "model_int8_%s_%s.onnx" % (args.op_types, args.calib_method))
    tpath = os.path.join(args.out, "model_int8_tap.onnx")
    if not os.path.exists(qpath):
        quantize(args.model, qpath, calib, iname, size, args.calib_method,
                 args.op_types, args.per_channel, args.percentile)
    taps, n_zp0, n_zp = add_taps(qpath, tpath)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(tpath, so, providers=["CPUExecutionProvider"])
    sess32 = None
    if not args.skip_fp32:
        sess32 = ort.InferenceSession(args.model, so, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    det_name = "output0"

    rows = []
    t0 = time.time()
    # 第 1 层 = 图里最靠前的 4D tap
    first_tap = taps[0] if taps else None
    layer_acc: Dict[str, List[float]] = {n: [0.0, 0.0] for n in taps}  # [饱和元素数, 元素总数]

    for k, iid in enumerate(ids):
        path = os.path.join(args.imgdir, "%012d.jpg" % iid)
        x, r, pw, ph, (w0, h0) = letterbox(path, size)
        feeds = {iname: x}
        outs = sess.run(None, feeds)
        tdict = dict(zip(out_names, outs))

        sats = []
        l1 = float("nan")
        for name in taps:
            a = tdict[name]
            tot = a.size
            if tot == 0:
                continue
            s = float(((a == 127).sum() + (a == -128).sum()) / tot)
            sats.append((name, s, tot))
            layer_acc[name][0] += s * tot
            layer_acc[name][1] += tot
        if sats:
            vals = [s for _, s, _ in sats]
            sat_mean = float(np.mean(vals))
            sat_max = float(np.max(vals))
            sat_wmean = float(np.sum([s * t for _, s, t in sats]) /
                              np.sum([t for _, _, t in sats]))
            n_over = int(sum(1 for v in vals if v > 1e-3))
            if first_tap:
                for nm, s, _ in sats:
                    if nm == first_tap:
                        l1 = s
                        break
        else:
            sat_mean = sat_max = sat_wmean = 0.0
            n_over = 0

        det = tdict[det_name]
        pb, pc, ps, maxc, meanc = decode(det, r, pw, ph, w0, h0, args.conf, args.nms)

        gts = gt_map.get(iid, [])
        gb = np.array([[a["bbox"][0], a["bbox"][1],
                        a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                       for a in gts], np.float32)
        gc = np.array([a["category_id"] for a in gts], np.int64)
        pc_id = np.array([cat_ids[c] for c in pc], np.int64) if len(pc) else pc
        tp, fp, fn = match(pb, pc_id, ps, gb, gc, args.iou)

        # 对照：FP32 同图
        agree = ""
        if sess32 is not None:
            o32 = sess32.run(None, feeds)[0]
            qb, qc, qs, _, _ = decode(o32, r, pw, ph, w0, h0, args.conf, args.nms)
            qc_id = np.array([cat_ids[c] for c in qc], np.int64) if len(qc) else qc
            t2, f2, n2 = match(qb, qc_id, qs, gb, gc, args.iou)
            agree = "%d/%d/%d" % (t2, f2, n2)

        rows.append(dict(
            file="%012d.jpg" % iid, n_gt=len(gts),
            sat_l1=l1, sat_mean=sat_mean, sat_wmean=sat_wmean, sat_max=sat_max,
            n_layers_over=n_over, n_taps=len(sats),
            n_boxes=len(pb), max_conf=maxc, mean_conf=meanc,
            tp=tp, fp=fp, fn=fn,
            miss_rate=(fn / len(gts) if len(gts) else 0.0),
            wrong_strict=int((fn > 0) or (fp > 0)),
            wrong_mid=int(((fn / len(gts) >= 0.3) if len(gts) else False) or fp >= 1),
            wrong_miss=int(fn / len(gts) > 0.5) if len(gts) else 0,
            wrong_anyfp=int(fp > 0),
            fp32_tp_fp_fn=agree,
        ))
        if (k + 1) % 50 == 0 or k == 0:
            el = time.time() - t0
            print("[run] %d/%d  %.1fs  (%.0f ms/帧)  sat=%.4f%%  wrong=%d"
                  % (k + 1, len(ids), el, 1000 * el / (k + 1),
                     sat_mean * 100, rows[-1]["wrong_strict"]))

    # ---- 落盘 ----
    csvp = os.path.join(args.out, "per_frame_coco.csv")
    with open(csvp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- 逐层 ----
    layer_rows = []
    for name in taps:
        sat, tot = layer_acc[name]
        layer_rows.append(dict(layer=name, sat_pct=round(100.0 * sat / max(1.0, tot), 6),
                               elems=int(tot)))
    with open(os.path.join(args.out, "per_layer.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["layer", "sat_pct", "elems"])
        w.writeheader()
        w.writerows(layer_rows)

    y_strict = np.array([r["wrong_strict"] for r in rows])
    y_mid = np.array([r["wrong_mid"] for r in rows])
    y_miss = np.array([r["wrong_miss"] for r in rows])
    y_fp = np.array([r["wrong_anyfp"] for r in rows])

    signals = {
        "饱和率(层均值)": np.array([r["sat_mean"] for r in rows]),
        "饱和率(第1层)": np.array([r["sat_l1"] for r in rows]),
        "饱和率(最大层)": np.array([r["sat_max"] for r in rows]),
        "1-最高置信度": 1.0 - np.array([r["max_conf"] for r in rows]),
        "框数(负)": -np.array([r["n_boxes"] for r in rows], float),
    }
    labels = {"严格(漏检或误检)": y_strict,
              "中等(漏检>=30%或有误检)": y_mid,
              "漏检过半": y_miss, "有误检": y_fp}

    table = {}
    for lname, y in labels.items():
        table[lname] = {}
        for sname, s in signals.items():
            a = auc_score(y, s)
            table[lname][sname] = {"auc": round(a, 4),
                                   "反向": bool(a == a and a < 0.5),
                                   "n_pos": int(y.sum())}

    # 框级召回/精确必须从 rows 汇总：循环里的 tp/fp/fn 每帧被覆盖，
    # 直接用会得到"最后一帧"的数，看起来很正常但完全错。
    tp_sum = int(sum(int(r["tp"]) for r in rows))
    fp_sum = int(sum(int(r["fp"]) for r in rows))
    fn_sum = int(sum(int(r["fn"]) for r in rows))

    summary = {
        "config": {
            "model": os.path.basename(args.model), "size": size,
            "calib_method": args.calib_method, "n_calib": len(calib),
            "n_test": len(ids), "iou": args.iou, "conf": args.conf,
            "nms": args.nms, "n_taps": len(taps),
        },
        "auc": table,
        "n_wrong_strict": int(y_strict.sum()),
        "n_wrong_mid": int(y_mid.sum()),
        "n_wrong_miss": int(y_miss.sum()),
        "n_wrong_anyfp": int(y_fp.sum()),
        "sat_mean_pct": round(float(np.mean(signals["饱和率(层均值)"])) * 100, 5),
        "sat_p99_pct": round(float(np.percentile(signals["饱和率(层均值)"], 99)) * 100, 5),
        # ---- 自查项：这三条不过，上面所有 AUC 都不能用 ----
        "zero_point_symmetric": bool(n_zp0 == n_zp),
        "n_zp_zero": int(n_zp0),
        "n_zp_total": int(n_zp),
        "recall_box": round(float(tp_sum / max(1, tp_sum + fn_sum)), 4),
        "precision_box": round(float(tp_sum / max(1, tp_sum + fp_sum)), 4),
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ROC 图（三个标签的主图用严格口径）
    curves = []
    for sname in ["饱和率(层均值)", "饱和率(第1层)", "1-最高置信度", "框数(负)"]:
        s = signals[sname]
        fx, fy = roc_points(y_strict, s)
        idx = np.linspace(0, len(fx) - 1, min(400, len(fx))).astype(int)
        curves.append((sname, fx[idx], fy[idx], table["严格(漏检或误检)"][sname]["auc"]))
    draw_roc(curves, os.path.join(args.out, "roc.png"))

    print("\n================ E3a 结果 ================")
    print("测试帧 %d / 校准帧 %d / 尺寸 %d / 标定 %s"
          % (len(ids), len(calib), size, args.calib_method))
    print("错帧数：严格 %d，中等 %d，漏检过半 %d，有误检 %d"
          % (y_strict.sum(), y_mid.sum(), y_miss.sum(), y_fp.sum()))
    print("\n%-22s %10s %10s %10s %10s" % ("信号", "严格", "中等", "漏检过半", "有误检"))
    for sname in signals:
        print("%-22s %10.4f %10.4f %10.4f %10.4f"
              % (sname,
                 table["严格(漏检或误检)"][sname]["auc"],
                 table["中等(漏检>=30%或有误检)"][sname]["auc"],
                 table["漏检过半"][sname]["auc"],
                 table["有误检"][sname]["auc"]))
    print("\n饱和率(层均值)：mean %.5f%%  p99 %.5f%%"
          % (summary["sat_mean_pct"], summary["sat_p99_pct"]))
    print("产出：%s" % csvp)
    print("      %s" % os.path.join(args.out, "summary.json"))
    print("      %s" % os.path.join(args.out, "roc.png"))


if __name__ == "__main__":
    main()
