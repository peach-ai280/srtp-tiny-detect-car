# -*- coding: utf-8 -*-
"""从 COCO 官方 CDN 拉取子集图片：val 用于测试，train 用于量化校准。

用法（先解压 instances_val2017.json，见 README）：
    python dl_coco.py --root D:/SRTP实验/coco --n-test 5000 --n-calib 200

为什么要写成这样（2026-12-01 踩过）：

train2017 的图片 id 不是连续的，`range(1, 118287)` 里约有 15% 是空洞。
第一版脚本直接按这个区间取 id，结果稳定地有 97/620 张 404 —— 不是网络问题，
是那些 id 根本不存在。且每次重跑失败的是同一批，因为区间没变。

现在的做法：
1. 失败不报错，继续往后取新 id，直到凑够目标张数；
2. 最终 id 列表写盘（test_ids.txt / calib_ids.txt），下次直接复用。
   **这一步是复现性的关键**：不固定 id，每次跑用的就是不同的图，
   同一份脚本会得出不同的 AUC。
"""
from __future__ import annotations

import argparse
import json
import os

import urllib.request
from concurrent.futures import ThreadPoolExecutor

VAL_URL = "http://images.cocodataset.org/val2017/%012d.jpg"
TRAIN_URL = "http://images.cocodataset.org/train2017/%012d.jpg"
MIN_BYTES = 2000


def grab(job) -> bool:
    url, path = job
    if os.path.exists(path) and os.path.getsize(path) > MIN_BYTES:
        return True
    for _ in range(3):
        try:
            urllib.request.urlretrieve(url, path)
            if os.path.getsize(path) > MIN_BYTES:
                return True
        except Exception:
            pass
    # 失败留下的残片要删掉，否则下次会被当成"已存在"
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass
    return False


def harvest(candidates, url_fmt, out_dir, need, workers, label):
    """从候选 id 里依次取，凑够 need 张为止。返回成功的 id 列表（保持升序）。"""
    got, idx, batch = [], 0, max(16, int(need * 0.6))
    while len(got) < need and idx < len(candidates):
        chunk = candidates[idx: idx + batch]
        idx += batch
        jobs = [(url_fmt % i, os.path.join(out_dir, "%012d.jpg" % i)) for i in chunk]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, ok in zip(chunk, ex.map(grab, jobs)):
                if ok:
                    got.append(i)
        print("  [%s] 已取 %d/%d（扫过 %d 个 id）" % (label, len(got), need, idx), flush=True)
        if idx >= len(candidates) and len(got) < need:
            raise SystemExit("[%s] 候选 id 用尽，仍缺 %d 张" % (label, need - len(got)))
    return sorted(got[:need])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="数据根目录，内部建 val2017/ calib_train/")
    ap.add_argument("--ann", default="", help="instances_val2017.json 路径")
    ap.add_argument("--n-test", type=int, default=800, help="测试集帧数")
    ap.add_argument("--n-calib", type=int, default=200, help="校准集帧数")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    ann_path = args.ann or os.path.join(args.root, "annotations", "instances_val2017.json")
    if not os.path.exists(ann_path):
        raise SystemExit("找不到标注文件：%s\n先解压 annotations_trainval2017.zip" % ann_path)

    val_dir = os.path.join(args.root, "val2017")
    calib_dir = os.path.join(args.root, "calib_train")
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(calib_dir, exist_ok=True)

    with open(ann_path, "r", encoding="utf-8") as f:
        ann = json.load(f)

    # ---- 测试集：只取有非 crowd 标注的图（没标注的图算不出对错，对 AUC 无用）----
    has_gt = {a["image_id"] for a in ann["annotations"] if not a.get("iscrowd", 0)}
    val_pool = sorted(i["id"] for i in ann["images"] if i["id"] in has_gt)

    test_list = os.path.join(args.root, "test_ids.txt")
    if os.path.exists(test_list):
        with open(test_list, "r", encoding="utf-8") as f:
            val_ids = [int(x) for x in f.read().split()][: args.n_test]
        print("[test] 复用已固定列表 %d 张" % len(val_ids))
        harvest(val_ids, VAL_URL, val_dir, len(val_ids), args.workers, "test")
    else:
        print("[test] 首次取图，目标 %d 张" % args.n_test)
        val_ids = harvest(val_pool, VAL_URL, val_dir, args.n_test, args.workers, "test")
        with open(test_list, "w", encoding="utf-8") as f:
            f.write("\n".join(str(i) for i in val_ids))
        print("[test] id 列表已固定 -> %s" % test_list)

    # ---- 校准集：从 train 取，与 val 的 id 空间显式排除，保证不相交 ----
    all_val = {i["id"] for i in ann["images"]}
    calib_pool = [i for i in range(1, 118288) if i not in all_val]

    calib_list = os.path.join(args.root, "calib_ids.txt")
    if os.path.exists(calib_list):
        with open(calib_list, "r", encoding="utf-8") as f:
            calib_ids = [int(x) for x in f.read().split()][: args.n_calib]
        print("[calib] 复用已固定列表 %d 张" % len(calib_ids))
        harvest(calib_ids, TRAIN_URL, calib_dir, len(calib_ids), args.workers, "calib")
    else:
        print("[calib] 首次取图，目标 %d 张（id 有空洞，会自动跳过 404）" % args.n_calib)
        calib_ids = harvest(calib_pool, TRAIN_URL, calib_dir, args.n_calib, args.workers, "calib")
        with open(calib_list, "w", encoding="utf-8") as f:
            f.write("\n".join(str(i) for i in calib_ids))
        print("[calib] id 列表已固定 -> %s" % calib_list)

    print("\n完成。测试 %d 张 / 校准 %d 张" % (len(val_ids), len(calib_ids)))
    print("两个 id 列表已写盘，**不要删**，删了下次就是另一批图，结果不可比。")


if __name__ == "__main__":
    main()
