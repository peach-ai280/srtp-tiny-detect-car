# quantize · 量化脚本

> **状态：E3a 已跑通（2026-12-01），M2 的完整位宽扫描未开始。** 里程碑 2（2027-02-19）的核心工作。
> 现有脚本：`exp_saturation.py`（11-30 预实验）、`audit_calib.py`（标定敏感性审计）、`exp_e3a.py`（E3a 正式流程）、`analyze_e3a.py`（对照信号与置信区间）。

---

## 要做什么

把浮点检测模型转成 INT8，并标定精度损失。

```
浮点模型 (.onnx / .h5)
   │  ① 校准集（从 train 抽，与测试集不相交）
   ▼
训练后量化 (PTQ)  →  scale / zero-point
   │  ② 导出
   ▼
INT8 模型 (.tflite / Cube.AI 可读格式)
   │  ③ 评估
   ▼
精度报告（浮点 vs INT8，按类别分解）
```

**关键选择：校准集从 train 抽，测试用 val，两者不许重叠。** 用 val 校准、又用 val 测试，才是真正的自欺——量化范围"见过"被测样本，测出来的精度和饱和率都虚高。

> ⚠ **2026-12-01 修正**：本节原文写的是"校准集必须是 val，不能是 train"，理由是"用 train 校准会让量化范围见过所有样本"。这个理由把**训练**和**标定**混为一谈了。正确做法与《实验总手册》5.2 一致：**校准从 train 抽 200 张，测试只用 val**。原文的错误已保留在 git 历史里。

---

## 配置文件（预想形态）

`configs/yolo_lc_192.yaml`：

```yaml
model:
  name: st_yolo_lc_v1
  input_size: 192
  classes: 3

quantize:
  scheme: int8_ptq          # 训练后量化，不做 QAT（时间不够）
  calibration:
    dataset: dataset/v1.0
    split: train            # ★ 与测试集必须不相交；用 val 标定又用 val 测试必自欺
    n_samples: 200          # 校准样本数，少了不稳、多了没必要
    method: percentile      # ★ 2026-12-01 实测：minmax 下饱和率信号无效（AUC 0.481）
                            #   percentile(99.9) 才有信号（0.610）。见 EXP-20261201-01
  per_channel: true         # 逐通道量化，精度更好
                            #   ⚠ 但 ORT 1.32 会把 per-channel 模型写到 opset 12，
                            #     DQ 的 axis 属性在该 opset 下不存在，加载即 InvalidGraph。
                            #     E3a 全程用 per-tensor 绕过，未验证 per-channel 的影响
  
eval:
  dataset: dataset/v1.0
  split: val
  metric: map50
  report_per_class: true
```

---

## 脚本清单（2026-12-01 实际状态）

| 脚本 | 干什么 | 输出 |
|---|---|---|
| `dl_coco.py` | 拉 COCO 子集（测试 val / 校准 train），固定 id 列表保证可复现 | `test_ids.txt`、`calib_ids.txt` |
| `exp_e3a.py` | **主流程**：量化 → 插桩 → 逐帧跑 → 冲突统计 → ROC/AUC | `per_frame_*.csv`、`per_layer.csv`、`summary.json`、`roc.png` |
| `analyze_e3a.py` | 补对照信号（亮度、像素越界率）并重算 AUC | `per_frame_plus.csv`、`auc_plus.json`、`roc_plus.png` |
| `exp_saturation.py` | 11-30 预实验：只看"过曝→饱和率"，不看检测对错 | `summary.json` |
| `audit_calib.py` | 标定敏感性审计：同一批图换标定方式，看饱和率怎么变 | `audit_calib.json` |

**`check_ops.py` 还没写**——如果要上板，得先知道 Cube.AI 支不支持模型里的算子。这件事越早越好。

---

## 从零复现 E3a（约 40 分钟，纯 CPU）

以下命令按顺序粘，路径换成你自己的。**全程不需要相机、板子、车，也不需要自家数据集。**

### 0. 环境

只要四个包，不要装深度学习框架：

```bash
python -m pip install numpy onnx onnxruntime pillow \
  -i https://pypi.org/simple --trusted-host pypi.org
```

实测通过的版本：numpy 2.5.5 / onnx 1.23.2 / **onnxruntime 1.32.0** / pillow 13.0.0，Python 3.13.12。
onnxruntime 版本敏感——量化 API 的参数在 1.3x 前后有变化，换版本可能报 TypeError。

### 1. 拿模型

```bash
mkdir -p ~/srtp_e3a/models && cd ~/srtp_e3a/models
curl -L -o yolov8n.onnx \
  https://huggingface.co/kshitijjjjjjjjjjjjjj/yolov8n-coco-onnx/resolve/main/yolov8n.onnx
```

应为 12.26 MB，输入 `images: float32[1,3,640,640]`，输出 `[1,84,8400]`。
用 `onnx.load()` 打印一下 input/output 形状，对不上就别往下走。

### 2. 拿 COCO 数据

```bash
cd ~/srtp_e3a && mkdir -p coco && cd coco
curl -o ann.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip   # 241 MB
python -c "import zipfile; zipfile.ZipFile('ann.zip').extract('annotations/instances_val2017.json','.')"
```

**只解压 val 标注**（20 MB）。train 标注 470 MB，E3a 用不上。

```bash
python <repo>/tools/quantize/dl_coco.py --root ~/srtp_e3a/coco --n-test 5000 --n-calib 200
```

首次会打印"跳过 404"，那是正常的——train2017 的 id 有空洞。
跑完会生成 `test_ids.txt` / `calib_ids.txt`，**这两个文件不要删**。删了下次取的是另一批图，AUC 就不可比了。

### 3. 跑

```bash
cd ~/srtp_e3a
python <repo>/tools/quantize/exp_e3a.py \
  --model models/yolov8n.onnx \
  --ann coco/annotations/instances_val2017.json \
  --imgdir coco/val2017 --calib-dir coco/calib_train \
  --limit 5000 --n-calib 200 \
  --calib-method percentile --percentile 99.9 \
  --out out_p999
```

500 帧约 3 分钟，5000 帧约 25 分钟。先跑 `--limit 40` 冒烟，确认 `classmax` 大于 0.5，再跑全量。

对照组把 `--calib-method percentile --percentile 99.9` 换成 `--calib-method minmax`，输出目录换一个。

### 4. 补对照信号

```bash
PYTHONPATH=<repo>/tools/quantize python <repo>/tools/quantize/analyze_e3a.py \
  --dir out_p999 --imgdir coco/val2017
```

它会给每帧补上"整图亮度""像素越界率"，重算 AUC 并画对照 ROC。

### 5. 自查（不做这一步等于白跑）

三个数必须过，否则结果不可信。前两条直接读 `summary.json`：

| 检查 | 字段 / 位置 | 期望 | 不满足说明什么 |
|---|---|---|---|
| 量化是否对称 | `zero_point_symmetric` | `true` | 成了非对称量化，`==-128` 数到的是零点不是溢出（曾虚高到 8.35%） |
| 框级召回 | `recall_box` | 0.35–0.55 | 接近 0 说明类别映射错了（YOLO 输出 0–79，COCO id 是 1–90 且有空洞） |
| 首帧类别分数 | 运行日志里的 `classmax` | > 0.5 | 检测头被量化坏了，输出类别分数全 0（全图量化时必现） |

再加上一条不属于脚本的：**`--limit` 跑的目标帧数和你以为的一致**。500 帧和 5000 帧的 AUC 能差 0.1，小样本的置信区间宽到能把两条判断线都包进去。

---


## 量化掉了多少

**必须按类别分解**，不只看总 mAP。

小目标、少见类别在量化后掉得最快。如果 total mAP 只掉 2 个点但 hand 类掉了 15 个点，那对手类误检的实验就没法做了——而 hand 恰好是我们专门用来测误检的类。

报告表格长这样：

| 类别 | 浮点 mAP | INT8 mAP | 损失 |
|---|---|---|---|
| material_box | | | |
| obstacle | | | |
| hand | | | |
| **总体** | | | |

**目标：总体损失 < 3 个点**（[验收标准](../../docs/03_技术方案/06_指标定义与验收口径.md)）。任一单类掉超过 8 个点，要在报告里单独说明。

---

## 常见坑（先记着，省得到时候现查）

1. **校准样本太少**（< 50）→ 量化范围估不准，精度随机波动。
2. **校准集与测试集分布不一致** → 板上一跑就崩。校准集要覆盖逆光、模糊这些困难样本。
3. **输入预处理对齐**：训练时是 `(x-127.5)/127.5`，部署时忘了减均值 → 结果全是垃圾，而且看起来像"模型坏了"。
4. **后处理没改定点**：NMS 里还在用 `float`，在 F103 上会慢十倍（H743 有 FPU 好一些，但没必要）。
5. **量化前后标签顺序变化**：有些工具会重排类别，务必用同一张图对比前后框的位置和类别。
