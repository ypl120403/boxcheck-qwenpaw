# BoxCheck：用 COCO8 真实图片复现两种检测路径

这是功能复验，不是模型排名。仓库不包含原图、标注数据、模型权重、逐框预测、生成报告或任何私有材料。

## 公开数据实测摘要

云端 CPU；Ultralytics 8.4.247、PyTorch 2.9.1+cpu、torchvision 0.24.1+cpu、同一份官方 YOLO26n 权重；全部 4 张 COCO8 验证图片、17 项标注。推理设置 `imgsz=640`、置信度 0.25、`max_det=100`。仅传统 NMS 使用其内部 IoU 阈值 0.70；BoxCheck 对两路均使用匹配 IoU 阈值 0.50。核对了 `nms` 参数及运行时 `backend.end2end`。

| 路径 | 正确框 TP | 误报 FP | 漏检 FN | 误报分解 |
| --- | ---: | ---: | ---: | --- |
| O2O / 不使用 NMS | 11 | 2 | 6 | 1 个重复、1 个定位不足 |
| O2M / 使用 NMS | 10 | 3 | 7 | 2 个定位不足、1 个背景误报 |

两个匹配规则在本批次的总数恰相同；规则差异仍用合成样例演示。报告可逐框查看诊断，使用原图坐标绘图但不嵌入照片。本轮不能推广为「哪条路径更强」，这些数字也不是官方 COCO AP/mAP。

## 从头复跑模型（可选，主动联网下载）

用独立 Python 3.12 环境，按平台通过 [PyTorch 官方指引](https://pytorch.org/get-started/locally/)选择 CPU 版 PyTorch 2.9.1 和 torchvision 0.24.1，再安装 `ultralytics==8.4.247`。无 API 密钥，不训练，也不会上传输入。以下示例中缓存和报告均生成到本地，勿提交这些目录：

```text
python -X utf8 fetch_public_inputs.py --out public-inputs
python -X utf8 public_bridge.py --weights public-inputs/yolo26n.pt --dataset public-inputs/coco8.zip --output local-coco8
```

脚本固定 [官方 YOLO26n 权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt)与 [官方 COCO8 分包](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip)，下载后校验 SHA-256。已有文件也校验，不覆盖不同内容。若目标文件系统不支持硬链接，可直接从这两个官方链接保存对应文件，推理脚本也会在使用前校验摘要。图片只在临时目录供模型使用，生成物保留在 `local-coco8/`。可打开 `local-coco8/coco8-report.html`；`inference-evidence.json` 记录实际设置、路径、版本和输入摘要。跨设备推理的浮点结果可能不同。

## 用已有推理结果复算（不联网、不运行模型）

拿到上一步生成的 `coco8-input.json`，即可在普通 Python 3.10+ 下重新计算并绘制报告：

```text
python -X utf8 run_demo.py --input local-coco8/coco8-input.json --out recalc
python -X utf8 -m unittest discover -s checks -v
```

在已有 QwenPaw 2.3.1 环境中，也可使用实际的 PluginTestHost 核对插件输出与离线计算一致（不调用 LLM）：

```text
python -X utf8 verify_public_host.py local-coco8/coco8-input.json plugin
```

不声称已经验证聊天模型自动选用工具。参考：[YOLO 两种路径说明](https://docs.ultralytics.com/guides/end2end-detection/)、[COCO8 数据及许可说明](https://docs.ultralytics.com/datasets/detect/coco8/)。
