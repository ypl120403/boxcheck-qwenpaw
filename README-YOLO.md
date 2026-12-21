# 用自己的 YOLO 检测结果做离线框检

**不用手拼框坐标 JSON，不用联网，不运行模型。** 输入是一个小的图像清单、真值 TXT 目录、一个或多个预测 TXT 目录。需要 Python 3.10+，不安装第三方依赖。当前只支持目标检测框，不读取图片、不解析训练配置或模型权重，也不支持分割、姿态、旋转框或跟踪导出。

## 先跑两张合成图

在仓库目录运行（PowerShell、CMD、macOS/Linux 均可写在一整行）：

```text
python -X utf8 boxcheck_import_yolo.py --manifest examples/yolo/images.json --gt examples/yolo/truth --result A examples/yolo/A --result B examples/yolo/B --payload-out yolo-input.json
```

命令行显示完整 JSON 诊断。默认 IoU 0.50、置信度阈值 0.25（等于阈值也纳入），无须登录。两套匹配规则下，A = **1 TP / 1 FP / 1 FN**，B = **1 TP / 0 FP / 1 FN**。A 的第二个框是重复；B 的一个 0.20 分框被过滤。第 02 张图为已确认无真值、无预测的负样本，三个 `02.txt` 均是空文件。

想看网页报告：

```text
python -X utf8 run_demo.py --input yolo-input.json --out yolo-report
```

打开 `yolo-report/report.html`。`--payload-out` 可省略。如果使用，指定一个尚不存在的文件名；导入器不会覆盖原文件。输入有错时返回状态码 2，在标准错误指出文件和对应行（如果可用），不会生成新的报告数据。

## 换成真实数据

1. 创建 UTF-8 图片清单。宽高是**恢复坐标所用的原图宽高**（不是统一推理输入尺寸）。清单不需要图片路径也不包含图片内容。类别数组按模型和人工标签共享的零基编号排序，需与所有预测分支、人工标注一致；工具无法只凭一串数字推断错位的类别表。

   ```json
   {
     "classes": ["cat", "dog"],
     "images": [
       {"id": "a", "width": 640, "height": 480},
       {"id": "b", "width": 1280, "height": 720, "label_file": "scene2/0007.txt"}
     ]
   }
   ```

   例中每个输入目录都需要 `a.txt` 和 `scene2/0007.txt`。默认标签路径为 `id + ".txt"`；子目录用 `/`，不可指向根目录之外。仅评估清单明确列出的图像；其他 TXT 不会纳入。

2. 真值每行五列：`class_id center_x center_y width height`。预测每行六列：`class_id center_x center_y width height confidence`。位置和宽高按同一原图归一化，范围 [0,1]，宽高必须大于零，框不能越出图像；置信度 [0,1]。输入末列必须确实是**置信度**而不是 track ID；某些编号的数值虽落在合法区间，工具无法仅据文本区分。请只用检测而非跟踪导出。用 Ultralytics 推理时设置 `save_txt=True save_conf=True`，每次使用独立输出目录，以免追加历史预测；若需要审计更低的置信阈值，推理导出就要保留那些候选框，导入器不能找回已被模型丢弃的框。官方资料：[检测数据格式](https://docs.ultralytics.com/datasets/detect/) · [预测参数](https://docs.ultralytics.com/modes/predict/#inference-arguments) · [save_txt](https://docs.ultralytics.com/reference/engine/results/#ultralytics.engine.results.Results.save_txt)。

3. **空 TXT ≠ 缺 TXT。** 每张图在真值及每组预测目录中都要有对应文件：仅当你确定该图已标完或已推理、且确实无框时，保留空 TXT。Ultralytics 的训练标签约定允许无目标的图不提供 TXT，部分推理导出也会省略无框的文件；请按实际标注/推理覆盖记录补齐已经确认的空文件。不要把不确定、没标注、没跑完或文件名对不上的情况批量当成空结果。没有真值的图片，不能用来证明漏检。

4. 用 `--result NAME DIR` 增加预测组。阈值可用 `--iou 0.50 --conf 0.25` 调整。离线边界为 16 MiB 输入文本总量、2,000 张图、最多 8 组预测、真值或每组预测最多 5,000 条、总预测 10,000 条，以及核心的 50 万同图候选对上限。报告是固定阈值诊断，不是 COCO AP/mAP 或额外的模型评测。明显越界或不符合导出舍入规则的框会被拒绝；请先核对坐标还原。

   **贴边框的保存精度：** 已验证 Ultralytics 8.4.247 的 `Results.save_txt` 用六位有效数字，极少数物理贴边框会被舍入到边界之外。导入器仅在坐标符合该精度、边缘偏差不超过中心与框长舍入误差之和（且归一化偏差不超过 0.000001）时裁到图边，并在标准错误记录修正框数、边数与前五条来源。用 `--strict-edges` 可关闭此兼容行为。审计以导出后能读到的坐标和分数为准，舍入本身不可逆，临近 IoU 或置信度门槛时可能与更高精度结果不同。

## QwenPaw 边界

这个 TXT 入口是离线命令，不给聊天工具开放任何文件路径。若使用现有 QwenPaw 插件，可将 `--payload-out` 产生且确实允许分享的规范 JSON 作为既有 `boxcheck_audit` 的结构化 `payload`，仍受插件更小的限制（32 张图、256 个真值、最多 4 组且每组 256 条预测）。本地审核报告即可不上传任何图片或标签。

## 测试

```text
python -X utf8 -m unittest discover -s checks -p test_yolo_import.py -v
```
