# 直接导入 COCO 的目标检测框（预览）

支持 **原生 COCO 人工标注 JSON**（`images`、`categories`、`annotations`）与同一数据集上
的 **检测结果 JSON 数组**。不需要图片文件、权重或 Python 第三方包。坐标是原图像素
`[x, y, width, height]`；每条预测需要 `image_id`、`category_id`、`bbox`、`score`。
[COCO 的评估文档](https://cocodataset.org/dataset/detection-eval.htm)描述的 COCO AP/mAP
不等于这里的固定阈值逐框诊断。

以下命令可在仓库目录运行，示例均为合成：

```text
python -X utf8 boxcheck_import_coco.py --gt examples/coco-native/annotations.json --result A examples/coco-native/path-a.json --result B examples/coco-native/path-b.json --payload-out coco-input.json
python -X utf8 run_demo.py --input coco-input.json --out coco-report
```

第一条命令直接输出审计 JSON；`--payload-out` 可选，且不覆盖已存在文件。
第二条命令是**已有离线几何报告**，打开 `coco-report/report.html` 查看；它绘制输入坐标，
**不会自动读取或叠加原始照片**。图片 ID 用 COCO 的整数转成字符串，标注框 ID 是
`gt:<原始 annotation ID>`，预测框 ID 是 `pred:00001` 这类原结果数组行号（每路独立）。
类别按声明的实际整数 ID 取名，不按列表位置猜，包括不连续的编号。

- 缺失、空白或错误 JSON **不是空预测**，明确的 `[]` 才表示提交的结果中没有预测框；
  不能只凭结果文件证明检测器把每张图都跑完。没有 `annotations` 或写成 `null` 不能算漏检；
  真值明确为空时才能用 `annotations: []`。
- 发现未知/重复 ID、重复类别名、异常尺寸、未声明类别、越界框、缺失置信度、`iscrowd` /
  `ignore` 标记或输入超限时直接报错，不悄悄删掉对应框。不要为了通过检查自行抹掉忽略标记。
- 所有 JSON 合计不超过 16 MiB，最多 2,000 张图、5,000 条标注、8 条路、每路 5,000 条预测、
  所有路合计 10,000 条预测，并遵循原匹配引擎的候选匹配上限。不宣称支持整套 COCO val2017。
  特别是预测框、图号、类别在另一份数据中恰好能对上时，工具不能证明两份文件来自同一数据集。
- 默认 IoU 阈值 .50、置信度阈值 .25。可用 `--iou-threshold` 和 `--confidence-threshold` 明确改值。
  只支持普通 2D 水平框，不做 COCO 官方评估、分割或旋转框。
