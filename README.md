# 框检 BoxCheck · v0.3.1

导入人工标注和两路已有的目标检测预测，在同一张图上查明哪些框漏了、重复了、匹配到了哪个目标。它不训练或运行检测器。先看[两路同图复核](README-VISUAL-REVIEW.md)，原始输入格式见 [COCO](README-COCO-IMPORT.md) 和 [YOLO](README-YOLO.md)。

## 30 秒一键体验

下载安装 [独立插件 ZIP](dist/BoxCheck-v0.3.1.zip)（[SHA-256](dist/SHA256SUMS.txt)）。先解压到短路径目录，再用 QwenPaw 2.3.1 执行 `qwenpaw plugin install <解包目录>`。在本地对话中说“打开框检内置示例 01”，或点击工作台顶部 01、02、03 快捷按钮。无需准备文件，内置原创合成样例分别覆盖蓝方块漏检/重复、Rule-Flip 平局变为 B 胜、缺文件和错尺寸拒算。

插件与软件版本统一为 v0.3.1；[插件使用说明](plugin/README.md)、[MIT LICENSE](LICENSE)及[第三方许可说明](NOTICE.txt)随包提供。此前版本的许可保持原样。插件市场上架与比赛提交不属于此 GitHub 版本发布，市场安装仍需另行验证。此前的[独立证据卡预览](README-CLOUD-PREVIEW.md)仍可单独复跑。

## 既有离线版 v0.1.2
拿到目标检测结果后，哪一个框漏了、哪一个数了两次、换个匹配规则又为什么变了？这里逐图展示答案。离线示例用的是原创合成几何数据，没有上传照片、论文数据、模型或 API 密钥。

**v0.1.2：** 增加 [COCO8 两条真实推理路径的复现方法与实验摘要](README-COCO8.md)。离线计算核心及 QwenPaw 插件未改变；默认演示仍是合成数据。

## 第一次打开：看结果和重新计算是两件事
1. 将仓库克隆到可写目录，或在 GitHub 选择 **Code → Download ZIP** 后解压。
2. **看示例：** 双击 `START-WINDOWS.cmd` 自动打开本机浏览器工作台，点「更多合成示例」可体验历史示例，也可直接点击顶部 01/02/03 快捷入口。不用照片或输入 ID。历史示例第一张图是 01-miss，A→B 仅修复 g1，对调后仅新增 g1。
3. **查自己的数据：** 点「导入我的数据」，选择输入格式、文件，再点「读取并检查输入」。旧版离线总报告仍可运行 `START-WINDOWS.cmd --legacy`，生成 `reports/report.html` 和 `audit.json`。
4. 在解压目录打开终端也可运行：
   ```
   python -X utf8 run_demo.py
   python -X utf8 -m unittest discover -s checks -v
   ```
   macOS/Linux 可将 python 换成 python3。请解压到有写权限的位置。

### 这组演示怎么读？
3 张合成图；4 个标注（GT），两组人工编排的预测，不是实测模型排名。TP=正确找到，FP=多报，FN=漏掉。阈值见报告页头。

| 数据 | 类别优先 TP / FP / FN | 不看类别先配对，再核对类别 TP / FP / FN |
| --- | --- | --- |
| A-baseline | 3 / 2 / 1 | 1 / 4 / 3 |
| B-control | 4 / 0 / 0 | 4 / 0 / 0 |

- **01-miss：** 预测落在目标外，因此既有一个漏检，也有一个背景误报。
- **02-duplicate：** 两个预测框抢同一个正确目标；第二个是重复预测，不能多计一次正确。
- **03-rule-shift：** 两个不同类别目标重叠，同一组预测在类别优先和先按几何位置配对两种口径下结论不同。类别错误的匹配不会被计算为正确；差异不是模型「变强/变弱」。
- **坐标错误负例：** `python -X utf8 run_demo.py --input examples/invalid-format.json --out bad-run` 应报错退出（状态码 2），不会为错误输入生成新报告。若已有旧报告，不代表本次成功。不一致却仍落在有效范围内的坐标无法总靠数值判断，必须核对来源。

## 用自己的数据
复制 `examples/demo.json` 改：`images` 填图 ID/宽/高；`ground_truth` 填人工标注；`runs` 放一或多组对应图像的检测结果。GT/预测需稳定的 ID、同一类标签和图像 ID，预测另需 score。遵照样例显式指定每组坐标格式：
- `coco_xywh`：按像素给左上角 x,y 和宽高；不是整份 COCO annotations 文件。
- `yolo_cxcywh`：中心 x,y 和宽高均相对当前原图尺寸归一化；不是直接输入 .txt、.pt 或图片。
- 可设 `confidence_threshold`、`iou_threshold`；调整后放入不同输出目录对照：
  `python -X utf8 run_demo.py --input my-data.json --out my-reports`
- 不包含从图片推理、训练、自动纠正标注或完整 COCO AP/mAP 计算；检测器产出的框须已知坐标格式及预处理的还原方式。没有人工真值时不能据此证明漏检。本地核心报告可独立复算，开源比赛演示/提交并未自动执行。

## 可选：接入 QwenPaw
`plugin/` 是插件源代码目录；使用上方独立 ZIP 或运行 `python -B build_contest_plugin.py boxcheck-plugin.zip` 构建完整插件（含 manifest、入口、界面、合成样例及同源计算核心）。普通离线预览完全不需要 QwenPaw。插件的工具名是 `boxcheck_audit`，调用参数为 `{"payload": <与 demo.json 相同的 JSON 对象>}`，不要传文件路径。输出是结构化证据；聊天模型只负责调用及解释，不负责计算或编造指标。可询问：“分别数出 A、B 两种匹配规则下的正确、多报和漏检数，列出一组改变结论的 GT/预测框 ID。”使用远端聊天模型前，应先确认数据是否可对外发送。插件内置守限：最多 32 张图、256 条 GT、4 组预测（每组至多 256 条）；更大的输入应拆分，并保持每一张图的全部候选在同一批。安装/启用另由用户决定。

插件详细操作见 [README-PLUGIN.md](README-PLUGIN.md)。已在 QwenPaw 2.3.1 真实宿主验证安装、手动/快捷工作台及原生证据问答；模型输出仍需对照确定性工具回执，不能保证所有模型或问题均无幻觉。源码、原创合成样例与测试在此仓库，真实数据和生成的私有报告不提交。
