# 《框检》云端证据卡预览

本分支只交付可单独运行的证据卡。它读取操作者显式提供的单次 Console 格式 SSE
和同一份已选定的案例数据。等到对应工具调用完成且数据摘要、阈值和统计都对得上，
就输出 HTML：计数、图号、框号、误报原因由程序复算，不等模型总结。
不修改正式 Console 页面，不安装插件，不发送模型请求，也不读取登录信息。

## 直接运行

Python 3.10+，标准库，无需安装依赖、模型、密钥。下面两个样例文件是**手工构造的合成数据和模拟回执**，不是云端真实日志。

```text
python -X utf8 boxcheck_card.py --case examples/preview/synthetic-case.json --sse examples/preview/synthetic-console.sse --stop-at-result --out preview-output/card.html
python -X utf8 boxcheck_card.py --glossary --out preview-output/glossary.html
python -X utf8 -m unittest discover -s checks -v
```

打开 `preview-output/card.html`。合成 A 期望 TP/FP/FN = **2/1/0**（`a-dup` 重复），
合成 B = **1/1/1**（`b-low` 的 IoU 是 **0.49**，低于 **0.50**）。
报告内方框按原尺寸坐标绘制，合成演示没有原始照片。没有人工标注不判断漏检；
标注为 `[]` 代表确认过的空场景；缺数据或坏坐标直接拒绝，不造结果。

如果已经在独立环境主动采集了与该输入匹配的一份 SSE 文件，可加入 `--follow`
跟读文件，报告可在最后答复前落地。此模式不自动采集账号历史，不替你启动原生
QwenPaw，不需要服务器凭证。是否为真实会话取决于提供的事件来源；公开合成夹具
带显眼的合成标识。请只使用自己有权处理的输入；不要提交私有数据、原图或输出日志。

## 先检查你的数据（不运行模型）

```text
python -X utf8 boxcheck_preflight.py --case examples/preview/synthetic-case.json --out preview-output/preflight.html
```

用自己的 BoxCheck 输入时只需更换 `--case`。打开生成的 HTML：缺图片记录、缺人工标注、
缺预测组或坐标不合规时会告诉你该补哪里，不显示任何指标。明确提供 `ground_truth: []`
时可通过，但会提醒确认这批图真的没有目标；已有预测组的 `predictions: []` 是有效空预测。
预检不会确认人工标注实际正确。输入不合规也会生成 HTML 并以状态码 2 退出。
加 `--json` 可在本地脚本获取相同判断。这一步不会编辑输入或发送数据。

## 核对一轮对话的结果与耗时（离线）

```text
python -X utf8 boxcheck_chat_check.py --case examples/preview/synthetic-case.json --sse examples/preview/synthetic-chat.sse --timing examples/preview/synthetic-chat-timing.jsonl --out preview-output/chat-check.json
```

**公开示例全为合成数据，3 秒是模拟时间，不是模型测速。** 在你自己有权处理的独立测试环境中，
可以换成同一轮实际采录的 SSE、关联时间和对应输入。程序核对工具调用 ID、数据摘要、阈值、
计数和最终答复里的两路数值；必须等完整答复，不能拿工具返回时间替代端到端耗时。
同一记录的时间可以缺省，缺时显示未测，不算通过。只有结构和时序符合预设，
`machine_pass` 才为真，但这**不等于发版**；工具输出不会请求模型、账号或网络。

- 最终回答请按路径名或 O2O／O2M 分开给出 TP／FP／FN（或明确顺序的三数）。如果格式
  不足以稳定确认，报告需要复核，而不从任意数字猜答案。
- `--expect no-tool` 可检查概念问答是否误调用《框检》或编造案例统计；术语是否解释正确
  仍需复核。
- 只问具体框用 `--answer frames --expect-frame 原样编号`；同时问数字与框用 `--answer both`，
  可以重复提供 `--expect-frame`。程序不会强求题目没问的内容；框 ID 出现不证明原因正确。
- 语义解释、真实来源和浏览器显示需单独验收；不会把导入的日志自称真实。
  请不要把自己的真实回执、底层记录或图片提交到 GitHub。

## 云端实测范围

使用隔离的 QwenPaw 2.3.1 Console 和 CPU 上的本地 Qwen3-0.6B：
一冷四热用同一个不点名工具的中文问题，工具回执匹配、最终两路计数正确 **5/5**。
完整答复中位 **57.2 秒**，最慢（冷启动）**62.6 秒**，60 秒门槛只通过 **4/5**。
一轮实际跟读的独立卡在请求后 **26.2 秒**生成文件，早于该轮最终答复约 **32.3 秒**；
这是文件生成时间，不代表浏览器首屏。原生网页显示和本预览版 Windows 真对话未验收。
公示的是汇总结果；真实逐框输入、原图、权重、回执/日志及私有验收包不在此分支。

## 按证据查两路结果或具体框（独立离线入口）

用确定性的程序直接查，不把聊天模型的回答当数据。示例只用仓库内的合成几何数据：

```text
python -X utf8 boxcheck_evidence.py examples/demo.json examples/preview/evidence-compare.json
python -X utf8 boxcheck_evidence.py examples/demo.json examples/preview/evidence-frames.json
```

默认输出 JSON。加 `--format html` 可输出可离线打开的表格；例如在 cmd.exe（Windows）
或 Bash 中，把上述第二条命令末尾改为 `--format html > evidence.html`，成功后再打开文件。
比较请求必须确认完整路名及匹配规则；逐框请求必须确认路名、图片编号和预测框编号。
查错路、错图、错框、置信度过滤、缺人工标注或明细达到上限时，明确拒绝并以状态码 2
退出，不填猜测或部分结果。已确认没有目标的图可使用空人工标注列表。
“占用者”来自同一幅图、同一条路、同一规则下真实成功匹配的另一预测框。
输入阈值和案例摘要随结果一起输出，而不是从对话推断。
这不是 QwenPaw 的原生按钮，也没有让任意自然语言自动调用工具；原有聊天验收器仍单独核对对话。
证据组织参考 [FiftyOne 按图及对象保存匹配 ID 与 IoU 的文档](https://docs.voxel51.com/user_guide/evaluation/detections.html)；没有引入其代码或依赖。


## 直接导入原生 COCO 框文件（预览）

[查看 COCO 标注和检测结果的离线导入说明](README-COCO-IMPORT.md)。输入通过校验后即可
输出审计 JSON，并可生成已有的坐标复核报告；不需要人工拼成 BoxCheck JSON。纯本地，
不读取图片，不修改 QwenPaw 宿主，不等同 COCO 官方 AP/mAP。

## 直接导入 YOLO TXT（预览）

[查看图像清单、真值和预测 TXT 的离线导入说明](README-YOLO.md)。不再手工转每个
框的位置或拼完整 JSON；仍需确认类别顺序、图像尺寸和预测置信度。空文件与缺失文件
分别处理。现有坐标复核报告可以读生成的规范 JSON，尚不等于原图交互复核。
