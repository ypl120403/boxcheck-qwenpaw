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

## 云端实测范围

使用隔离的 QwenPaw 2.3.1 Console 和 CPU 上的本地 Qwen3-0.6B：
一冷四热用同一个不点名工具的中文问题，工具回执匹配、最终两路计数正确 **5/5**。
完整答复中位 **57.2 秒**，最慢（冷启动）**62.6 秒**，60 秒门槛只通过 **4/5**。
一轮实际跟读的独立卡在请求后 **26.2 秒**生成文件，早于该轮最终答复约 **32.3 秒**；
这是文件生成时间，不代表浏览器首屏。原生网页显示和本预览版 Windows 真对话未验收。
公示的是汇总结果；真实逐框输入、原图、权重、回执/日志及私有验收包不在此分支。
