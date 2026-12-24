# 在你自己的 QwenPaw 中运行（可选）

如果只想看框检的结果，先运行离线演示，不需要安装 QwenPaw，也不需要任何模型或密钥。下文是 QwenPaw 2.3.1 的插件路线。

1. 在装有 QwenPaw 的 Python 3.11–3.13 环境中，打开解压后的项目目录；如需建立独立环境，建议使用 Python 3.12 自建虚拟环境，向其中安装官方版本 `python -m pip install qwenpaw==2.3.1`（需联网）。
2. 下载独立 [ZIP](dist/BoxCheck-v0.3.1.zip) 或运行 `python -B build_contest_plugin.py boxcheck-plugin.zip` 构建，然后解包。对解包目录运行静态检查 `python -m qwenpaw.plugins.check <解包目录>`。完整宿主环境可运行此命令的 `--runtime` 选项检查加载和清理；`python verify_qwenpaw.py <解包目录>` 则实际调用官方测试宿主的工具入口。后一项的预期为 1 个正确框、1 个假阳性（同一对象的重复框）、0 个漏检。
3. 确认后可自行安装：`qwenpaw plugin install <解包目录>`，使用 `qwenpaw plugin list` 查看。App 停止时离线安装将在下次启动加载；按本机权限策略启用插件。卸载用 `qwenpaw plugin uninstall boxcheck-audit`。
4. 工具名 `boxcheck_audit`，唯一参数是对象 `payload`，直接传一个示例 JSON 的内容而不是磁盘路径。插件不打开用户文件、不下载模型、不训练；请勿贴论文数据给云模型。可先用合成示例测试。若用对话模型调度，另行配置提供商，其账单与离线核心无关。
5. 同一次工具调用上限：32 张图、256 个标注框、4 组预测且每组最多 256 框、序列化 JSON 最多 20 万 ASCII 字符。大样本改用离线 CLI，每批结果不可直接平均当全局指标。工具给出固定阈值诊断，不代替 COCO AP，也不能在没有人工真值时确定漏检。

发布与 SDK 文档：[QwenPaw 2.3.1](https://pypi.org/project/qwenpaw/2.3.1/)；[QwenPaw 插件文档](https://github.com/agentscope-ai/QwenPaw/blob/main/website/public/docs/plugins.en.md)。

## v0.3.1 安装说明

下载 [v0.3.1 独立包](dist/BoxCheck-v0.3.1.zip)，或使用 `python -B build_contest_plugin.py boxcheck-plugin.zip` 构建包含界面与合成案例的独立包。将 ZIP 安全解包到短路径的普通目录，确认顶层存在 plugin.json，再执行 `qwenpaw plugin install <解包目录>`；本地 CLI 不直接接收 ZIP 文件路径。市场一键安装仍需独立验证。若 Windows 宿主依赖锁路径达到长度限制，优先缩短宿主数据目录，不修改系统全局设置。
