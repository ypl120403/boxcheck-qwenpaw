# 两路同图复核：打开原图，定位差异

用已经验过的 BoxCheck 输入 JSON（COCO/YOLO 导入时的 `--payload-out`）和完整路名。
以下用仓库合成示例，**不会读图片**：

```text
python -X utf8 boxcheck_visual_review.py examples/demo.json --image-id 03-rule-shift --before A-baseline --after B-control > compare.html
```

PowerShell 旧版请用 cmd.exe 或 UTF-8 重定向，以免修改报告编码。生成成功后用浏览器打开。
有用户确认的原图时，加 `--photo 路径`。必须是本地 PNG/JPEG、不超过 5 MiB、像素尺寸与
案例一致且 EXIF 朝向正常。不搜索路径，没有照片则只画坐标示意；尺寸相同不代表是同一张图，
仍需按图片编号确认。嵌入照片后的 HTML 包含此图，不要随意分享。内容是用于本地查看的静态
HTML，不访问网络。

并排显示两路的标注及预测，按同一真值 ID 列出原来漏掉后来检出的框与新增漏检。
误报按各模型各列，不凭相同预测编号追踪。源图、预测或 GT 未知不补猜；如果逐框明细截断，
报告报错，不把缺失明细写成漏检。Windows 的 Edge 与 Chrome 已用同一张真实 JPEG 检查底图显示、逐框定位、两路对调以及错尺寸和缺标注的拒绝路径。这是本机复核入口，不是聊天插件。

## 在浏览器里导入原始格式

在解压后的项目目录运行（需要 Python 3.10+）：

```text
mkdir review-scratch
python -X utf8 boxcheck_review_ui.py --scratch review-scratch
```

选择自己有权限的专用临时目录；如目录已存在可跳过第一行。复制终端打印的本机地址，在 Edge 或 Chrome 打开；该地址只给自己使用，不要转发。服务只监听本机，停止时按 Ctrl+C。

1. 选择已有案例 JSON，或原始 COCO 标注与两路预测，或 YOLO 图像清单、人工标注目录和两路预测目录。
2. 填完整图像 ID 和两路名称，选择对应的本地 PNG/JPEG 及来源类型。若选的是测试标定图，请勿标作原始照片。
3. 打开报告后点击漏检变化列表的框号定位；对调前后两路，新增与修复应随之反转。尺寸不符、缺标注时不会生成可当成成功的新报告。
