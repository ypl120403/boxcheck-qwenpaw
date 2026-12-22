"""Check an explicitly selected BoxCheck JSON and write a local readiness report."""
import argparse
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

from boxcheck_card import CASE_LIMIT, CaseError, page, prepare_case
from yolo_audit import AuditInputError

_BOX_FIELD = re.compile(
    r"(?:ground_truth\[[0-9]+\]|runs\[[0-9]+\]\.predictions\[[0-9]+\])\.bbox(?:\[[0-3]\])?"
)


def issue(code,title,detail,level="error"):
    return {"code":code,"title":title,"message":detail,"level":level}


def blocked(*issues):
    return {"status":"blocked","issues":list(issues)}


def _objects(pairs):
    result={}
    for key,value in pairs:
        if key in result:
            raise ValueError("JSON 含重复字段，无法确定使用哪一份值。")
        result[key]=value
    return result


def _invalid_constant(_):
    raise ValueError("不能填写 NaN 或 Infinity。")


def inspect_case(path):
    try:
        with path.open("rb") as f:
            encoded=f.read(CASE_LIMIT+1)
    except OSError:
        return blocked(issue("CANNOT_READ","无法打开输入文件","确认已选择一个可读取的 JSON 文件。"))
    if len(encoded)>CASE_LIMIT:
        return blocked(issue("INPUT_TOO_LARGE","输入超过预览版限制","此入口最多读取 200,000 字节。请拆成较小批次。"))
    try:
        data=json.loads(encoded.decode("utf-8-sig"),object_pairs_hook=_objects,
                        parse_constant=_invalid_constant)
    except json.JSONDecodeError as e:
        return blocked(issue("INVALID_JSON","JSON 格式错误",f"检查第 {e.lineno} 行、第 {e.colno} 列。"))
    except UnicodeError:
        return blocked(issue("INVALID_JSON","不是 UTF-8 JSON","请将文件另存为 UTF-8。"))
    except (ValueError,RecursionError) as e:
        return blocked(issue("INVALID_JSON","JSON 格式错误",str(e)[:200]))
    if not isinstance(data,dict):
        return blocked(issue("INVALID_STRUCTURE","顶层必须为 JSON 对象","可复制预览分支中的合成样例作为格式参考。"))
    missing=[]
    if data.get("images") in (None,[]):
        missing.append(issue("MISSING_IMAGES","缺少图片记录","提供图片编号、宽度和高度；不要求把照片放进 JSON。"))
    if data.get("ground_truth") is None:
        missing.append(issue("MISSING_GROUND_TRUTH","缺少人工标注","没有人工标注，不能判断漏检。只有确认无目标的场景才填空数组 []。"))
    if data.get("runs") in (None,[]):
        missing.append(issue("MISSING_PREDICTIONS","缺少模型预测组","每组应明确坐标格式。如果模型确实没报框，请保留预测组并填 predictions: []。"))
    if missing:
        return blocked(*missing)
    try:
        checked=prepare_case(data)
    except CaseError as e:
        detail=str(e)
        cause=e.__cause__
        if isinstance(cause,AuditInputError):
            field, separator, _ = str(cause).partition(":")
            if separator and _BOX_FIELD.fullmatch(field):
                return blocked(issue("INVALID_COORDINATES","框坐标无法使用",detail[:280]))
        return blocked(issue("INVALID_CASE","输入不符合框检规则",detail[:280]))
    warnings=[]
    if not data["ground_truth"]:
        warnings.append(issue("EXPLICIT_EMPTY_GROUND_TRUTH","已声明没有人工标注目标",
                    "请确认这批图片确实没有目标。校验通过不代表框检已验证人工标注的正确性。","warning"))
    return {"status":"ready_with_warning" if warnings else "ready","issues":warnings,
            "summary":{"images":len(data["images"]),"ground_truth":len(data["ground_truth"]),
                       "prediction_runs":len(data["runs"])},"input_sha256":checked.digest,
            "source_file_sha256":sha256(encoded).hexdigest()}


def render_check(report):
    status=report["status"]
    title={"ready":"可以进入框检","ready_with_warning":"可以进入框检，但请确认空场景",
           "blocked":"需要先修正输入"}[status]
    messages="".join("<li><strong>"+escape(i["title"])+"</strong>："+
                     escape(i["message"])+" <small>"+escape(i["code"])+"</small></li>"
                     for i in report["issues"])
    summary=report.get("summary")
    numbers=""
    if summary is not None:
        numbers=(f"<p>图片记录 {summary['images']} 条 · 人工标注 {summary['ground_truth']} 条 ·"
                 f" 模型预测 {summary['prediction_runs']} 组。</p>"
                 f"<p><small>规范化 JSON SHA-256（框检内容标识）："
                 f"<code>{report['input_sha256']}</code></small></p>")
        if "source_file_sha256" in report:
            numbers+=(f"<p><small>原始文件字节 SHA-256（含空白与 BOM）："
                      f"<code>{report['source_file_sha256']}</code></small></p>")
    return page("框检 · 输入预检",
                "<p class='intro'>只检查输入能否进行框检，不显示检测成绩；未调用模型，也未发送任何数据。</p>"
                "<section><h2>"+escape(title)+"</h2>"+numbers+("<ul>"+messages+"</ul>" if messages else "")+
                "<p class='terminal'>请另外检查人工标注和类别字典的来源；预检不验证它们是否正确。</p></section>")


def _has_same_file_identity(source, output):
    try:
        source_stat = source.stat()
        return bool(source_stat.st_ino and os.path.samestat(source_stat, output.stat()))
    except OSError:
        # Missing/unreadable files still follow the usual preflight handling.
        return False


def _write_preflight_report(path, text):
    staged=identity=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",encoding="utf-8",
                                         newline="\n",delete=False) as f:
            staged=Path(f.name)
            try:
                identity=os.fstat(f.fileno())
            except OSError:
                pass  # Failure cleanup is optional when identity cannot be proved.
            f.write(text)
        os.replace(staged,path)
        staged=None
    finally:
        if staged is not None and identity is not None and identity.st_ino and stat.S_ISREG(identity.st_mode):
            try:
                current=staged.lstat()
                if stat.S_ISREG(current.st_mode) and os.path.samestat(identity,current):
                    staged.unlink()
            except OSError:
                pass  # Best effort: cleanup must not hide the original error.


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",type=Path,required=True,help="a UTF-8 BoxCheck input JSON")
    p.add_argument("--out",type=Path,required=True,help="output HTML (including on invalid input)")
    p.add_argument("--json",action="store_true",help="emit machine-readable preflight status to stdout")
    a=p.parse_args()
    if a.case.resolve()==a.out.resolve() or _has_same_file_identity(a.case, a.out):
        p.error("output must not overwrite the selected input")
    report=inspect_case(a.case)
    try:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        _write_preflight_report(a.out,render_check(report))
    except OSError as e:
        print(f"OUTPUT_ERROR: {e}",file=sys.stderr)
        return 1
    if a.json:
        text=json.dumps(report,ensure_ascii=False,allow_nan=False)
        if sys.stdout.isatty() or not hasattr(sys.stdout,"buffer"):
            print(text)
        else:
            # Machine-readable JSON in a pipe must not depend on the Windows code page.
            sys.stdout.buffer.write((text+os.linesep).encode("utf-8"))
    else:
        print(f"{report['status']}: {a.out}")
    return 2 if report["status"]=="blocked" else 0


if __name__=="__main__":
    raise SystemExit(main())
