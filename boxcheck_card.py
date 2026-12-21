"""Read-only sidecar that renders actual QwenPaw BoxCheck tool receipts.

Only files explicitly selected by the operator are read; no LLM, request,
dependency, plugin installation, or changes to the Console are needed.
"""
import argparse
import base64
from dataclasses import dataclass, replace
import hashlib
from html import escape
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from yolo_audit import AuditInputError, audit

TOOL = "boxcheck_audit_selected"
CASE_LIMIT = 200_000
LINE_LIMIT = 524_288
IMAGE_049_SHA = "86b46022d382f67b0934147fe515e1c3c3f5c04db45045516214b5e3092148e3"
ORDER=("tp","fp","fn")
DEFINITIONS = {
    "TP": "真实目标被正确检出，并且类别正确。",
    "FP": "预测框未构成一个正确检测，例如多报、重复、类别错误或重叠不足。",
    "FN": "有真实目标，但这个真实目标没有被正确检出。",
}
LABELS = {"duplicates":"重复框", "localization_error":"重叠不足",
          "wrong_class_matched":"类别标错", "wrong_class_overlap":"重叠但类别错误",
          "assignment_conflict":"候选框与标注匹配冲突", "background":"背景误报"}


class CaseError(ValueError):
    pass


@dataclass(frozen=True)
class Case:
    digest: str
    report: dict
    payload: dict
    image_049: str = ""


def canonical(data):
    return json.dumps(data,ensure_ascii=False,sort_keys=True,allow_nan=False,
                      separators=(",",":")).encode("utf-8")


def prepare_case(payload):
    if not isinstance(payload,dict):
        raise CaseError("INVALID_CASE：请输入 JSON 对象。")
    if not payload.get("images"):
        raise CaseError("MISSING_IMAGES：缺图片编号或尺寸；没有图片记录不能对照。")
    if payload.get("ground_truth") is None:
        raise CaseError("MISSING_GROUND_TRUTH：没有人工标注，不能判断漏检。只有已知空场景才填 []。")
    if not payload.get("runs"):
        raise CaseError("MISSING_PREDICTIONS：没有提供模型预测组。")
    try:
        blob=canonical(payload)
        if len(blob)>CASE_LIMIT:
            raise ValueError("case exceeds byte limit")
        report=audit(payload)
    except (AuditInputError,ValueError,TypeError,RecursionError) as exc:
        raise CaseError(f"INVALID_CASE：{exc}") from exc
    return Case(hashlib.sha256(blob).hexdigest(),report,json.loads(blob))


def with_image_049(case,path):
    """Only the official reference 049's declared and pinned original bytes."""
    if not any((r["id"],r["width"],r["height"]) == ("000000000049",381,500) for r in case.payload["images"]):
        raise CaseError("IMAGE_049_NOT_IN_CASE：案例不含指定尺寸的 049。")
    with path.open("rb") as f:
        photo=f.read(30_298)
    if len(photo)!=30_297 or hashlib.sha256(photo).hexdigest()!=IMAGE_049_SHA:
        raise CaseError("IMAGE_049_HASH_MISMATCH：不是校验通过的 COCO8 049 JPEG。")
    return replace(case,image_049=base64.b64encode(photo).decode("ascii"))


def expected_counts(case):
    return {r["name"]:{k.upper():r["rules"]["class_first"]["counts"][k] for k in ORDER}
            for r in case.report["runs"]}


def receipt_counts(obj):
    if "counts" in obj:
        counts=obj["counts"]
    else:
        rr=obj["runs"]
        counts={r["name"]:{k.upper():r["rules"]["class_first"]["counts"][k] for k in ORDER}
                for r in rr}
        if len(rr)!=len(counts):
            raise ValueError("duplicate run")
    if not isinstance(counts,dict) or any(
        not isinstance(c,dict) or set(c)!={"TP","FP","FN"} or
        any(type(v) is not int or v<0 for v in c.values()) for c in counts.values()):
        raise ValueError("invalid count schema")
    return counts


class ReceiptFeed:
    """One feed is tied to one QwenPaw response; do not share across turns."""
    def __init__(self,case,strict=True):
        self.case=case
        self.strict=strict
        self.response_id=None
        self.session_id=None
        self.turn_id=None
        self.created=False
        self.synthetic_fixture=False
        self.call_ids=set()
        self.accepted=None
        self.complete=False
        self.issues=[]
        self.blocked=False

    def flag(self,name,fatal=False):
        if name not in self.issues:
            self.issues.append(name)
        if fatal:
            self.blocked=True
            self.accepted=None

    def accept(self,e):
        if self.blocked or not isinstance(e,dict):
            return False
        if e.get("object")=="response":
            rid=e.get("id")
            sid=e.get("session_id")
            metadata=e.get("metadata")
            turn=metadata.get("turn_id") if isinstance(metadata,dict) else None
            if turn and self.turn_id and self.turn_id!=turn:
                self.flag("CROSS_TURN",True)
                return True
            if rid and self.response_id and rid!=self.response_id:
                self.flag("CROSS_RESPONSE",True)
                return True
            if sid and self.session_id and sid!=self.session_id:
                self.flag("CROSS_SESSION",True)
                return True
            if e.get("status")=="created" and rid and sid:
                self.created=True
                if isinstance(metadata,dict) and metadata.get("fixture")=="synthetic-not-real-console":
                    self.synthetic_fixture=True
            self.response_id=self.response_id or rid
            self.session_id=self.session_id or sid
            self.turn_id=self.turn_id or turn
            if e.get("status") in {"completed","failed","cancelled","incomplete"}:
                self.complete=True
                return True
        if self.complete or e.get("object")!="content" or e.get("status")!="completed" or e.get("type")!="data":
            return False
        if self.strict and not self.created:
            self.flag("MISSING_RESPONSE_ENVELOPE")
            return True
        if e.get("session_id") and self.session_id and e["session_id"]!=self.session_id:
            self.flag("CROSS_SESSION",True)
            return True
        d=e.get("data")
        if not isinstance(d,dict) or d.get("name")!=TOOL:
            return False
        cid=d.get("call_id")
        if not isinstance(cid,str) or not cid:
            return False
        try:
            if "arguments" in d and json.loads(d["arguments"])=={"case_id":"selected"}:
                self.call_ids.add(cid)
            if "output" not in d or cid not in self.call_ids:
                return False
            obj=json.loads(d["output"])
            if obj.get("input_sha256")!=self.case.digest:
                self.flag("HASH_MISMATCH")
                return True
            if self.strict and any(
                type(obj.get(k)) not in (int,float) or obj[k]!=self.case.report[k]
                for k in ("iou_threshold","confidence_threshold")
            ):
                self.flag("THRESHOLD_MISMATCH")
                return True
            if receipt_counts(obj)!=expected_counts(self.case):
                self.flag("COUNT_MISMATCH")
                return True
        except (ValueError,KeyError,TypeError,AttributeError,RecursionError):
            self.flag("UNREADABLE_TOOL_EVENT")
            return True
        if self.accepted is None:
            self.accepted=cid
            return True
        return False


def write_atomic(path,text):
    with tempfile.NamedTemporaryFile(dir=path.parent,mode="w",encoding="utf-8",
                                     newline="\n",delete=False) as f:
        tmp=Path(f.name)
        f.write(text)
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def page(title,body,refresh=False):
    head='<meta http-equiv="refresh" content="2">' if refresh else ''
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">{head}
<title>{escape(title)}</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#0d1522;color:#eef3f9;font:16px/1.6 system-ui,sans-serif}}
main{{max-width:850px;margin:auto;padding:clamp(20px,5vw,52px)}}h1{{font-size:clamp(2.1rem,7vw,3.6rem);margin:0;line-height:1.1}}h2{{line-height:1.3;margin:.12em 0 .65em}}
.kicker{{color:#71e0c6;font-weight:700;letter-spacing:.19em}}.intro{{color:#b1c7dc;margin-bottom:24px}}
section{{margin:16px 0;padding:clamp(14px,3vw,24px);background:#18273b;border:1px solid #314964;border-radius:16px}}
table{{border-collapse:collapse;width:100%;text-align:left}}th,td{{padding:.55em 0;border-bottom:1px solid #37506c}}td:not(:first-child){{font-weight:700;color:#a9ffec}}
small,details{{color:#c3d3e3}}code{{overflow-wrap:anywhere}}.evidence{{margin:12px 0;background:#0f1b2b;border-radius:9px;padding:12px}}
.chip{{display:inline-block;padding:.17rem .55rem;border-radius:999px;background:#264361;color:#e4f0ff}}
.showframe{{display:inline-block;max-width:100%;margin:.65rem 0 0;color:#bfccda}}.showframe svg{{display:block;width:min(100%,270px);height:190px;overflow:visible;background:#0b1220;border:1px solid #405372;border-radius:6px}}.gtbox{{fill:#44eab222;stroke:#62f7c8;stroke-width:2;vector-effect:non-scaling-stroke}}.predbox{{fill:#ffd28524;stroke:#ffcd80;stroke-width:2;stroke-dasharray:6 4;vector-effect:non-scaling-stroke}}
.warn{{color:#ffd49d}}.score{{font-variant-numeric:tabular-nums}}.terminal{{font-size:.91em;color:#a8bed1}}
</style><main><p class="kicker">BOXCHECK / DETECTION AUDIT</p><h1>{escape(title)}</h1>{body}</main></html>'''


def glossary_section():
    terms="".join(f"<li><strong>{k}</strong>：{escape(v)}</li>" for k,v in DEFINITIONS.items())
    return "<section><h2>这三个数字是什么意思</h2><ul>"+terms+"</ul></section>"


def glossary_html():
    return page("框检 · 指标说明","<p class='intro'>固定释义。不需要查询数据，也不生成任何统计数。</p>"+glossary_section())


def diagram(case,run,row):
    img=next(i for i in case.payload["images"] if i["id"]==row["image_id"])
    w,h=img["width"],img["height"]
    preds=next(r for r in case.payload["runs"] if r["name"]==run)["predictions"]
    fmt=next(r for r in case.payload["runs"] if r["name"]==run)["format"]
    truth=next(r for r in case.payload["ground_truth"] if r["id"]==row["ground_truth_id"])
    pred=next(r for r in preds if r["id"]==row["prediction_id"])
    def rect(obj,form,css):
        x,y,ww,hh=obj["bbox"]
        if form=="yolo_cxcywh":
            x,y,ww,hh=(x-ww/2)*w,(y-hh/2)*h,ww*w,hh*h
        return (f'<rect class="{css}" x="{x:.8g}" y="{y:.8g}" width="{ww:.8g}" height="{hh:.8g}" />')
    jpeg=case.image_049 if img["id"]=="000000000049" else ""
    backdrop=f'<image href="data:image/jpeg;base64,{jpeg}" x="0" y="0" width="{w}" height="{h}" />' if jpeg else ""
    caption="已核对 SHA-256 的公开原图。" if jpeg else "原图尺寸坐标示意，不是原图。"
    return (f'<figure class="showframe"><svg role="img" viewBox="0 0 {w} {h}" aria-label="预测框与标注框在原始尺寸坐标中">'
            +backdrop+rect(truth,case.payload["ground_truth_format"],"gtbox")+rect(pred,fmt,"predbox")
            +'</svg><figcaption>'+caption+'绿色实线＝标注；橙色虚线＝预测。</figcaption></figure>')


def examples(case):
    text=[]
    for run in case.report["runs"]:
        d=run["rules"]["class_first"]["diagnostics"]
        fp=[x for x in d["false_positives"] if x["kind"] in {"duplicates","localization_error"}]
        fp.sort(key=lambda x:(0 if x["kind"]=="duplicates" else 1,-(x["iou"] or 0)))
        if not fp:
            continue
        row=fp[0]; g=row["ground_truth_id"]
        pred=row["prediction_id"]
        mate=next((x["prediction_id"] for x in d["matches"] if x["ground_truth_id"]==g and x["correct_class"]),None)
        overlap=row["iou"]; threshold=case.report["iou_threshold"]
        detail=(f"IoU {overlap:.6f} ≥ {threshold:g}，但同类标注已由 {mate} 匹配，不重复计正确。"
                if row["kind"]=="duplicates" and mate else
                f"IoU {overlap:.6f} < {threshold:g}，这一对框不能计为正确匹配。")
        text.append("<div class='evidence'><strong>"+escape(run["name"])+"</strong> · <span class='chip'>"
                    +escape(LABELS[row["kind"]])+"</span><br>图 <code>"+escape(row["image_id"])+"</code> · 预测 <code>"
                    +escape(pred)+"</code> · 标注 <code>"+escape(g or "无")+"</code><br><span class='score'>"
                    +escape(detail)+"</span>"+diagram(case,run["name"],row)+"</div>")
    return "".join(text) or "<p>此批次没有可展示的重复框或重叠不足示例。</p>"


def render_html(feed,follow=False,provenance="回放操作者提供的 Console 格式事件"):
    if feed.synthetic_fixture:
        provenance="合成样例回放（不是真实 QwenPaw 调用）"
    note=escape(provenance)
    issues=("<p class='warn'>未采用的事件："+escape("、".join(feed.issues))+"</p>") if feed.issues else ""
    if feed.accepted is None:
        msg="没有可核对的框检工具结果。" if feed.complete or feed.blocked else "正在等已完成的工具结果。"
        return page("框检 · 证据卡","<p class='intro'>"+note+"</p><section><h2>"+msg+"</h2>"+issues+
                    "<p>没有可核对回执，就不显示任何案例统计。</p></section>"+glossary_section(),follow and not (feed.complete or feed.blocked))
    r=feed.case.report
    rows="".join("<tr><th scope='row'>"+escape(name)+"</th>"+"".join(f"<td>{counts[k.upper()]}</td>" for k in ORDER)+"</tr>"
                 for name,counts in expected_counts(feed.case).items())
    body=("<p class='intro'>"+note+" · 已核对工具回执。此卡不等待、也不复述聊天模型的最终回答。</p>"
          "<section><h2>检测结果对照</h2><p>类别优先；匹配 IoU ≥ "+str(r["iou_threshold"])+"，置信度 ≥ "+
          str(r["confidence_threshold"])+"。人工标注 "+str(r["ground_truth_count"])+" 条。</p>"
          "<table><tr><th>路径</th><th>正确 TP</th><th>误报 FP</th><th>漏检 FN</th></tr>"+rows+"</table>"+issues+"</section>"
          "<section><h2>图与框的具体证据</h2><small>对同一已校验输入的本地确定性复算。不是模型口述，也不声称工具已在聊天中返回所有明细。</small>"
          +examples(feed.case)+"</section>"+glossary_section()+"<p class='terminal'>输入 SHA-256：<code>"+feed.case.digest+"</code></p>")
    return page("框检 · 证据卡",body,follow and not feed.complete)


def supervise(case,sse,out,follow=False,limit=120,stop_at_result=False):
    feed=ReceiptFeed(case)
    source="独立卡片跟读操作者提供的事件流" if follow else "回放操作者提供的 Console 格式事件"
    origin=time.monotonic()
    first=None
    out.parent.mkdir(parents=True,exist_ok=True)
    if follow:
        write_atomic(out,render_html(feed,True,source))
    with sse.open("rb") as f:
        while time.monotonic()-origin<=limit:
            pos=f.tell()
            line=f.readline(LINE_LIMIT+1)
            if len(line)>LINE_LIMIT:
                feed.flag("EVENT_TOO_LARGE",True)
                break
            if not line or not line.endswith(b"\n") and follow:
                if not follow: break
                f.seek(pos)
                time.sleep(.05)
                continue
            if line.startswith(b"data: {"):
                try:
                    changed=feed.accept(json.loads(line[6:]))
                except (UnicodeError,ValueError,RecursionError):
                    feed.flag("UNREADABLE_SSE_EVENT")
                    changed=True
                if feed.accepted and first is None:
                    first=time.monotonic()-origin
                if follow and changed:
                    write_atomic(out,render_html(feed,True,source))
                if feed.blocked or stop_at_result and feed.accepted:
                    break
                if follow and feed.complete:
                    break
    write_atomic(out,render_html(feed,False,source))
    print(json.dumps({"accepted":feed.accepted is not None,"console_finished":feed.complete,
                      "seconds_from_sidecar_start":round(first,4) if first is not None else None,
                      "mode":"live_file_follow" if follow else "replay","synthetic_fixture":feed.synthetic_fixture,
                      "issues":feed.issues,
                      "report":str(out)},ensure_ascii=False))
    return 0 if feed.accepted else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",type=Path)
    p.add_argument("--sse",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--image-049",type=Path,help="optional, exact official 049 JPEG with pinned SHA-256")
    p.add_argument("--follow",action="store_true")
    p.add_argument("--wait",type=float,default=120)
    p.add_argument("--stop-at-result",action="store_true")
    p.add_argument("--glossary",action="store_true")
    a=p.parse_args()
    if not a.glossary and (a.case is None or a.sse is None):
        p.error("--case and --sse are required unless --glossary is supplied")
    if not 0.1<=a.wait<=300:
        p.error("--wait must be between 0.1 and 300 seconds")
    if a.glossary:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        write_atomic(a.out,glossary_html())
        return 0
    if a.out.resolve() in {a.case.resolve(),a.sse.resolve()}:
        p.error("output must not overwrite an input")
    if a.image_049 is not None and a.image_049.resolve()==a.out.resolve():
        p.error("output must not overwrite the original JPEG")
    try:
        with a.case.open("rb") as f:
            b=f.read(CASE_LIMIT+1)
        if len(b)>CASE_LIMIT:
            raise CaseError("INVALID_CASE：已选择的 JSON 太大。")
        case=prepare_case(json.loads(b.decode("utf-8-sig")))
        if a.image_049 is not None:
            case=with_image_049(case,a.image_049)
        return supervise(case,a.sse,a.out,a.follow,a.wait,a.stop_at_result)
    except (CaseError,UnicodeError,ValueError,OSError,RecursionError) as e:
        print(str(e),file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
