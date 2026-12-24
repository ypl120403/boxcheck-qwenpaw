"""Review the same image and human labels across two runs without an LLM."""
import argparse
import base64
import hashlib
from html import escape
from pathlib import Path
import struct
import sys
import zlib

from .boxcheck_evidence import CASE_BYTES, EvidenceError, read_json
from .yolo_audit import AuditInputError, audit

MAX_PHOTO_BYTES=5*1024*1024
REASONS={"duplicates":"重复框","localization_error":"重叠不足","background":"没有重叠标注",
         "wrong_class_matched":"匹配但错类","wrong_class_overlap":"与异类标注重叠",
         "assignment_conflict":"匹配分配冲突","no_overlap":"未与任何保留的预测框重叠"}
RULES=("class_first","class_agnostic")


class VisualReviewError(ValueError):
    pass


def _shape(box,fmt,w,h):
    a,b,c,d=map(float,box["bbox"])
    if fmt=="yolo_cxcywh":
        left,top,right,bottom=(a-c/2)*w,(b-d/2)*h,(a+c/2)*w,(b+d/2)*h
    else:
        left,top,right,bottom=a,b,a+c,b+d
    left,top,right,bottom=max(0.,left),max(0.,top),min(w,right),min(h,bottom)
    return left,top,right-left,bottom-top


def rule_flip(runs):
    """Compare exactly two lanes by exact F1 fractions at the same thresholds.
    The two rule results already come from the unchanged audit kernel.
    """
    from fractions import Fraction
    if len(runs)!=2 or runs[0]["name"]==runs[1]["name"]:
        raise ValueError("Rule-Flip requires two distinct prediction lanes")
    result={}
    for mode in RULES:
        counts={r["name"]:{k:r["rules"][mode]["counts"][k] for k in ("tp","fp","fn")} for r in runs}
        scores={}
        for name,c in counts.items():
            denominator=2*c["tp"]+c["fp"]+c["fn"]
            scores[name]=Fraction(2*c["tp"],denominator) if denominator else Fraction(0)
        a,b=counts
        winner=a if scores[a]>scores[b] else b if scores[b]>scores[a] else None
        result[mode]={"counts":counts,"winner":winner}
    first,agnostic=(result[m]["winner"] for m in RULES)
    result["status"]=("unchanged" if first==agnostic else "tie_to_winner" if first is None else
                      "winner_to_tie" if agnostic is None else "reversal")
    return result


def rule_flip_text(flip):
    """A shared literal description for HTML and the receipt tool."""
    status={"unchanged":"排名不变","tie_to_winner":"由平局变为有胜负",
            "winner_to_tie":"由有胜负变为平局","reversal":"胜负反向（排名翻盘）"}[flip["status"]]
    def describe(mode):
        r=flip[mode]
        counts="，".join(f"{name}={c['tp']}/{c['fp']}/{c['fn']}" for name,c in r["counts"].items())
        verdict="平局" if r["winner"] is None else f"{r['winner']} 胜"
        return f"{mode} {counts}（{verdict}）"
    return f"Rule-Flip：{status}；{describe('class_first')}→{describe('class_agnostic')}；按 F1 比较，数字为 TP/FP/FN。"


def diagnostic_advice(review):
    """One bounded hypothesis, based only on complete selected-image evidence."""
    lanes=review["runs"]
    fp=sum(r["counts"]["fp"] for r in lanes)
    fn=sum(r["counts"]["fn"] for r in lanes)
    duplicate=sum(x["kind"]=="duplicates" for r in lanes for x in r["false_positives"])
    # The kernel already assigns these kinds using its original exact threshold.
    confused=sum(x["kind"] in ("wrong_class_matched","wrong_class_overlap")
                 for r in lanes for x in r["false_positives"])
    pure=sum(x["kind"]=="no_overlap" for r in lanes for x in r["misses"])
    if fp+fn==0:
        return None
    # Choose by number of affected detections; fixed priority breaks ties.
    choices=[(duplicate,fp,"重复框占误报","优先排查 NMS 或重复预测"),
             (confused,fp,"高重叠错类占误报","优先核对类别映射及类别混淆"),
             (pure,fn,"无重叠漏检占漏检","优先核对漏检图像、置信度与检测覆盖")]
    n,d,label,tip=max(choices,key=lambda row:row[0])
    if n:
        return f"诊断建议：两路合计{label} {n}/{d}，{tip}（排查方向，不是已证实原因）。"
    return "诊断建议：优先复核报表中的定位与匹配冲突明细（排查方向，不是已证实原因）。"

def build_review(payload, image_id, before, after, rule="class_first"):
    if not isinstance(payload,dict) or payload.get("ground_truth") is None:
        raise VisualReviewError("缺少人工标注；不能比较新漏检或修复。")
    if rule not in RULES or before==after:
        raise VisualReviewError("请选择两条不同的路径和有效匹配规则。")
    try:
        audit(payload)
    except AuditInputError as exc:
        raise VisualReviewError(f"案例无效：{exc}") from exc
    image=next((im for im in payload["images"] if im["id"]==image_id),None)
    if image is None:
        raise VisualReviewError(f"没有指定的图像：{image_id}；可选："+"、".join(i["id"] for i in payload["images"][:50]))
    named={r["name"]:r for r in payload["runs"]}
    if before not in named or after not in named:
        raise VisualReviewError("没有指定的预测路名；可选："+"、".join(named))
    truth=[g for g in payload["ground_truth"] if g["image_id"]==image_id]
    selected=[dict(named[name],predictions=[p for p in named[name]["predictions"] if p["image_id"]==image_id])
              for name in (before,after)]
    isolated=dict(payload,images=[image],ground_truth=truth,runs=selected)
    one=audit(isolated)
    conf=one["confidence_threshold"]
    gt={g["id"]:g for g in truth}
    good=[]
    panels=[]
    w,h=image["width"],image["height"]
    for run, raw in zip(one["runs"],selected):
        zone=run["rules"][rule]
        details=zone["diagnostics"]
        if any(details["omitted"].values()):
            raise VisualReviewError("选中图的逐框明细超出安全上限；不能从截断的报告推断修复或新增漏检。")
        correct={r["ground_truth_id"] for r in details["matches"] if r["correct_class"]}
        correct_p={r["prediction_id"] for r in details["matches"] if r["correct_class"]}
        good.append(correct)
        fp={r["prediction_id"]:r for r in details["false_positives"]}
        rows=[]
        for p in raw["predictions"]:
            if p["score"] < conf:
                continue
            if p["id"] not in correct_p and p["id"] not in fp:
                raise VisualReviewError("预测框缺审计明细，不补猜。")
            rows.append(dict(id=p['id'],label=p['label'],bbox=_shape(p,raw["format"],w,h),
                             state="TP" if p["id"] in correct_p else "FP"))
        g_rows=[dict(id=g["id"],label=g["label"],bbox=_shape(g,payload["ground_truth_format"],w,h),
                     state="GT" if g["id"] in correct else "FN") for g in gt.values()]
        panels.append(dict(name=run["name"],counts={k:zone["counts"][k] for k in ("tp","fp","fn")},
                           ground_truth=g_rows,predictions=rows,false_positives=list(fp.values()),
                           matches=details["matches"],misses=details["misses"],filtered=len(raw["predictions"])-len(rows)))
    return dict(image_id=image_id,width=w,height=h,rule=rule,iou_threshold=one["iou_threshold"],
                confidence_threshold=conf,fixed=sorted(good[1]-good[0]),regressed=sorted(good[0]-good[1]),runs=panels,rule_flip=rule_flip(one["runs"]))


def _identity_exif(data):
    if len(data)<8 or data[:2] not in (b"II",b"MM"):
        raise VisualReviewError("不能核对图片 EXIF 朝向。")
    endian="<" if data[:2]==b"II" else ">"
    u16=lambda p:struct.unpack_from(endian+"H",data,p)[0]
    u32=lambda p:struct.unpack_from(endian+"I",data,p)[0]
    try:
        if u16(2)!=42 or u32(4)<8:
            raise ValueError()
        base=u32(4)
        count=u16(base)
        if base+2+12*count>len(data):
            raise ValueError()
        for q in range(base+2,base+2+12*count,12):
            if u16(q)==274 and (u16(q+2)!=3 or u32(q+4)!=1 or u16(q+8)!=1):
                raise VisualReviewError("图片的 EXIF 朝向不是原始坐标方向；请先将图片和标注统一为相同朝向。")
    except (ValueError,struct.error) as exc:
        if isinstance(exc,VisualReviewError):
            raise
        raise VisualReviewError("不能核对图片 EXIF 朝向。") from exc


def _png(data):
    p,w,h,has_idat=8,None,None,False
    while p+12<=len(data):
        length=int.from_bytes(data[p:p+4],"big")
        name=data[p+4:p+8]
        end=p+8+length
        if end+4>len(data) or (zlib.crc32(data[p+4:end]) != int.from_bytes(data[end:end+4],"big")):
            break
        if p==8:
            if name!=b"IHDR" or length!=13:
                break
            w,h=struct.unpack_from(">II",data,p+8)
        elif name==b"IDAT":
            has_idat=True
        elif name==b"eXIf":
            _identity_exif(data[p+8:end])
        elif name==b"IEND":
            if length==0 and end+4==len(data) and has_idat and w and h:
                return w,h
            break
        p=end+4
    raise VisualReviewError("PNG 不完整，或容器校验失败。")


def _jpeg(data):
    p,w,h=2,None,None
    if not data.endswith(b"\xff\xd9"):
        raise VisualReviewError("JPEG 缺少完整的结束标记。")
    frames={0xC0,0xC1,0xC2,0xC3,0xC5,0xC6,0xC7,0xC9,0xCA,0xCB,0xCD,0xCE,0xCF}
    while p+4<=len(data) and data[p]==0xFF:
        while p<len(data) and data[p]==0xFF:
            p+=1
        if p+3>len(data):
            break
        marker=data[p]
        size=int.from_bytes(data[p+1:p+3],"big")
        start,end=p+3,p+1+size
        if size<2 or end>len(data):
            break
        if marker==0xE1 and data[start:end].startswith(b"Exif\0\0"):
            _identity_exif(data[start+6:end])
        if marker in frames and size>=8:
            h,w=struct.unpack_from(">HH",data,start+1)
        if marker==0xDA:
            if w and h: return w,h
            break
        p=end
    raise VisualReviewError("JPEG 没有可验证的图像尺寸。")


def load_photo(path,w,h):
    p=Path(path)
    if not p.is_file():
        raise VisualReviewError("指定原图不是可读的普通文件。")
    with p.open("rb") as f:
        b=f.read(MAX_PHOTO_BYTES+1)
    if len(b)>MAX_PHOTO_BYTES:
        raise VisualReviewError("原图上限 5 MiB；不自动缩放坐标。")
    if b.startswith(b"\x89PNG\r\n\x1a\n"):
        mime,dims="png",_png(b)
    elif b.startswith(b"\xff\xd8"):
        mime,dims="jpeg",_jpeg(b)
    else:
        raise VisualReviewError("只接受本地 PNG 或 JPEG，不读取其他格式。")
    if dims!=(w,h):
        raise VisualReviewError(f"原图尺寸 {dims[0]}×{dims[1]} 与标注尺寸 {w}×{h} 不同，拒绝叠框。")
    return dict(mime=mime,data=base64.b64encode(b).decode("ascii"),sha256=hashlib.sha256(b).hexdigest())


def _fmt(v):
    return format(v,".8g")


def to_html(review, photo=None):
    def h(x):return escape(str(x),quote=True)
    def links(ids, lane, references):
        if not ids:
            return "无"
        return "、".join(f'<a href="#gt-{lane}-{references[g]}">{h(g)}</a>' for g in ids)
    def table(head,rows):
        if not rows:
            return "<p>无</p>"
        return ('<div class="table"><table><thead><tr>'+''.join(f"<th>{h(x)}</th>" for x in head)
                +'</tr></thead><tbody>'+''.join('<tr>'+''.join(f"<td>{x}</td>" for x in r)
                                              +'</tr>' for r in rows)+'</tbody></table></div>')
    references={x["id"]:i for i,x in enumerate(review["runs"][0]["ground_truth"])}
    width,height=review["width"],review["height"]
    panels=[]
    for lane,r in enumerate(review["runs"]):
        metrics=r["counts"]
        panel=[f'<article><h2>{"基准" if lane==0 else "候选"} · {h(r["name"])}</h2>',
               f'<p>正确 TP <b>{metrics["tp"]}</b> · 误报 FP <b>{metrics["fp"]}</b> · 漏检 FN <b>{metrics["fn"]}</b></p>',
               f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{h(r["name"])} 坐标视图">']
        if photo:
            panel.append(f'<image width="{width}" height="{height}" href="data:image/{photo["mime"]};base64,{photo["data"]}"/>')
        for part in ("ground_truth","predictions"):
            for num,x in enumerate(r[part]):
                xx,yy,ww,hh=map(_fmt,x["bbox"])
                ref=f' id="gt-{lane}-{references[x["id"]]}"' if part=="ground_truth" else f' id="pred-{lane}-{num}"'
                panel.append(f'<rect{ref} class="{x["state"]}" x="{xx}" y="{yy}" width="{ww}" height="{hh}"><title>{h(x["id"])} · {h(x["label"])} · {h(x["state"])}</title></rect>')
        predicted={p["id"]:i for i,p in enumerate(r["predictions"])}
        owners={m["ground_truth_id"]:m["prediction_id"] for m in r.get("matches",[]) if m["correct_class"]}
        def ref(kind,identifier):
            index=(references if kind=="gt" else predicted).get(identifier)
            return "—" if index is None else f'<a href="#{kind}-{lane}-{index}">{h(identifier)}</a>'
        def why(x):return h(REASONS.get(x["kind"],x["kind"]))
        def number(x):return "—" if x is None else h(x)
        def mark(group,target,role):
            if target is None:return ""
            ids=references if group=="ground_truth" else predicted
            if target not in ids:return ""
            x=r[group][ids[target]]; xx,yy,ww,hh=map(_fmt,x["bbox"])
            return f'<rect class="outline {role}" x="{xx}" y="{yy}" width="{ww}" height="{hh}"><title>{h(role)} · {h(target)}</title></rect>'
        for i,x in enumerate(r["false_positives"]):
            owner=owners.get(x["ground_truth_id"]) if x["kind"]=="duplicates" else None
            panel.append(f'<g class="focus-set" id="fp-{lane}-{i}">'+
                         mark("ground_truth",x["ground_truth_id"],"标注")+mark("predictions",owner,"已匹配")+
                         mark("predictions",x["prediction_id"],"误报")+'</g>')
        filtered=("低于置信度而过滤："+h(r["filtered"])) if "filtered" in r else "未记录过滤数"
        panel.append('</svg><p>'+filtered+'</p><details open><summary>误报与漏检明细（点框号定位；白色粗边为当前选择）</summary><h3>误报</h3>')
        panel.append(table(("定位","预测框","关联标注","原因","IoU","已匹配此标注的正确预测"),
                           [(f'<a href="#fp-{lane}-{i}">定位相关框</a>',ref("pred",x["prediction_id"]),ref("gt",x["ground_truth_id"]),why(x),number(x["iou"]),
                             ref("pred",owners.get(x["ground_truth_id"])) if x["kind"]=="duplicates" else "—")
                            for i,x in enumerate(r["false_positives"])]))
        panel.append("<h3>漏检标注</h3>")
        panel.append(table(("标注框","候选预测","原因","IoU"),
                           [(ref("gt",x["ground_truth_id"]),ref("pred",x["prediction_id"]),why(x),number(x["iou"])) for x in r["misses"]]))
        panels.append(''.join(panel)+'</details></article>')
    note=("<p>本地选图："+h(photo["sha256"])+"。已核对尺寸和朝向；同尺寸不证明是同一张图。</p>"
          if photo else "<p>坐标示意：没有选原图，不包含照片。可用 --photo 显式指定。</p>")
    page='''<!doctype html><html lang="zh-Hans"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>框检 · 两路复核</title>
<style>
*{box-sizing:border-box}body{background:#101b24;color:#e9f4fc;font:16px/1.55 system-ui;margin:0}
main{max-width:73rem;margin:auto;padding:1rem}a{color:#a7e7ff}h1,h2,h3{line-height:1.22}
.panel{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem}
article,.delta{background:#192f41;border:1px solid #486073;border-radius:.6rem;padding:.8rem;overflow-wrap:anywhere}
article svg{display:block;width:100%;max-height:65vh;background:#111e2a;margin:.7rem 0}
rect{fill:none;stroke-width:2;vector-effect:non-scaling-stroke;pointer-events:stroke}
.focus-set{display:none}.focus-set:target{display:inline}.outline{fill:none;pointer-events:none}.outline.标注{stroke:white;stroke-width:7}.outline.已匹配{stroke:#58eccc;stroke-width:4;stroke-dasharray:9 3}.outline.误报{stroke:#ffae48;stroke-width:3;stroke-dasharray:3 3}
rect:target{stroke:#fff;stroke-width:6;fill:#ffffff24} .GT{stroke:#77edaa}.FN{stroke:#fa89b1;stroke-width:3}
.TP{stroke:#b3deff;stroke-dasharray:4 2}.FP{stroke:#ffbf64;stroke-dasharray:5 3}
table{border-collapse:collapse;width:100%}th,td{text-align:left;border-bottom:1px solid #486073;padding:.35rem}.table{overflow:auto}
summary{cursor:pointer}.meta{color:#c7d8e6;overflow-wrap:anywhere}
@media(max-width:740px){.panel{grid-template-columns:1fr}}
</style><main><h1>框检 · 两路复核</h1>'''
    return (page+f'<div class="meta"><p>图 {h(review["image_id"])} · {width}×{height} · {h(review["rule"])} · '
            f'IoU {h(review["iou_threshold"])} · 置信度 {h(review["confidence_threshold"])}</p>'+note+'</div>'
            +'<section class="delta"><h2>对同一人工标注比较前后</h2>'
            +f'<p>修复的漏检（{len(review["fixed"])}）：'+links(review["fixed"],1,references)+'</p>'
            +f'<p>新增的漏检（{len(review["regressed"])}）：'+links(review["regressed"],1,references)+'</p>'
            +'<p>只按不变的人工标注追踪；两个预测文件的预测编号不被当作跨路径同一个框。</p></section>'
            +'<p>绿实线：已正确匹配的标注；粉实线：未正确匹配的标注；蓝虚线：正确预测；橙虚线：误报。</p>'
            +'<div class="panel">'+''.join(panels)+'</div></main></html>')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("--image-id",required=True)
    p.add_argument("--before",required=True)
    p.add_argument("--after",required=True)
    p.add_argument("--rule",choices=RULES,default=RULES[0])
    p.add_argument("--photo",help="explicit local PNG/JPEG matching this frame; never scanned or uploaded")
    args=p.parse_args(argv)
    try:
        payload=read_json(args.case,CASE_BYTES)
        review=build_review(payload,args.image_id,args.before,args.after,args.rule)
        photo=load_photo(args.photo,review["width"],review["height"]) if args.photo else None
        out=to_html(review,photo)
    except (EvidenceError,VisualReviewError,OSError) as exc:
        sys.stderr.buffer.write((f"VISUAL_REVIEW: {exc}\n").encode("utf-8","backslashreplace"))
        return 2
    sys.stdout.buffer.write((out+"\n").encode("utf-8"))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
