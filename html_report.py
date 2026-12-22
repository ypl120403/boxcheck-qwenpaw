"""Deterministic standalone HTML viewer for the BoxCheck audit JSON. Python 3.8+, stdlib only."""
import argparse, html, json, math, os
from io import IncrementalNewlineDecoder
from pathlib import Path
from collections import defaultdict

RULES=(("class_first","类别优先"),("class_agnostic","不看类别"))
KINDS={"duplicates":"重复框","no_overlap":"无重叠","wrong_class_matched":"匹配但错类","duplicate":"重复框","wrong_class":"类别错误","wrong_class_overlap":"异类框重合","localization_error":"定位偏差","background":"背景误报","assignment_conflict":"分配冲突","unmatched":"未匹配","miss":"漏检","missed":"漏检","unmatched_gt":"未匹配标注","wrong_class_match":"类别不符"}
def h(x):return html.escape(str(x),quote=True)
def n(x):
 try:
  f=float(x);return format(f,'.8g') if math.isfinite(f) else "0"
 except (ValueError,TypeError):return "0"
def _diagnostic_iou(value, threshold):
 short=n(value)
 # Equality is accepted by both matching rules. Keep short display unless
 # it would put the value on the wrong side of this inclusive comparison.
 if isinstance(value,(int,float)) and isinstance(threshold,(int,float)) and math.isfinite(value):
  if (float(short)>=threshold) != (value>=threshold):
   return repr(value)
 return short
def pct(x):
 if x is None:return "—"
 value=float(x)
 percentage=value*100
 short=f"{percentage:.1f}%"
 if 0<value<1 and short in ("0.0%","100.0%"):
  # Keep the established precision except when it would claim an exact endpoint.
  precise=f"{percentage:.2f}%"
  if precise=="0.00%":return "<0.1%"
  if precise=="100.00%":return ">99.9%"
  return precise
 return short
def idx(rows):return {(r.get("image_id"),r.get("id")):r for r in rows}
def kind(x):return KINDS.get(x,x if x else "—")
def tbl(head,rows):
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h(x)+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+h(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
CSS="""
:root{color-scheme:dark;--bg:#081416;--panel:#112225;--edge:#284045;--muted:#a9bec0;--fg:#edf8f6;--mint:#77f4ce;--sky:#72b8ff;--gold:#ffbb72;font:15px/1.6 'Segoe UI','Microsoft YaHei',system-ui,sans-serif}*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 82% 0,#173a40 0,transparent 36%),var(--bg);color:var(--fg)}main{max-width:1080px;padding:28px 26px 80px;margin:auto}a{color:var(--mint)}header{padding:28px 0 20px;border-bottom:1px solid var(--edge)}.kicker{font:600 .72rem/1.4 Consolas,monospace;letter-spacing:.16em;color:var(--mint)}h1{font-size:clamp(2rem,5vw,3.5rem);line-height:1.12;letter-spacing:-.04em;margin:14px 0}h2{font-size:1.5rem;margin:20px 0 8px}h3{font-size:1.05rem;margin:10px 0}p{margin:8px 0}.muted,small{color:var(--muted)}.note{background:#152d31;border-left:3px solid var(--mint);padding:11px 14px;border-radius:4px}.run{margin-top:32px}.rule{margin:14px 0;padding:0 16px 14px;background:var(--panel);border:1px solid var(--edge);border-radius:14px}.rule>summary{padding:16px 0 3px;cursor:pointer;font-weight:700;color:var(--fg)}.cards{display:flex;gap:8px;flex-wrap:wrap;margin:11px 0 4px}.metric{min-width:91px;padding:9px 13px;background:#0c1b1e;border:1px solid var(--edge);border-radius:8px}.metric em{display:block;font:600 1.35rem/1.4 Consolas,monospace;color:var(--mint)}.metric small{font-size:.78rem}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,255px),1fr));gap:12px;margin:12px 0}.frame{min-width:0;overflow:hidden;border:1px solid var(--edge);border-radius:8px;background:#091719}.frame .cap{padding:7px 10px;border-bottom:1px solid var(--edge);font:12px/1.5 Consolas,monospace;overflow-wrap:anywhere}.frame svg{display:block;width:100%;height:200px}.scroll{overflow:auto;margin:8px 0}table{width:100%;border-collapse:collapse;font-size:.85rem}th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--edge);overflow-wrap:anywhere}th{color:var(--muted);font-weight:500;white-space:nowrap}td:last-child{font-variant-numeric:tabular-nums}summary{cursor:pointer}summary:focus-visible,a:focus-visible{outline:2px solid var(--gold)}.legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--muted);font-size:.82rem}.dot{font-size:1.2em}.yes{color:var(--mint)}.pred{color:var(--sky)}.warn{color:var(--gold)}.neutral{color:#b3a2ce}footer{border-top:1px solid var(--edge);margin-top:32px;padding-top:10px;font-size:.8rem;color:var(--muted)}@media(max-width:550px){main{padding:12px 12px 45px}.rule{padding:0 10px 10px}.metric{min-width:67px;padding:5px 8px}}@media print{:root{color-scheme:light}body{background:white;color:black}.rule,.metric,.note{color:black;background:white;border-color:#9aa}.frame{-webkit-print-color-adjust:exact;print-color-adjust:exact}.metric em,.kicker{color:#087657}.frame .cap{color:white}details{break-inside:avoid}}
"""
def _box(entry,fmt,width,height):
 a,b,c,d=map(float,entry['bbox'])
 if fmt=='coco_xywh':return a,b,c,d
 if fmt=='yolo_cxcywh':return (a-c/2)*width,(b-d/2)*height,c*width,d*height
 return None
def _sample_starved_frame(image_id,gt,preds,diagnostics,floor,limit):
 eligible={p["id"]:p for p in preds if float(p.get("score",1))>=floor}
 truth_by_id={g["id"]:g for g in gt}
 def order(pred_id):
  return (-float(eligible[pred_id].get("score",1)),pred_id)
 def observed(record):
  return record.get("image_id")==image_id and record.get("prediction_id") in eligible
 fp=min((r for r in diagnostics.get("false_positives",()) if observed(r)),
        key=lambda r:(r.get("ground_truth_id") not in truth_by_id,*order(r["prediction_id"])),default=None)
 matches={r["prediction_id"]:r for r in diagnostics.get("matches",())
          if observed(r) and r.get("ground_truth_id") in truth_by_id and type(r.get("correct_class")) is bool}
 reference=None
 if fp is not None:
  pred_id=fp["prediction_id"]
  reference=truth_by_id.get(fp.get("ground_truth_id"))
 else:
  tp=min((pid for pid,r in matches.items() if r["correct_class"] is True),key=order,default=None)
  pred_id=min(eligible,key=order) if tp is None else tp
 matched=matches.get(pred_id)
 diagnostic_reference=(fp is not None and reference is not None and matched is None and
                       fp.get("kind")!="wrong_class_matched")
 if matched is not None:
  reference=truth_by_id[matched["ground_truth_id"]]
 kept=gt[:limit-1]
 if reference is not None and reference not in kept:
  kept=gt[:limit-2]+[reference]
 return kept,[eligible[pred_id]],fp is None and matched is None,diagnostic_reference


def _svg_sensitive_axis(start,span,extent,short_start,short_span):
 lo,hi=max(0.,start),min(extent,start+span)
 if hi>lo:
  rounded=float(short_start)
  short_lo,short_hi=max(0.,rounded),min(extent,rounded+float(short_span))
  tolerance=(hi-lo)/8
  if short_hi<=short_lo or abs(short_lo-lo)>tolerance or abs(short_hi-hi)>tolerance:
   return repr(start),repr(span)
 return short_start,short_span


def _graphic(im,gt,preds,gfmt,pfmt,states,gs,floor,diagnostics=None):
 w,ht=im["width"],im["height"]
 label=f'{im["id"]} · {w} × {ht}'
 elems=['<div class="frame"><div class="cap">'+h(label)+'</div><svg aria-label="'+h(label)+'" role="img" viewBox="0 0 '+n(w)+' '+n(ht)+'" preserveAspectRatio="xMidYMid meet">','<title>'+h(label)+'</title>']
 total=len(gt)+sum(float(p.get("score",1))>=floor for p in preds);limit=120
 sampled=(len(gt)>=limit and total>len(gt) and
          gfmt in ("coco_xywh","yolo_cxcywh") and pfmt in ("coco_xywh","yolo_cxcywh"))
 unknown=False
 if sampled:
  gt,preds,unknown,has_diagnostic_reference=_sample_starved_frame(im["id"],gt,preds,diagnostics or {},floor,limit)
 shown=0
 for pred,items,fmt in [(False,gt,gfmt),(True,preds,pfmt)]:
  for item in items:
   if shown>=limit:break
   if pred and float(item.get("score",1))<floor:continue
   box=_box(item,fmt,w,ht)
   if not box:continue
   x,y,bw,bh=box; key=(im["id"],item["id"]); state=states.get(key,"未列出") if pred else gs.get(key,"标注")
   if pred and unknown:state="未列出"
   col=("#72b8ff" if state=="匹配正确" else "#b3a2ce" if state=="未列出" else "#ffbb72") if pred else "#77f4ce"
   tag=f'{"预测" if pred else "标注"} {item["id"]} · {item["label"]} · {state}'
   dash=' stroke-dasharray="5 4"' if pred else ''
   sx,sy,sw,sh=n(x),n(y),n(bw),n(bh)
   # For an unclipped normal axis with start < 10^5 spans, .8g
   # rounding moves an endpoint by much less than one eighth of its span.
   if not (bw>=1e-100 and 0<=x<bw*1e5 and x+bw<=w):
    sx,sw=_svg_sensitive_axis(x,bw,w,sx,sw)
   if not (bh>=1e-100 and 0<=y<bh*1e5 and y+bh<=ht):
    sy,sh=_svg_sensitive_axis(y,bh,ht,sy,sh)
   elems.append('<rect fill="none" vector-effect="non-scaling-stroke" stroke-width="2.2" stroke="'+col+'"'+dash+' x="'+sx+'" y="'+sy+'" width="'+sw+'" height="'+sh+'"><title>'+h(tag)+'</title></rect>');shown+=1
 elems.append('</svg>')
 if sampled:
  note='本图框较多，部分显示（最多 '+str(limit)+' 个）；请查原始数据。'
  if has_diagnostic_reference:note+='诊断参考不是配对。'
  elems.append('<small>'+note+'</small>')
 elif total>limit:elems.append('<small>仅绘制本图前 '+str(limit)+' 个框；请查原始数据。</small>')
 return ''.join(elems)+'</div>'
def render_report(payload,result):
 """Build a UTF-8 standalone report. Never contacts hosts or embeds source images."""
 parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'"><title>框检 · 检测审计报告</title><style>'+CSS+'</style><body><main><header><div class="kicker">BOXCHECK / DETECTION AUDIT</div><h1>框检 · 检测审计报告</h1><p>沿着一次预测，查看它和哪个标注匹配，以及判定为什么改变。</p><small>本地离线报告 · 框位置来自输入坐标，不包含原图 · 不使用模型重新判分</small></header>']
 th=result.get("iou_threshold",payload.get("iou_threshold",.5));floor=result.get("confidence_threshold",payload.get("confidence_threshold",0))
 machine_threshold=result.get("iou_threshold")
 imgs=payload["images"]; imlook={i['id']:i for i in imgs}; gt=defaultdict(list)
 for row in payload['ground_truth']:gt[row['image_id']].append(row)
 parts.append(f'<p class="note">输入 {len(imgs)} 张图，{len(payload["ground_truth"])} 个标注，{len(result["runs"])} 组预测。IoU 阈值 {h(th)}，置信度阈值 {h(floor)}。下列数字是固定阈值诊断，不是 mAP。</p>')
 inruns={q['name']:q for q in payload["runs"]}
 for k,run in enumerate(result["runs"],1):
  ir=inruns[run['name']];pred=defaultdict(list)
  for row in ir['predictions']:pred[row['image_id']].append(row)
  parts.append('<section class="run"><div class="kicker">RUN / '+str(k).zfill(2)+'</div><h2>'+h(run['name'])+'</h2>')
  a,b=(run['rules'][r] for r,_ in RULES)
  parts.append(tbl(('匹配规则','正确 TP','误报 FP','漏检 FN','精确率','召回率'),[(name,r['counts']['tp'],r['counts']['fp'],r['counts']['fn'],pct(r['metrics']['precision']),pct(r['metrics']['recall'])) for (_,name),r in zip(RULES,(a,b))]))
  def mapping(rule):
   diagnostics=rule['diagnostics']
   known={(e["image_id"],e["prediction_id"]):(e.get("ground_truth_id"), "正确" if e.get("correct_class") else "错类") for e in diagnostics['matches']}
   if diagnostics.get('omitted',{}).get('matches',0)>0:
    # A retained wrong_class_matched FP explicitly records a real pair.
    # Overlap-only FPs and misses do not supply a pairing here.
    ids={}
    for e in diagnostics['false_positives']:
     if e.get("kind")!="wrong_class_matched":continue
     im,pid,gid=e["image_id"],e["prediction_id"],e.get("ground_truth_id")
     if (im,pid) in known or gid is None:continue
     if im not in ids:
      ids[im]=({r["id"] for r in gt.get(im,())},{r["id"] for r in pred.get(im,())})
     ground_ids,pred_ids=ids[im]
     if gid in ground_ids and pid in pred_ids:known[im,pid]=(gid,"错类")
   return known
  am,bm=mapping(a),mapping(b);changes=[];uncertain=[]
  a_cut,b_cut=(r['diagnostics'].get('omitted',{}).get('matches',0)>0 for r in (a,b))
  def txt(match,cut):
   if match is None:return "配对明细已截断，无法确认" if cut else "无配对记录"
   return str(match[0])+" · "+match[1]
  for key in sorted(set(am)|set(bm)):
   left,right=am.get(key),bm.get(key)
   if left!=right:
    target=uncertain if (left is None and a_cut) or (right is None and b_cut) else changes
    target.append((key[0],key[1],txt(left,a_cut),txt(right,b_cut)))
  changes.extend(uncertain)
  parts.append('<h3>同一预测，换规则后</h3>')
  if changes:parts.append(tbl(('图像','预测 ID','类别优先','不看类别'),changes[:80]))
  else:parts.append('<p class="muted">在已返回的配对明细内，没有观察到匹配对象或类别判定变化。</p>')
  if any(any(x.get('diagnostics',{}).get('omitted',{}).values()) for x in (a,b)):parts.append('<small>原始明细被截断：此比较仅供定位可见样本，“无配对记录”不等于没有配对。</small>')
  if len(changes)>80:parts.append('<small>变化列表仅展示前 80 条。</small>')
  for i,(rule_key,name) in enumerate(RULES):
   rule=run['rules'][rule_key];dg=rule['diagnostics'];c=rule['counts'];m=rule['metrics']
   parts.append('<details class="rule"'+(' open' if not i else '')+'><summary>'+h(name)+' · 查看框与明细</summary>')
   parts.append('<p class="muted">'+('优先同类的未配对标注；此页展示核心返回的实际配对。' if not i else '先按空间重叠配对，再检查类别。错类配对不等于正确检出。')+'</p><div class="cards">')
   for cap,val in [('正确 TP',c.get('tp',0)),('误报 FP',c.get('fp',0)),('漏检 FN',c.get('fn',0)),('F1',pct(m.get('f1')))]:parts.append('<div class="metric"><small>'+cap+'</small><em>'+h(val)+'</em></div>')
   parts.append('</div><h3>坐标视图</h3><div class="legend"><span class="yes">━ 实线：标注</span><span class="pred">┄ 虚线：正确预测</span><span class="warn">┄ 虚线：可见错例</span><span class="neutral">┄ 虚线：未列明细</span></div>')
   states,gs,rows={}, {},[]; errored=set()
   for e in dg['matches']:
    im,p,g=e['image_id'],e['prediction_id'],e['ground_truth_id'];s='匹配正确' if e.get('correct_class') else '匹配但错类'
    states[im,p]=s;gs[im,g]=s
    if not e.get('correct_class'):errored.add(im)
    rows.append((im,s,p,g,e.get('prediction_label','—'),e.get('ground_truth_label','—'),_diagnostic_iou(e['iou'],machine_threshold)))
   for typ,ls in [('误报',dg['false_positives']),('漏检',dg['misses'])]:
    for e in ls:
     im=e['image_id'];p=e.get('prediction_id');g=e.get('ground_truth_id');s=typ+' · '+str(kind(e.get('kind')));errored.add(im)
     if typ=='误报' and p is not None:states[im,p]=s
     if typ=='漏检' and g is not None:gs[im,g]=s
     rows.append((im,s,p or '—',g or '—',e.get('prediction_label','—'),e.get('ground_truth_label','—'),_diagnostic_iou(e['iou'],machine_threshold) if e.get('iou') is not None else '—'))
   ranked=sorted(imlook,key=lambda f:(f not in errored,f))
   ids=ranked[:12]
   if len(ranked)>12 and ids[-1] not in errored:
    # Keep the existing selection unless it would render only empty panels.
    formats=("coco_xywh","yolo_cxcywh")
    draw_gt=payload['ground_truth_format'] in formats
    draw_pred=ir['format'] in formats
    confidence=float(floor)
    def has_boxes(im):
     return ((draw_gt and bool(gt.get(im))) or
             (draw_pred and any(float(row.get("score",1))>=confidence for row in pred.get(im,()))))
    if not any(has_boxes(im) for im in ids):
     replacement=next((im for im in ranked[12:] if has_boxes(im)),None)
     if replacement is not None:ids[-1]=replacement
   parts.append('<div class="gallery">'+''.join(_graphic(imlook[im],gt[im],pred[im],payload['ground_truth_format'],ir['format'],states,gs,float(floor),dg) for im in ids)+'</div>')
   if len(imlook)>12:parts.append('<small>最多展示 12 张，已知错例优先。</small>')
   table_limit=120
   visible=min(len(rows),table_limit)
   heading='框级记录 · '+str(visible)+' 条可见记录'
   if len(rows)>visible:heading+='（本表未显示 '+str(len(rows)-visible)+' 条）'
   parts.append('<details><summary>'+heading+'</summary>')
   if rows:parts.append(tbl(('图像','诊断','预测 ID','标注 ID','预测类','真实类','IoU'),sorted(rows,key=lambda row:(row[1]=='匹配正确',str(row[0]),str(row[2])))[:table_limit]))
   else:parts.append('<p class="muted">此项没有明细。</p>')
   parts.append('<small>最多展示 '+str(table_limit)+' 行。核心明细省略：'+h(sum(dg.get('omitted',{}).values()))+' 条。总数与指标始终取自完整核心计算。</small></details></details>')
  parts.append('</section>')
 parts.append('<footer>BOXCHECK · LOCAL REPORT / 选择另一种规则或展开框级记录，无需网络。</footer></main></body></html>')
 return ''.join(parts)
def _bounded_json_text(path, byte_limit, size_hint):
 limit=byte_limit+1
 first=min(limit,size_hint+1) if size_hint is not None else limit
 with Path(path).open("rb") as stream:
  raw=stream.read(first)
  if len(raw)==first and first<limit:
   # The initial stat controls allocation, not which bytes are accepted.
   tail=stream.read(limit-first)
   if len(raw)+len(tail)>byte_limit:
    raise ValueError("input larger than 12 MB")
   raw+=tail
   del tail
 if len(raw)>byte_limit:
  raise ValueError("input larger than 12 MB")
 # Avoid both the BOM-slice copy and retaining raw during JSON parsing.
 if raw in (b"\xef",b"\xef\xbb"):
  # The prior incremental UTF-8-sig reader treats a partial BOM at EOF as empty.
  text=""
 else:
  text=str(memoryview(raw)[3:],"utf-8") if raw.startswith(b"\xef\xbb\xbf") else raw.decode("utf-8")
 del raw
 if "\r" in text:
  text=IncrementalNewlineDecoder(None,True).decode(text,final=True)
 return text


def load_unique_json(path, *, byte_limit=None, size_hint=None):
 """Read UTF-8 JSON without repeated fields or nonstandard number literals."""
 def unique_object(pairs):
  obj={}
  for key,value in pairs:
   if key in obj:
    raise ValueError(f"duplicate JSON field: {key[:120]!r}")
   obj[key]=value
  return obj

 def reject_constant(_):
  raise ValueError("non-finite JSON literal")

 if byte_limit is not None:
  return json.loads(_bounded_json_text(path,byte_limit,size_hint),
                    object_pairs_hook=unique_object,parse_constant=reject_constant)
 with Path(path).open(encoding='utf-8-sig') as stream:
  return json.load(stream,object_pairs_hook=unique_object,parse_constant=reject_constant)


def protect_report_source(source, source_stat, *outputs, hint="choose a different output path"):
    try:
        source_path = source.resolve(strict=True)
        for output in outputs:
            if output.resolve() == source_path:
                raise ValueError(f'refusing to overwrite input via {output.name}; {hint}')
            try:
                output_stat = output.stat()
            except FileNotFoundError:
                continue
            if os.path.samestat(source_stat, output_stat):
                raise ValueError(f'refusing to overwrite input via {output.name}; {hint}')
    except RuntimeError as exc:
        # Some pathlib versions use RuntimeError for a symbolic-link loop.
        raise ValueError(f'cannot resolve input/output paths: {exc}') from exc

def _same_audit(saved, computed):
 # JSON formatting and key order are immaterial; bool is not a number here.
 if isinstance(computed,dict):
  return (isinstance(saved,dict) and saved.keys()==computed.keys()
          and all(_same_audit(saved[k],v) for k,v in computed.items()))
 if isinstance(computed,list):
  return (isinstance(saved,list) and len(saved)==len(computed)
          and all(_same_audit(a,b) for a,b in zip(saved,computed)))
 if type(computed) in (int,float):
  return type(saved) in (int,float) and saved==computed
 return type(saved) is type(computed) and saved==computed

def main():
 import sys
 from yolo_audit import audit
 parser=argparse.ArgumentParser(description="复核框检输入和审计结果，再生成离线报告")
 parser.add_argument('payload');parser.add_argument('result');parser.add_argument('output')
 a=parser.parse_args()
 output_opened=False
 try:
  payload_path,audit_path,output=map(Path,(a.payload,a.result,a.output))
  for source in (payload_path,audit_path):
   protect_report_source(source,source.stat(),output,
                         hint=f"choose a different output path to protect {source.name}")
  payload,saved=load_unique_json(payload_path),load_unique_json(audit_path)
  computed=audit(payload)
  if not _same_audit(saved,computed):
   raise ValueError("audit result does not match input; regenerate audit.json from this input")
  report=render_report(payload,computed)
  stream=output.open('w',encoding='utf-8',newline='\n')
  output_opened=True  # A successful open may already have truncated the destination.
  with stream:
   stream.write(report)
 except (ValueError,OSError,RecursionError) as exc:
  print('REPORT ERROR: '+ascii(str(exc)),file=sys.stderr)
  if output_opened and isinstance(exc,(OSError,UnicodeError)):
   print('Output may be incomplete. Do not use it; regenerate the report.',file=sys.stderr)
  return 2
 return 0

if __name__=='__main__':raise SystemExit(main())
