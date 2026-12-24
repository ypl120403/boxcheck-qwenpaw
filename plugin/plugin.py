"""QwenPaw local diagnostic: validates structured JSON, never opens user paths."""
import json

from qwenpaw.plugins import PluginContext
from qwenpaw.plugins.tools import ToolContext, ToolResult, ToolSpec

from .yolo_audit import AuditInputError, audit
from .workbench import Workbenches, answer_review


def _obj(properties, required):
    return {"type":"object","properties":properties,"required":required,"additionalProperties":False}

def _arr(item,maximum):
    return {"type":"array","items":item,"maxItems":maximum}

def _fmt():
    return {"type":"string","enum":["coco_xywh","yolo_cxcywh"],"description":"coco_xywh = absolute top-left x,y,width,height; yolo_cxcywh = normalized center x,y,width,height."}

def _text():
    return {"type":"string","minLength":1,"maxLength":120}

def _prob():
    return {"type":"number","minimum":0,"maximum":1}

def _box(pred):
    fields={"id":_text(),"image_id":_text(),"label":_text(),"bbox":{"type":"array","items":{"type":"number"},"minItems":4,"maxItems":4}}
    if pred: fields["score"]=_prob()
    return _obj(fields,list(fields))

def _schema():
    image=_obj({"id":_text(),"width":{"type":"integer","minimum":1},"height":{"type":"integer","minimum":1}},["id","width","height"])
    run=_obj({"name":_text(),"format":_fmt(),"predictions":_arr(_box(True),256)},["name","format","predictions"])
    return _obj({"payload":_obj({"images":_arr(image,32),"ground_truth_format":_fmt(),"ground_truth":_arr(_box(False),256),"runs":_arr(run,4),"iou_threshold":{"type":"number","exclusiveMinimum":0,"maximum":1},"confidence_threshold":_prob()},["images","ground_truth","ground_truth_format","runs"])},["payload"])

def _out(body, error=False):
    return ToolResult.text(json.dumps(body,ensure_ascii=False,allow_nan=False,separators=(",",":")),is_error=error)

async def handle(_call: ToolContext, arguments: dict) -> ToolResult:
    if not isinstance(arguments,dict) or set(arguments)!={"payload"} or not isinstance(arguments["payload"],dict):
        return _out({"error":"invalid_arguments","message":"Supply a single payload JSON object, not a file path."},True)
    data=arguments["payload"]
    try:
        if len(json.dumps(data,ensure_ascii=True,allow_nan=False))>200000:
            return _out({"error":"limit_exceeded","message":"Use smaller batches: payload exceeds the tool limit."},True)
        for k,n in (("images",32),("ground_truth",256),("runs",4)):
            if isinstance(data.get(k),list) and len(data[k])>n:
                return _out({"error":"limit_exceeded","message":f"{k} allows up to {n}."},True)
        for run in data.get("runs",[]) if isinstance(data.get("runs"),list) else []:
            if isinstance(run,dict) and isinstance(run.get("predictions"),list) and len(run["predictions"])>256:
                return _out({"error":"limit_exceeded","message":"A run permits up to 256 predictions."},True)
        result=audit(data)
    except (AuditInputError,ValueError,TypeError,RecursionError) as exc:
        return _out({"error":"invalid_payload","message":str(exc)[:300]},True)
    return _out({"report":result})

class Plugin:
    def __init__(self):
        self.workbenches=Workbenches()

    async def open_workbench(self, call: ToolContext, arguments: dict) -> ToolResult:
        if not isinstance(arguments,dict) or set(arguments)-{"example"} or ("example" in arguments and (not isinstance(arguments["example"],str) or arguments["example"] not in ("01","02","03"))):
            return _out({"error":"invalid_arguments","message":"Choose no arguments, or example 01/02/03. No file paths."},True)
        try:
            url=self.workbenches.open(call)
            if "example" in arguments:url+="#example="+arguments["example"]
            return _out({"workbench_url":url,"scope":"local browser only; select files there; do not paste private data into chat"})
        except (ValueError,ImportError,OSError) as exc:
            return _out({"error":"workbench_unavailable","message":str(exc)[:200]},True)

    async def close_workbench(self, call: ToolContext, arguments: dict) -> ToolResult:
        if arguments!={}:return _out({"error":"invalid_arguments"},True)
        try:return _out({"closed":self.workbenches.close(call)})
        except ValueError as exc:return _out({"error":"invalid_session","message":str(exc)},True)

    async def evidence_answer(self, call: ToolContext, arguments: dict) -> ToolResult:
        try:
            if not isinstance(arguments,dict) or not {"receipt","kind"}.issubset(arguments) or set(arguments)-{"receipt","kind","run","box_id"}:
                raise ValueError("必须提供本次报告的对话凭据和问题类型。")
            with self.workbenches.lock:
                entry=self.workbenches.entries.get(self.workbenches.key(call))
                receipt=entry[0].session.receipt if entry else None
            if not receipt or arguments["receipt"]!=receipt[0]:
                raise ValueError("缺少有效报告凭据或凭据已失效，不能计算，请在本地工作台重新导入并授权摘要。")
            answer=answer_review(receipt[1],arguments["kind"],arguments.get("run"),arguments.get("box_id"))
            return _out({"answer":answer,"receipt":receipt[0]})
        except (ValueError,KeyError,TypeError) as exc:
            return _out({"error":"missing_evidence","answer":str(exc)},True)

    async def evidence_item(self, call: ToolContext, arguments: dict) -> ToolResult:
        if not isinstance(arguments,dict) or set(arguments)!={"receipt","run","box_id"}:
            return _out({"error":"missing_evidence","answer":"逐框问题必须提供凭据、预测路名与具体框号。"},True)
        return await self.evidence_answer(call,dict(arguments,kind="item"))

    def register(self, context: PluginContext) -> None:
        # Runtime resources belong to the activated SDK generation, not the
        # declaration-only registration window.
        if hasattr(context,"on_activate"):
            def activate(active):
                active.resources.defer(self.workbenches.close_all,"boxcheck workbench shutdown")
            context.on_activate(activate)
        context.register_tool(ToolSpec(name="boxcheck_open_workbench",description="打开本地框检工作台。用户说体验示例时传可选 example：01 消失蓝方块、02 交错色框、03 缺文件拒算；打开返回链接即加载。否则不传参数，保留本机 COCO/YOLO 导入。不得传文件路径或数据。",input_schema=_obj({"example":{"type":"string","enum":["01","02","03"]}},[]),handler=self.open_workbench,enabled=True))
        context.register_tool(ToolSpec(name="boxcheck_close_workbench",description="Only close after the user explicitly asks to close and revokes report consent in the browser. Never close during an evidence question.",input_schema=_obj({},[]),handler=self.close_workbench,enabled=True))
        context.register_tool(ToolSpec(name="boxcheck_evidence_answer",description="查询已授权报告的总指标、漏检变化、Rule-Flip 和确定性建议。answer 是可直接展示的完整最终中文答案；逐字引用 answer，不改写、不增删、不编造其他事实。人工标注未改；建议不是已证实原因。不论凭据是否有效都实际调用工具验证，无凭据传空字符串。逐框问题用 boxcheck_evidence_item。",input_schema=_obj({"receipt":{"type":"string"},"kind":{"type":"string","enum":["summary","changes"]}},["receipt","kind"]),handler=self.evidence_answer,enabled=True))
        context.register_tool(ToolSpec(name="boxcheck_evidence_item",description="查询某一路的一个明确预测框或人工标注框：为什么错误、是否正确、与哪个标注或预测匹配、重复框对应谁。三个参数全部必须传：receipt 是 bx-凭据；run 是精确路名（如 A 或 B）；box_id 是精确框号（如 pred:00002）。answer 是可直接展示的完整最终中文答案；逐字复制 answer，禁止改写、增删或添加其他框、NMS 执行、模型能力等任何新事实。重复框计为 FP，不是 TP；预测框之间不是匹配关系。",input_schema=_obj({"receipt":{"type":"string"},"run":{"type":"string"},"box_id":{"type":"string"}},["receipt","run","box_id"]),handler=self.evidence_item,enabled=True))
        context.register_tool(ToolSpec(name="boxcheck_audit",description="Compare target-detection predictions to human-provided labels at fixed thresholds. Explain only numerical evidence in the returned report. Does not train, detect, guess coordinate formats, open file paths, or compute full COCO mAP.",input_schema=_schema(),handler=handle,enabled=True))
plugin=Plugin()

