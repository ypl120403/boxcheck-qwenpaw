"""QwenPaw local diagnostic: validates structured JSON, never opens user paths."""
import json

from qwenpaw.plugins import PluginContext
from qwenpaw.plugins.tools import ToolContext, ToolResult, ToolSpec

from .yolo_audit import AuditInputError, audit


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
    def register(self, context: PluginContext) -> None:
        context.register_tool(ToolSpec(name="boxcheck_audit",description="Compare target-detection predictions to human-provided labels at fixed thresholds. Explain only numerical evidence in the returned report. Does not train, detect, guess coordinate formats, open file paths, or compute full COCO mAP.",input_schema=_schema(),handler=handle,enabled=True))
plugin=Plugin()

