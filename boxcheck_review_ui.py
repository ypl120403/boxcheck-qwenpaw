"""Private, loopback-only browser entry for BoxCheck's existing native importers and visual report."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from html import escape
import secrets
import tempfile
import webbrowser
from .yolo_audit import audit
from .boxcheck_visual_review import RULES, MAX_PHOTO_BYTES, _png, _jpeg

from .boxcheck_import_coco import convert_coco
from .boxcheck_import_yolo import build_payload, _label_file
from .boxcheck_visual_review import build_review, load_photo, to_html, rule_flip_text, diagnostic_advice

ASSETS=Path(__file__).resolve().parent/"review_ui"
BODY_LIMIT=48*1024*1024
KIND={"synthetic":"内置合成图（非真实照片）","calibration":"标定图","original":"用户确认的原始照片","unverified":"用户所选图片（身份未确认）"}


def _pairs(items):
    result={}
    for k,v in items:
        if k in result:
            raise ValueError("JSON 含重复字段，未打开报告")
        result[k]=v
    return result


def _constant(_value):
    raise ValueError("JSON 含非标准常量，未打开报告")


def parse(text):
    if not isinstance(text,str):
        raise ValueError("预期 UTF-8 JSON 文本")
    return json.loads(text,object_pairs_hook=_pairs,parse_constant=_constant)


def _labels(root,files):
    if not isinstance(files,list) or len(files)>2000:
        raise ValueError("标签文件清单无效")
    root.mkdir()
    seen=set()
    for item in files:
        if not isinstance(item,list) or len(item)!=2 or not isinstance(item[1],str):
            raise ValueError("无效的标签文件记录")
        name,text=item
        parts=_label_file(name,"uploaded .txt")
        key="/".join(parts).casefold()
        if key in seen:
            raise ValueError("重复的标签文件路径")
        seen.add(key)
        path=root.joinpath(*parts)
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("非法标签路径")
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as file:
            file.write(text.encode("utf-8"))
    return root


def photo_dims(data):
    if len(data)>MAX_PHOTO_BYTES: raise ValueError("原图超过 5 MiB")
    if data.startswith(b"\x89PNG\r\n\x1a\n"): return _png(data)
    if data.startswith(b"\xff\xd8"): return _jpeg(data)
    raise ValueError("必须选择完整 PNG 或 JPEG")


def decode_picture(value):
    if not isinstance(value,str) or not value or len(value)>((MAX_PHOTO_BYTES+2)//3)*4:
        raise ValueError("图片内容为空或超过 5 MiB；未回退为无图")
    data=base64.b64decode(value,validate=True)
    photo_dims(data)
    return data


def import_case(request,directory):
    mode=request.get("mode")
    a,b=request.get("before"),request.get("after")
    if mode in ("coco","yolo") and (not isinstance(a,str) or not isinstance(b,str) or not a.strip() or not b.strip() or a==b):
        raise ValueError("请为基准、候选预测分别指定不同的名称")
    if mode=="demo":
        payload=parse((ASSETS.parent/"examples"/"demo.json").read_text(encoding="utf-8"))
    elif mode=="case":
        payload=parse(request.get("payload"))
    elif mode=="coco":
        payload=convert_coco(parse(request.get("gt")),{a:parse(request.get("a")),b:parse(request.get("b"))})
    elif mode=="yolo":
        manifest=directory/"manifest.json"
        raw=request.get("manifest")
        if not isinstance(raw,str): raise ValueError("缺少 YOLO 图像清单")
        manifest.write_bytes(raw.encode("utf-8"))
        gt=_labels(directory/"gt",request.get("gt"))
        pa=_labels(directory/"a",request.get("a"))
        pb=_labels(directory/"b",request.get("b"))
        payload=build_payload(manifest,gt,[(a,pa),(b,pb)])
    else: raise ValueError("不支持所选导入格式")
    if not isinstance(payload,dict) or payload.get("ground_truth") is None:
        raise ValueError("缺少人工标注；不能比较新漏检或修复。")
    return payload


class ReviewSession:
    """One validated, bounded dataset and one optional picture; memory only."""
    def __init__(self):
        self.key=None
        self.payload=None
        self.picture=None
        self.cached=None
        self.receipt=None
        self.sources=[]

    def reset(self):
        self.key=self.payload=self.picture=self.cached=self.receipt=None
        self.sources=[]

    def example(self,name,directory):
        """Load only fixed, packaged synthetic fixture paths using normal importers."""
        self.reset()
        if not isinstance(name,str) or name not in ("01","02","03","03-wrong-size","03-empty"):
            raise ValueError("请选择内置示例 01、02 或 03")
        case=ASSETS.parent/"cases"/{"01":"01-blue","02":"02-cross"}.get(name,"03-empty")
        def read(rel):
            return (case/rel).read_text(encoding="utf-8")
        req={"before":"A","after":"B"}
        if name=="01":
            req.update(mode="coco",gt=read("GT.json"),a=read("A.json"),b=read("B.json"),
                       source_names=["GT.json","A.json","B.json"])
        else:
            label="scene.txt" if name=="02" else "tile.txt"
            def labels(folder):
                file="not-tile.txt" if folder=="missing-GT" else label
                return [[file,read(folder+"/"+file)]]
            req.update(mode="yolo",manifest=read("images.json"),gt=labels("missing-GT" if name=="03" else "GT"),
                       a=labels("A"),b=labels("B"),source_names=["images.json",label])
        try:
            with tempfile.TemporaryDirectory(dir=directory) as scratch:
                p=Path(scratch)
                info=self.bind(req,p)
                picture=case/("wrong-size.png" if name=="03-wrong-size" else "scene.png")
                info.update(self.set_picture({"dataset":info["dataset"],"id":info["images"][0]["id"],
                            "photo":base64.b64encode(picture.read_bytes()).decode("ascii")},p))
                return info
        except Exception:
            self.reset()
            raise

    def bind(self,req,directory):
        self.reset()
        payload=import_case(req,directory)
        audited=audit(payload)
        names=[r["name"] for r in payload["runs"]]
        if len(names)<2: raise ValueError("至少需要两路已有预测才能并排比较")
        self.payload,self.key=payload,secrets.token_urlsafe(18)
        sources=req.get("source_names",[])
        if isinstance(sources,list) and len(sources)<=4:
            self.sources=[name for name in sources if isinstance(name,str) and name.isprintable() and 1<=len(name)<=120 and not any(c in name for c in '/\\:')]
        return dict(dataset=self.key,images=[{k:i[k] for k in ("id","width","height")} for i in payload["images"]],
                    runs=names,iou=audited["iou_threshold"],conf=audited["confidence_threshold"])

    def check(self,req):
        if not self.key or req.get("dataset")!=self.key: raise ValueError("已导入的数据已更换或失效，请重新读取文件")

    def invalidate(self,req):
        self.check(req)
        self.receipt=None
        return {"invalidated":True}

    def set_picture(self,req,directory):
        self.check(req)
        self.receipt=None
        self.picture=None
        image=next((i for i in self.payload["images"] if i["id"]==req.get("id")),None)
        if image is None:raise ValueError("所选图片编号不属于当前案例")
        path=directory/"selected-image"
        path.write_bytes(decode_picture(req.get("photo")))
        result=load_photo(path,image["width"],image["height"])
        self.picture=(secrets.token_urlsafe(12),image["id"],result)
        return {"photo_id":self.picture[0]}

    def view(self,req,directory):
        self.check(req)
        self.receipt=None
        a,b=req.get("before"),req.get("after")
        if type(req.get("reverse")) is not bool:raise ValueError("对调方向无效")
        payload=dict(self.payload)
        for short,long in (("iou","iou_threshold"),("conf","confidence_threshold")):
            if short in req:
                value=req[short]
                if type(value) not in (float,int) or not 0<=value<=1 or short=="iou" and not value:
                    raise ValueError("IoU 须大于 0 且不超过 1；置信度须在 0 到 1 之间")
                payload[long]=value
        rule=req.get("rule",RULES[0])
        opts=(req.get("id"),a,b,rule,payload.get("iou_threshold"),payload.get("confidence_threshold"))
        if self.cached is None or self.cached[0]!=opts:
            self.cached=(opts,build_review(payload,req.get("id"),a,b,rule))
        review=self.cached[1]
        if req["reverse"]:
            review=dict(review,runs=list(reversed(review["runs"])),fixed=review["regressed"],regressed=review["fixed"])
        pic=None
        if "photo_id" in req:
            if not self.picture or (req["photo_id"],req.get("id"))!=self.picture[:2]:
                raise ValueError("原图与本次数据或图号不符，请重新选择")
            pic=self.picture[2]
        # Presentation-only enrichment. The audit kernel, matching and old
        # standalone HTML report remain unchanged.
        review=dict(review,diagnostic_advice=diagnostic_advice(review),rule_flip_text=rule_flip_text(review["rule_flip"]))
        html=to_html(review,pic)
        header='<section style="padding:.75rem;border:1px solid #6fb8c6;border-radius:.5rem;margin:.6rem 0"><strong id="rule-flip">'+escape(rule_flip_text(review["rule_flip"]))+"</strong>"
        if review["diagnostic_advice"]:
            header+='<p id="diagnostic-advice">'+escape(review["diagnostic_advice"])+"</p>"
        html=html.replace("</h1>","</h1>"+header+"</section>",1)
        if pic:
            kind=req.get("kind","unverified")
            if kind not in KIND:raise ValueError("图像来源无效")
            label=(f'{review["width"]}x{review["height"]} 标定图功能预验（待真实照片终核）' if kind=="calibration" else KIND[kind])
            html=html.replace("</h1>","</h1><p><strong>"+label+"</strong></p>",1)
        if req.get("share") is True:
            token="bx-"+secrets.token_hex(8)
            self.receipt=(token,dict(review,sources=tuple(self.sources)))
            html=html.replace("</h1>","</h1><p>对话凭据（仅授权报告摘要）：<code id='chat-receipt'>"+token+"</code>。复制到本次 QwenPaw 对话；改动报告后需重新生成。</p>",1)
        return html


def render(request,directory):
    """Original one-shot API, also accepts an explicitly picture-free request."""
    if not isinstance(request,dict):raise ValueError("缺少导入参数")
    session=ReviewSession()
    req=dict(request,dataset=session.bind(request,directory)["dataset"])
    if "photo" in req: req.update(session.set_picture(req,directory))
    return session.view(req,directory)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass  # Never log uploaded data, local paths, or the session URL.
    def reply(self,status,data=b"",mime="text/plain; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Content-Type-Options","nosniff")
        if mime.startswith("text/html"):
            self.send_header("Content-Security-Policy","default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'self'; frame-src blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)
    def host_ok(self):
        return self.headers.get("Host")==self.server.host
    def do_GET(self):
        prefix=self.server.prefix
        if not self.host_ok() or self.path not in (prefix,prefix+"app.js"): return self.reply(404)
        js=self.path.endswith("app.js")
        self.reply(200,(ASSETS/("app.js" if js else "index.html")).read_bytes(),
                   "text/javascript; charset=utf-8" if js else "text/html; charset=utf-8")
    def do_POST(self):
        action=self.path.removeprefix(self.server.prefix)
        if not self.host_ok() or not self.path.startswith(self.server.prefix) or action not in ("review","import","picture","view","metadata","invalidate","example") or self.headers.get("Origin")!="http://"+self.server.host:
            return self.reply(403)
        if self.headers.get_content_type()!="application/json": return self.reply(415)
        try: n=int(self.headers.get("Content-Length",""))
        except ValueError: return self.reply(411)
        if not 0<n<=BODY_LIMIT:return self.reply(413,"选择的输入超过本机单次 48 MiB 限制".encode())
        try:
            data=self.rfile.read(n)
            if len(data)!=n:raise ValueError("输入不完整")
            with tempfile.TemporaryDirectory(dir=self.server.scratch) as name:
                req=parse(data.decode("utf-8")); directory=Path(name)
                if not isinstance(req,dict):raise ValueError("需要一个 JSON 对象")
                if action=="review":result=render(req,directory)
                elif action=="view":result=self.server.session.view(req,directory)
                elif action=="import":result=self.server.session.bind(req,directory)
                elif action=="example":result=self.server.session.example(req.get("name"),directory)
                elif action=="picture":result=self.server.session.set_picture(req,directory)
                elif action=="invalidate":result=self.server.session.invalidate(req)
                else:
                    width,height=photo_dims(decode_picture(req.get("photo")))
                    result=dict(width=width,height=height)
                out=(result if isinstance(result,str) else json.dumps(result,ensure_ascii=False)).encode("utf-8")
        except (ValueError,KeyError,TypeError,RecursionError,UnicodeError,OSError) as e:
            return self.reply(422,str(e).encode("utf-8","replace"))
        self.reply(200,out,"text/html; charset=utf-8" if action in ("review","view") else "application/json; charset=utf-8")


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--scratch",type=Path,help="authorized private writable scratch directory")
    args.add_argument("--open-browser",action="store_true",help="open the local review home in your browser")
    a=args.parse_args()
    if a.scratch is not None and not a.scratch.is_dir():args.error("--scratch must already exist and be private")
    with HTTPServer(("127.0.0.1",0),Handler) as srv:
        srv.host=f"127.0.0.1:{srv.server_port}"
        srv.prefix="/"+secrets.token_urlsafe(24)+"/"
        srv.scratch=a.scratch.resolve() if a.scratch is not None else None
        srv.session=ReviewSession()
        print(f"http://{srv.host}{srv.prefix}",flush=True)
        if a.open_browser:
            try:webbrowser.open(f"http://{srv.host}{srv.prefix}")
            except (OSError,webbrowser.Error):pass
        try:srv.serve_forever()
        except KeyboardInterrupt:pass


if __name__=="__main__":main()
