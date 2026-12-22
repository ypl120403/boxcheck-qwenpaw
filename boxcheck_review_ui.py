"""Private, loopback-only browser entry for BoxCheck's existing native importers and visual report."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import secrets
import tempfile

from boxcheck_import_coco import convert_coco
from boxcheck_import_yolo import build_payload, _label_file
from boxcheck_visual_review import build_review, load_photo, to_html

ASSETS=Path(__file__).resolve().parent/"review_ui"
BODY_LIMIT=48*1024*1024
KIND={"calibration":"标定图","original":"用户确认的原始照片","unverified":"用户所选图片（身份未确认）"}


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


def render(request,directory):
    if not isinstance(request,dict): raise ValueError("缺少导入参数")
    mode=request.get("mode")
    for field in ("id","before","after","kind","photo"):
        if not isinstance(request.get(field),str) or not request[field]:
            raise ValueError("缺少必要参数："+field)
    a,b=request["before"],request["after"]
    if a==b or request["kind"] not in KIND or type(request.get("reverse")) is not bool:
        raise ValueError("两个路名必须不同，且必须选择有效方向与图片来源")
    if mode=="case":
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
    before,after=(b,a) if request["reverse"] else (a,b)
    review=build_review(payload,request["id"],before,after)
    encoded=request["photo"]
    if len(encoded)>((5*1024*1024+2)//3)*4: raise ValueError("图片超过 5 MiB")
    image=directory/"selected-image"
    image.write_bytes(base64.b64decode(encoded,validate=True))
    photo=load_photo(image,review["width"],review["height"])
    if request["kind"]=="calibration":
        label=f'{review["width"]}x{review["height"]} 标定图功能预验（待真实照片终核）'
    else:
        label=KIND[request["kind"]]
    return to_html(review,photo).replace("</h1>","</h1><p><strong>"+label+"</strong></p>",1)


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
        if not self.host_ok() or self.path!=self.server.prefix+"review" or self.headers.get("Origin")!="http://"+self.server.host:
            return self.reply(403)
        if self.headers.get_content_type()!="application/json": return self.reply(415)
        try: n=int(self.headers.get("Content-Length",""))
        except ValueError: return self.reply(411)
        if not 0<n<=BODY_LIMIT:return self.reply(413,"选择的输入超过本机单次 48 MiB 限制".encode())
        try:
            data=self.rfile.read(n)
            if len(data)!=n:raise ValueError("输入不完整")
            with tempfile.TemporaryDirectory(dir=self.server.scratch) as name:
                out=render(parse(data.decode("utf-8")),Path(name)).encode("utf-8")
        except (ValueError,KeyError,TypeError,RecursionError,UnicodeError,OSError) as e:
            return self.reply(422,str(e).encode("utf-8","replace"))
        self.reply(200,out,"text/html; charset=utf-8")


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--scratch",type=Path,required=True,help="authorized private writable scratch directory")
    a=args.parse_args()
    if not a.scratch.is_dir():args.error("--scratch must already exist and be private")
    with HTTPServer(("127.0.0.1",0),Handler) as srv:
        srv.host=f"127.0.0.1:{srv.server_port}"
        srv.prefix="/"+secrets.token_urlsafe(24)+"/"
        srv.scratch=a.scratch.resolve()
        print(f"http://{srv.host}{srv.prefix}",flush=True)
        try:srv.serve_forever()
        except KeyboardInterrupt:pass


if __name__=="__main__":main()
