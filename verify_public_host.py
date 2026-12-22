"""Replay COCO8 through the official QwenPaw runtime tool dispatcher, without an LLM."""
import argparse
import asyncio
import json
import re
import sys
import tempfile
from importlib import metadata
from pathlib import Path

from qwenpaw.plugins.testing import PluginTestHost
from html_report import _same_audit
from yolo_audit import audit


def _host_version():
    """Only name a distribution version that accounts for the loaded class."""
    module=sys.modules.get(PluginTestHost.__module__)
    origin=getattr(module,"__file__",None)
    if origin is None:
        return "unknown"
    try:
        source=Path(origin)
        resolved=source.resolve(strict=True)
        found=None
        for distribution in metadata.distributions(name="qwenpaw"):
            for entry in distribution.files or ():
                if entry.name!=source.name or Path(distribution.locate_file(entry)).resolve()!=resolved:
                    continue
                version=distribution.version
                if not isinstance(version,str) or not re.fullmatch(r"[vV]?[0-9][A-Za-z0-9!+._-]*",version):
                    return "unknown"
                if found is not None and found!=version:
                    return "unknown"
                found=version
                break
        if found is not None:
            return found
    except (metadata.PackageNotFoundError,OSError,RuntimeError,TypeError,ValueError):
        pass
    return "unknown"


def _load_without_duplicates(text, phase):
    def unique_object(pairs):
        obj={}
        for key,value in pairs:
            if key in obj:
                raise RuntimeError(f"{phase}: duplicate JSON field")
            obj[key]=value
        return obj
    def reject_constant(_token):
        raise RuntimeError(f"{phase}: nonstandard numeric JSON constant")
    return json.loads(text,object_pairs_hook=unique_object,parse_constant=reject_constant)


async def verify(payload_path, plugin_path):
    payload=_load_without_duplicates(payload_path.read_text(encoding="utf-8"),"payload JSON")
    expected=audit(payload)
    with tempfile.TemporaryDirectory(prefix="boxcheck-coco8-") as root:
        async with PluginTestHost(Path(root)) as host:
            await host.load(plugin_path)
            response=await host.call_tool("boxcheck_audit",{"payload":payload})
            if response.is_error:
                raise RuntimeError(f"plugin returned error: {response.content}")
            body=_load_without_duplicates(response.content[0].text,"host response JSON")
            if not _same_audit(body["report"],expected):
                raise RuntimeError("Host result differs from offline calculation")
            print(json.dumps({"same_as_offline":True,"tool":"boxcheck_audit","images":len(payload["images"]),
                              "ground_truth":len(payload["ground_truth"]),"runs":len(payload["runs"]),
                              "host":f"QwenPaw {_host_version()} PluginTestHost","is_real_language_model":False},
                             ensure_ascii=False))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("payload",type=Path)
    ap.add_argument("plugin",type=Path)
    a=ap.parse_args()
    asyncio.run(verify(a.payload,a.plugin.resolve()))
