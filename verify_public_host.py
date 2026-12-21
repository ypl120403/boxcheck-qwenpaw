"""Replay COCO8 through the official QwenPaw runtime tool dispatcher, without an LLM."""
import argparse
import asyncio
import json
import tempfile
from pathlib import Path

from qwenpaw.plugins.testing import PluginTestHost
from html_report import _same_audit
from yolo_audit import audit


async def verify(payload_path, plugin_path):
    payload=json.loads(payload_path.read_text(encoding="utf-8"))
    expected=audit(payload)
    with tempfile.TemporaryDirectory(prefix="boxcheck-coco8-") as root:
        async with PluginTestHost(Path(root)) as host:
            await host.load(plugin_path)
            response=await host.call_tool("boxcheck_audit",{"payload":payload})
            if response.is_error:
                raise RuntimeError(f"plugin returned error: {response.content}")
            body=json.loads(response.content[0].text)
            if not _same_audit(body["report"],expected):
                raise RuntimeError("Host result differs from offline calculation")
            print(json.dumps({"same_as_offline":True,"tool":"boxcheck_audit","images":len(payload["images"]),
                              "ground_truth":len(payload["ground_truth"]),"runs":len(payload["runs"]),
                              "host":"QwenPaw 2.3.1 PluginTestHost","is_real_language_model":False},
                             ensure_ascii=False))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("payload",type=Path)
    ap.add_argument("plugin",type=Path)
    a=ap.parse_args()
    asyncio.run(verify(a.payload,a.plugin.resolve()))
