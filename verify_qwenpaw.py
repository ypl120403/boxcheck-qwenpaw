"""Use QwenPaw's actual plugin loader, registry and tool dispatch. No LLM call."""
import asyncio, json, tempfile, sys
from pathlib import Path
from qwenpaw.plugins.testing import PluginTestHost

async def main():
    plugin_path = Path(sys.argv[1] if len(sys.argv) > 1 else "plugin").resolve()
    p = {"images":[{"id":"i","width":64,"height":64}],"ground_truth_format":"coco_xywh","ground_truth":[{"id":"g","image_id":"i","label":"marker","bbox":[8,8,12,15]}],"runs":[{"name":"demo","format":"coco_xywh","predictions":[{"id":"p","image_id":"i","label":"marker","bbox":[8,8,12,15],"score":0.9},{"id":"p2","image_id":"i","label":"marker","bbox":[8,8,12,15],"score":0.7}]}]}
    with tempfile.TemporaryDirectory(prefix="boxcheck-host-") as wd:
        async with PluginTestHost(Path(wd)) as host:
            await host.load(plugin_path)
            res = await host.call_tool("boxcheck_audit", {"payload":p})
            if res.is_error:
                raise AssertionError(res)
            counts = json.loads(res.content[0].text)["report"]["runs"][0]["rules"]["class_first"]["counts"]
            if (counts["tp"],counts["fp"],counts["duplicates"],counts["fn"]) != (1,1,1,0):
                raise AssertionError(counts)
            print(json.dumps({"host":"QwenPaw PluginTestHost","tool":"boxcheck_audit","expected":[1,1,1,0],"actual":[counts[k] for k in ("tp","fp","duplicates","fn")],"keys":["tp","fp","duplicates","fn"],"ok":True}))
if __name__ == "__main__": asyncio.run(main())
