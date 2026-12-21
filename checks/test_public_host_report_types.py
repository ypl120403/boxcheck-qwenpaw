"""Exercise the offline verifier CLI with a local, model-free host substitute."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
CASE={
    "images":[{"id":"frame","width":40,"height":40}],
    "ground_truth_format":"coco_xywh",
    "ground_truth":[{"image_id":"frame","id":"gt","label":"object","bbox":[2,3,10,10]}],
    "runs":[{"name":"demo","format":"coco_xywh",
             "predictions":[{"image_id":"frame","id":"p","label":"object","bbox":[2,3,10,10],"score":.9}]}],
}
# Only the external host is substituted. The CLI, real audit, asyncio, response
# JSON round trip, comparison, exit status and stdout all use the real code.
LAUNCHER=r"""
import json
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
from yolo_audit import audit

case, plugin, mutation = sys.argv[1:]
class PluginTestHost:
    def __init__(self, root):
        if mutation.startswith("keys-"):
            (Path(plugin)/"host-started").touch()
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): pass
    async def load(self, path):
        assert path == Path(plugin).resolve()
    async def call_tool(self, name, args):
        assert name == "boxcheck_audit"
        assert args == {"payload": json.loads(Path(case).read_text(encoding="utf-8"))}
        response = audit(args["payload"])
        rule = response["runs"][0]["rules"]["class_first"]
        match = rule["diagnostics"]["matches"][0]
        if mutation == "ones":
            rule["counts"]["tp"] = float(rule["counts"]["tp"])
            match["iou"] = int(match["iou"])
        elif mutation == "count-true":
            assert rule["counts"]["tp"] == 1
            rule["counts"]["tp"] = True
        elif mutation == "match-one":
            assert match["correct_class"] is True
            match["correct_class"] = 1
        elif mutation == "zero-false":
            assert rule["counts"]["fp"] == 0
            rule["counts"]["fp"] = False
        text = json.dumps({"report": response})
        if mutation == "keys-response-top":
            text = '{"report": "test-private-value", '+text[1:]
        elif mutation == "keys-response-nested":
            text=text.replace('"tp": 1', r'"tp": "test-private-value", "\u0074p": 1', 1)
        return SimpleNamespace(is_error=False, content=[SimpleNamespace(text=text)])
name = "qwenpaw.plugins.testing"
module = ModuleType(name)
# The stub supplies local package provenance so the existing 2.3.1 receipt
# assertion still tests the contract without the real SDK.
site = Path(case).parent
relative = Path("qwenpaw/plugins/testing.py")
origin = site / relative
origin.parent.mkdir(parents=True)
origin.touch()
info = site / "qwenpaw-2.3.1.dist-info"
info.mkdir()
(info / "METADATA").write_text("Metadata-Version: 2.1\nName: qwenpaw\nVersion: 2.3.1\n", encoding="utf-8")
(info / "RECORD").write_text(f"{relative.as_posix()},,\n", encoding="utf-8")
sys.path.insert(0, str(site))
module.__file__ = str(origin)
PluginTestHost.__module__ = name
module.PluginTestHost = PluginTestHost
sys.modules[name] = module
sys.argv[:] = ["verify_public_host.py", case, plugin]
runpy.run_path("verify_public_host.py", run_name="__main__")
"""

class TestPublicHostReportTypes(unittest.TestCase):
    def run_verifier(self, mutation, *, raw_case=None, host_started=None):
        with tempfile.TemporaryDirectory() as directory:
            case=Path(directory)/"case.json"
            case.write_text(json.dumps(CASE) if raw_case is None else raw_case,encoding="utf-8")
            result=subprocess.run(
                [sys.executable,"-B","-c",LAUNCHER,str(case),str(case.parent),mutation],
                cwd=ROOT,encoding="utf-8",capture_output=True,check=False)
            if host_started is not None:
                host_started.append((case.parent/"host-started").exists())
            return result

    def test_boolean_numeric_swaps_cannot_pass_public_host_comparison(self):
        for mutation in ("count-true","match-one","zero-false"):
            with self.subTest(mutation=mutation):
                result=self.run_verifier(mutation)
                self.assertEqual((result.returncode,result.stdout),(1,""))
                self.assertIn("Host result differs from offline calculation",result.stderr)

    def test_real_report_and_equivalent_int_float_spellings_pass(self):
        for mutation in ("none","ones"):
            with self.subTest(mutation=mutation):
                result=self.run_verifier(mutation)
                self.assertEqual((result.returncode,result.stderr),(0,""))
                self.assertEqual(json.loads(result.stdout),{
                    "same_as_offline":True,"tool":"boxcheck_audit","images":1,
                    "ground_truth":1,"runs":1,"host":"QwenPaw 2.3.1 PluginTestHost",
                    "is_real_language_model":False})


    def test_repeated_input_fields_fail_before_starting_the_host(self):
        normal=json.dumps(CASE)
        for raw in (
            '{"iou_threshold": 0.9, "iou_threshold": 0.5, '+normal[1:],
            normal.replace('"label": "object"',
                           r'"label": "test-private-value", "\u006cabel": "object"',1),
            '{"test-private-key": 1, "test-private-key": 1, '+normal[1:],
        ):
            with self.subTest(raw=raw):
                started=[]
                result=self.run_verifier("keys-payload",raw_case=raw,host_started=started)
                self.assertEqual((result.returncode,result.stdout),(1,""))
                self.assertIn("payload JSON: duplicate JSON field",result.stderr)
                self.assertNotIn("test-private",result.stderr)
                self.assertEqual(started,[False])

    def test_repeated_host_response_fields_cannot_pass_consistency(self):
        for mutation in ("keys-response-top","keys-response-nested"):
            with self.subTest(mutation=mutation):
                started=[]
                result=self.run_verifier(mutation,host_started=started)
                self.assertEqual((result.returncode,result.stdout),(1,""))
                self.assertIn("host response JSON: duplicate JSON field",result.stderr)
                self.assertNotIn("test-private",result.stderr)
                self.assertEqual(started,[True])
