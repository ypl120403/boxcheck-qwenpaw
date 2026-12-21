import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
ENTRY=ROOT/"boxcheck_preflight.py"
EXAMPLE=ROOT/"examples"/"preview"/"synthetic-case.json"


def example():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


class PreflightCli(unittest.TestCase):
    def invoke(self,folder,*,payload=None,source=None):
        folder=Path(folder)
        inp=folder/"in.json"
        out=folder/"preflight.html"
        inp.write_text(source if source is not None else json.dumps(payload),encoding="utf-8")
        cmd=[sys.executable,"-X","utf8",str(ENTRY),"--case",str(inp),"--out",str(out),"--json"]
        got=subprocess.run(cmd,cwd=folder,capture_output=True,encoding="utf-8",timeout=10)
        self.assertTrue(out.is_file(),got.stderr)
        self.assertEqual(inp.read_text(encoding="utf-8"),
                         source if source is not None else json.dumps(payload))
        return got,json.loads(got.stdout),out.read_text(encoding="utf-8")

    def test_public_synthetic_passes_without_predictions_in_output(self):
        with TemporaryDirectory() as tmp:
            r,d,html=self.invoke(tmp,payload=example())
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(d["status"],"ready")
            self.assertEqual(d["summary"],{"images":1,"ground_truth":2,"prediction_runs":2})
            self.assertRegex(d["input_sha256"],r"^[a-f0-9]{64}$")
            self.assertIn("可以进入框检",html)
            self.assertNotIn("synthetic-preview-001",html)
            self.assertNotIn("a-dup",html)

    def test_multiple_missing_parts_reported_and_no_case_scores(self):
        with TemporaryDirectory() as tmp:
            r,d,html=self.invoke(tmp,payload={})
            self.assertEqual(r.returncode,2)
            self.assertEqual(d["status"],"blocked")
            self.assertEqual({x["code"] for x in d["issues"]},
                             {"MISSING_IMAGES","MISSING_GROUND_TRUTH","MISSING_PREDICTIONS"})
            self.assertIn("不能判断漏检",html)
            self.assertNotIn("input_sha256",d)
            self.assertNotIn("<table",html)

    def test_explicit_empty_target_scene_warns_but_is_valid(self):
        p=example()
        p["ground_truth"]=[]
        with TemporaryDirectory() as tmp:
            r,d,html=self.invoke(tmp,payload=p)
            self.assertEqual(r.returncode,0)
            self.assertEqual(d["status"],"ready_with_warning")
            self.assertEqual(d["summary"]["ground_truth"],0)
            self.assertEqual(d["issues"][0]["code"],"EXPLICIT_EMPTY_GROUND_TRUTH")
            self.assertIn("请确认这批图片确实没有目标",html)

    def test_zero_prediction_boxes_are_valid_not_missing_runs(self):
        p=example()
        for run in p["runs"]:
            run["predictions"]=[]
        with TemporaryDirectory() as tmp:
            r,d,_=self.invoke(tmp,payload=p)
            self.assertEqual(r.returncode,0)
            self.assertEqual(d["status"],"ready")

    def test_bad_coordinates_report_engine_location(self):
        p=example()
        p["runs"][0]["predictions"][0]["bbox"]=[-7,10,10,10]
        with TemporaryDirectory() as tmp:
            r,d,html=self.invoke(tmp,payload=p)
            self.assertEqual(r.returncode,2)
            self.assertEqual(d["issues"][0]["code"],"INVALID_COORDINATES")
            self.assertIn("runs[0].predictions[0].bbox",html)

    def test_duplicate_keys_and_nan_rejected_as_invalid_json(self):
        for source in ('{"images": [], "images": []}', '{"ground_truth": NaN}'):
            with self.subTest(source=source), TemporaryDirectory() as tmp:
                r,d,_=self.invoke(tmp,source=source)
                self.assertEqual(r.returncode,2)
                self.assertEqual(d["issues"][0]["code"],"INVALID_JSON")

    def test_refuses_to_overwrite_selected_input(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"input.json"
            original=json.dumps(example())
            p.write_text(original,encoding="utf-8")
            cmd=[sys.executable,"-X","utf8",str(ENTRY),"--case",str(p),"--out",str(p)]
            got=subprocess.run(cmd,encoding="utf-8",capture_output=True,timeout=10)
            self.assertEqual(got.returncode,2)
            self.assertEqual(p.read_text(encoding="utf-8"),original)

    def test_oversized_input_is_rejected_with_report(self):
        with TemporaryDirectory() as tmp:
            r,d,_=self.invoke(tmp,source=" "*200001)
            self.assertEqual(r.returncode,2)
            self.assertEqual(d["issues"][0]["code"],"INPUT_TOO_LARGE")
