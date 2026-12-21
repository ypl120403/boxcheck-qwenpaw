"""Only the offline Explain CLI may omit unrelated image matching work."""
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, TextIOWrapper
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import boxcheck_evidence as evidence
from checks.test_cross_run_pair_budget import specimen
import yolo_audit as core

ROOT=Path(__file__).resolve().parents[1]
MODES=("class_first","class_agnostic")


def image_case(large=True):
    def row(key,image,box=(10,10,14,14),**extra):
        return dict(id=key,image_id=image,label="cell",bbox=list(box),**extra)
    images=[dict(id=x,width=100,height=100) for x in ("frame-a","frame-b","unused")]
    truth=[row("gt-"+name,name) for name in ("frame-a","frame-b")]
    truth += [row(f"gt-unused-{j}","unused",(20,20,4,4)) for j in range(250 if large else 5)]
    runs=[]
    for name in ("A","B"):
        image="frame-"+name.lower()
        rows=[row("target",image,score=.6),row("unqueried-owner-"+name,image,score=.95)]
        rows += [row(f"unused-{j}","unused",(50,50,4,4),score=.8)
                 for j in range(150 if large else 5)]
        runs.append(dict(name=name,format="coco_xywh",predictions=rows))
    return dict(images=images,ground_truth_format="coco_xywh",ground_truth=truth,runs=runs,
                confidence_threshold=.25,iou_threshold=.5)


def query(mode="class_first"):
    return dict(action="explain",rule=mode,frames=[
        dict(run="B",image_id="frame-b",prediction_id="target"),
        dict(run="A",image_id="frame-a",prediction_id="target")])


class TestEvidenceCliImageProjection(unittest.TestCase):
    def write_request(self,folder,data,request):
        p,q=Path(folder)/"case.json",Path(folder)/"request.json"
        p.write_text(json.dumps(data),encoding="utf-8-sig")
        q.write_text(json.dumps(request),encoding="utf-8-sig")
        return str(p),str(q)

    def test_cli_projects_only_other_images_preserving_selected_survivors_and_rule(self):
        data=image_case()
        for mode in MODES:
            with self.subTest(rule=mode), tempfile.TemporaryDirectory() as d:
                request=query(mode)
                with patch.object(core,"_edges",wraps=core._edges) as public_edges:
                    legacy=evidence.resolve(data,request)
                self.assertEqual([len(c.args[1]) for c in public_edges.call_args_list],[152,152])
                args=self.write_request(d,data,request)
                raw_out,raw_err=BytesIO(),BytesIO()
                stdout,stderr=(TextIOWrapper(raw,encoding="utf-8") for raw in (raw_out,raw_err))
                with (patch.object(core,"_edges",wraps=core._edges) as edges,
                      patch.object(core,"_calc",wraps=core._calc) as calc,
                      redirect_stdout(stdout),redirect_stderr(stderr)):
                    self.assertEqual(evidence.main(args),0)
                self.assertEqual(raw_err.getvalue(),b"")
                result=json.loads(raw_out.getvalue())
                self.assertEqual(result,legacy)
                self.assertEqual([(r["run"],r["kind"],r["occupied_by"],r["iou"]) for r in result["frames"]],
                                 [("B","duplicates","unqueried-owner-B",1.0),
                                  ("A","duplicates","unqueried-owner-A",1.0)])
                self.assertEqual([len(c.args[1]) for c in edges.call_args_list],[2,2])
                self.assertEqual([len(c.args[0]) for c in edges.call_args_list],[1,1])
                self.assertEqual([c.args[5] for c in calc.call_args_list],[mode,mode])

    def test_cli_exact_nominal_budget_and_full_input_error_precedence_apply_before_hint(self):
        data=specimen()
        data["confidence_threshold"]=.25
        a,b=data["runs"]
        # nominal 500000, or 500501 once a single prediction becomes eligible.
        a["predictions"].append(dict(a["predictions"][0],id="filtered",image_id="b",
                                     score=math.nextafter(.25,0.)))
        request=dict(action="explain",rule="class_first",frames=[
            dict(run=b["name"],image_id="b",prediction_id="p-0")])
        with tempfile.TemporaryDirectory() as d:
            def call():
                args=self.write_request(d,data,request)
                return subprocess.run([sys.executable,"-B",str(ROOT/"boxcheck_evidence.py"),*args],
                                      capture_output=True,check=False)
            exact=call()
            self.assertEqual((exact.returncode,exact.stdout),(2,b""))
            self.assertIn(b"UNKNOWN_PREDICTION:",exact.stderr)
            malformed=dict(b["predictions"][0],id="malformed-unrequested-frame",bbox=[0,0,0,1],score=.1)
            b["predictions"].append(malformed)
            bad=call()
            self.assertEqual((bad.returncode,bad.stdout),(2,b""))
            self.assertIn(b"runs[1].predictions[500].bbox: width and height must be positive",bad.stderr)
            # The same malformed row is now later than the second route's
            # full-budget failure, so the budget is the first error instead.
            b["predictions"].pop()
            data["runs"].append(dict(name="later",format="coco_xywh",predictions=[malformed]))
            a["predictions"][-1]["score"]=.25
            limit=call()
            self.assertEqual((limit.returncode,limit.stdout),(2,b""))
            self.assertIn(b"pair budget 500000 exceeded across runs",limit.stderr)
            self.assertNotIn(b"runs[2]",limit.stderr)
