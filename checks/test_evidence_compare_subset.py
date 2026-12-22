"""Strict-subset compare avoids unrelated matching, not input validation."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import boxcheck_evidence
from checks.test_cross_run_pair_budget import nominal_pairs, specimen
import yolo_audit

ROOT=Path(__file__).resolve().parents[1]
MODES=("class_first","class_agnostic")


def query(rule,runs):
    return dict(action="compare",rule=rule,runs=list(runs))


def small():
    bounds=[10,10,15,15]
    truth=dict(id="g",image_id="i",label="square",bbox=bounds)
    return dict(images=[dict(id="i",width=100,height=100)],ground_truth_format="coco_xywh",
                ground_truth=[truth],runs=[dict(name=f"run-{j}",format="coco_xywh",predictions=[
                    dict(id=f"p-{j}",image_id="i",bbox=bounds,label="square" if j%2==0 else "other",
                         score=.90)]) for j in range(8)])


def at_cap():
    payload=specimen()
    a,b=payload["runs"]
    original=a["predictions"]
    a["predictions"]=original[:125]
    b["predictions"]=b["predictions"][:125]
    skipped=original[125:]+[dict(row,id="extra-"+row["id"]) for row in original[:375]]
    skip=dict(name="skip",format="coco_xywh",predictions=skipped)
    later=[dict(name=f"unused-{j}",format="coco_xywh",predictions=[]) for j in range(5)]
    payload["runs"]=[a,skip,b,*later]
    payload["confidence_threshold"]=.25
    edge=dict(id="filtered-edge",image_id="b",label="square",bbox=[1,500,1,1],
              score=math.nextafter(.25,0.))
    skipped.append(edge)
    return payload,edge,later[-1]["predictions"]


class TestEvidenceSubsetCompare(unittest.TestCase):
    def test_only_requested_runs_and_rule_are_matched_but_all_selected_stays_full(self):
        names=["run-7","run-0"]
        expected=[dict(name=names[0],counts=dict(tp=0,fp=1,fn=1)),
                  dict(name=names[1],counts=dict(tp=1,fp=0,fn=0))]
        for mode in MODES:
            with self.subTest(rule=mode):
                payload=small()
                with (patch.object(yolo_audit,"_edges",wraps=yolo_audit._edges) as edges,
                      patch.object(yolo_audit,"_calc",wraps=yolo_audit._calc) as calc):
                    result=boxcheck_evidence.resolve(payload,query(mode,names))
                self.assertEqual(result["runs"],expected)
                self.assertEqual([entry.args[1][0].id for entry in edges.call_args_list],["p-0","p-7"])
                self.assertEqual([entry.args[5] for entry in calc.call_args_list],[mode,mode])

        payload=small()
        payload["runs"]=[payload["runs"][0],payload["runs"][7]]
        with (patch.object(yolo_audit,"_edges",wraps=yolo_audit._edges) as edges,
              patch.object(yolo_audit,"_calc",wraps=yolo_audit._calc) as calc):
            result=boxcheck_evidence.resolve(payload,query("class_first",names))
        self.assertEqual(result["runs"],expected)
        self.assertEqual(edges.call_count,2)
        self.assertEqual([entry.args[5] for entry in calc.call_args_list],list(MODES)*2)

    def test_real_cli_budgets_confidence_and_late_validation_before_unknown_names(self):
        payload,edge,late=at_cap()
        self.assertEqual(nominal_pairs(payload),(62_500,375_501,62_500,0,0,0,0,0))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            case,request=root/"case.json",root/"request.json"
            def run(names):
                case.write_text(json.dumps(payload),encoding="utf-8")
                request.write_text(json.dumps(query("class_agnostic",names)),encoding="utf-8")
                return subprocess.run([sys.executable,"-B",str(ROOT/"boxcheck_evidence.py"),str(case),
                                       str(request)],cwd=ROOT,encoding="utf-8",capture_output=True,check=False)
            actual=run(["run-2","run-1"])
            self.assertEqual((actual.returncode,actual.stderr),(0,""))
            self.assertEqual(json.loads(actual.stdout)["runs"],[
                dict(name=name,counts=dict(tp=0,fp=125,fn=1001)) for name in ("run-2","run-1")])

            # The low score does not excuse a malformed row in an omitted run;
            # it still wins over UNKNOWN_RUN because case validation goes first.
            late.append(dict(id="bad-unselected",image_id="a",label="square",bbox=[1,1,0,1],score=.1))
            malformed=run(["missing","run-1"])
            self.assertEqual((malformed.returncode,malformed.stdout),(2,""))
            self.assertIn("runs[7].predictions[0].bbox: width and height must be positive",malformed.stderr)

            # Raising one confidence by one ULP now spends an additional 501
            # pairs. This earlier cap error wins over both the later bad row
            # and the unknown run, even though the edge itself is unselected.
            edge["score"]=.25
            limit=run(["missing","run-1"])
            self.assertEqual((limit.returncode,limit.stdout),(2,""))
            self.assertIn("pair budget 500000 exceeded across runs",limit.stderr)
            self.assertNotIn("runs[7]",limit.stderr)
