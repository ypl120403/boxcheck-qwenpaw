"""The CLI charges only score-eligible predictions to the nominal pair cap."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from checks.test_cross_run_pair_budget import nominal_pairs, specimen

ROOT=Path(__file__).resolve().parents[1]


class TestCliPairBudgetConfidence(unittest.TestCase):
    def test_next_float_below_floor_passes_at_budget_but_inclusive_floor_rejects(self):
        payload=specimen()
        first,second=payload["runs"]
        first["predictions"].extend(dict(row,id="other-"+row["id"]) for row in second["predictions"])
        payload["runs"]=[first]
        payload["confidence_threshold"]=.5
        self.assertEqual(nominal_pairs(payload),(500_000,))
        added=dict(id="one-score-edge",image_id="b",label="square",bbox=[1,500,1,1],
                   score=math.nextafter(.5,0.))
        first["predictions"].append(added)
        self.assertEqual(nominal_pairs(payload),(500_501,))

        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            source=root/"case.json"
            def run(output):
                source.write_text(json.dumps(payload),encoding="utf-8")
                return subprocess.run(
                    [sys.executable,"-B",str(ROOT/"run_demo.py"),"--input",str(source),"--out",str(output)],
                    cwd=ROOT,capture_output=True,encoding="utf-8",check=False)
            accepted=root/"accepted"
            good=run(accepted)
            self.assertEqual((good.returncode,good.stderr),(0,""),good.stderr)
            self.assertIn("audit.json and report.html generated",good.stdout)
            result=json.loads((accepted/"audit.json").read_text(encoding="utf-8"))
            run_record=result["runs"][0]
            self.assertEqual((result["ground_truth_count"],run_record["predictions_total"],
                              run_record["predictions_kept"]),(1001,1001,1000))
            for rule in run_record["rules"].values():
                c=rule["counts"]
                self.assertEqual((c["tp"],c["fp"],c["fn"]),(0,1000,1001))
            self.assertTrue((accepted/"report.html").is_file())

            # Nothing about the geometry or run changes, only one confidence ULP.
            added["score"]=.5
            rejected=root/"rejected"
            bad=run(rejected)
            self.assertEqual((bad.returncode,bad.stdout),(2,""))
            self.assertIn("pair budget 500000 exceeded across runs",bad.stderr)
            self.assertFalse(rejected.exists())
