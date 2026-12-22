import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ENTRY = Path(__file__).resolve().parents[1] / "boxcheck_evidence.py"


class TestEvidenceConfidencePrecision(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.case_path = Path(t.name)/"case.json"
        self.request_path = Path(t.name)/"request.json"

    def cli(self, score, threshold, *, rule="class_first", run="A"):
        box = dict(id="candidate", image_id="image", label="square", bbox=[0,0,2,2])
        case = dict(images=[dict(id="image", width=8, height=8)], ground_truth_format="coco_xywh",
                    ground_truth=[dict(box,id="truth")], confidence_threshold=threshold,
                    runs=[dict(name=name, format="coco_xywh",predictions=[dict(box,score=score)])
                          for name in ("A", "B")])
        request = dict(action="explain",rule=rule,frames=[
            dict(run=run,image_id="image",prediction_id="candidate")])
        self.case_path.write_text(json.dumps(case),encoding="utf-8")
        self.request_path.write_text(json.dumps(request),encoding="utf-8")
        return subprocess.run([sys.executable, "-B", "-X", "utf8", str(ENTRY),
                               str(self.case_path), str(self.request_path)], capture_output=True,
                              encoding="utf-8", timeout=10)

    def displayed_threshold(self, proc):
        self.assertEqual((proc.returncode,proc.stdout),(2,""))
        self.assertIn("EXCLUDED_BY_CONFIDENCE",proc.stderr)
        match = re.search(r"低于当前阈值 ([^，]+)，",proc.stderr)
        self.assertIsNotNone(match,proc.stderr)
        return match.group(1)

    def test_next_float_margin_is_visible_at_normal_and_tiny_thresholds(self):
        for score in (.5, 1e-300):
            threshold = math.nextafter(score,math.inf)
            for rule in ("class_first", "class_agnostic"):
                for run in ("A","B"):
                    with self.subTest(score=score,rule=rule,run=run):
                        got=self.displayed_threshold(self.cli(score,threshold,rule=rule,run=run))
                        self.assertEqual(float(got).hex(),threshold.hex())
                        self.assertGreater(float(got),score)

    def test_equality_passes_and_existing_roundtripping_labels_stay_short(self):
        for rule in ("class_first","class_agnostic"):
            for run in ("A","B"):
                with self.subTest(rule=rule,run=run):
                    threshold=math.nextafter(.5,math.inf)
                    proc=self.cli(threshold,threshold,rule=rule,run=run)
                    self.assertEqual(proc.returncode,0,proc.stderr)
                    frame,=json.loads(proc.stdout)["frames"]
                    self.assertEqual((frame["kind"],frame["confidence"]),("true_positive",threshold))
        self.assertEqual(self.displayed_threshold(self.cli(.2,.25)),"0.25")
        self.assertEqual(self.displayed_threshold(self.cli(.5,1.0)),"1")
        smallest=math.nextafter(0,math.inf)
        self.assertEqual(self.displayed_threshold(self.cli(0,smallest)),format(smallest,"g"))
