"""Targeted frame evidence is not limited to the report's first 120 rows."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from boxcheck_evidence import EvidenceError, resolve
from yolo_audit import audit

ROOT = Path(__file__).resolve().parents[1]
RULES = ("class_first", "class_agnostic")


def crowded(two_images=False):
    images = ["frame-first", "frame-last"] if two_images else ["frame-last"]
    gt, predictions = [], []
    for i in range(121):
        image = images[-1 if i == 120 else 0]
        box = [i*3+1, 0, 2, 2]
        gt.append(dict(id=f"g{i:03}", image_id=image, label="dot", bbox=box))
        predictions.append(dict(id=f"p{i:03}", image_id=image, label="dot", bbox=box, score=.9))
    predictions.append(dict(predictions[-1], id="duplicate", score=.5))
    predictions.append(dict(predictions[-1], id="excluded", score=.1))
    return dict(images=[dict(id=name, width=400, height=12) for name in images],
                ground_truth_format="coco_xywh", ground_truth=gt,
                runs=[dict(name="A", format="coco_xywh", predictions=predictions)],
                iou_threshold=.5, confidence_threshold=.25)


def select(*predictions, rule="class_first", image="frame-last"):
    return dict(action="explain", rule=rule,
                frames=[dict(run="A", image_id=image, prediction_id=p) for p in predictions])


class TargetedEvidence(unittest.TestCase):
    def test_121st_correct_match_is_independently_queryable_in_one_or_two_images(self):
        for two in (False, True):
            p = crowded(two)
            for rule in RULES:
                with self.subTest(two=two, rule=rule):
                    regular = audit(p)["runs"][0]["rules"][rule]
                    self.assertEqual(regular["counts"]["tp"], 121)
                    self.assertEqual(len(regular["diagnostics"]["matches"]), 120)
                    self.assertEqual(regular["diagnostics"]["omitted"]["matches"], 1)
                    r = resolve(p, select("p120", rule=rule))["frames"][0]
                    self.assertEqual((r["kind"], r["ground_truth_id"], r["iou"], r["occupied_by"]),
                                     ("true_positive", "g120", 1, None))

    def test_actual_duplicate_owner_can_be_reported_when_its_row_is_omitted(self):
        for two in (False, True):
            p = crowded(two)
            for rule in RULES:
                with self.subTest(two=two, rule=rule):
                    rows = resolve(p, select("duplicate", "p120", rule=rule))["frames"]
                    self.assertEqual([r["prediction_id"] for r in rows], ["duplicate", "p120"])
                    self.assertEqual((rows[0]["kind"], rows[0]["ground_truth_id"], rows[0]["iou"],
                                      rows[0]["occupied_by"]), ("duplicates", "g120", 1, "p120"))
                    self.assertIn("p120", rows[0]["reason"])

    def test_121st_false_positive_yields_real_evidence_without_guessing(self):
        p = crowded()
        for i, row in enumerate(p["runs"][0]["predictions"][:121]):
            row["bbox"] = [i*3+1, 5, 2, 2]
        for rule in RULES:
            with self.subTest(rule=rule):
                regular = audit(p)["runs"][0]["rules"][rule]["diagnostics"]
                self.assertEqual(len(regular["false_positives"]), 120)
                self.assertEqual(regular["omitted"]["false_positives"], 1)
                r = resolve(p, select("p120", rule=rule))["frames"][0]
                self.assertEqual((r["kind"], r["ground_truth_id"], r["iou"], r["occupied_by"]),
                                 ("background", None, None, None))

    def test_still_rejects_missing_wrong_image_excluded_and_too_many_queries(self):
        p = crowded(True)
        cases = [("UNKNOWN_PREDICTION", select("not-present")),
                 ("UNKNOWN_PREDICTION", select("p120", image="frame-first")),
                 ("EXCLUDED_BY_CONFIDENCE", select("excluded")),
                 ("INVALID_REQUEST", select(*[f"p{i:03}" for i in range(17)]))]
        for code, query in cases:
            with self.subTest(code=code), self.assertRaises(EvidenceError) as failed:
                resolve(p, query)
            self.assertEqual(failed.exception.code, code)
        with patch("yolo_audit.MAX_DETAIL", 0), self.assertRaises(EvidenceError) as failed:
            resolve(p, select("p120"))
        self.assertEqual(failed.exception.code, "EVIDENCE_UNAVAILABLE")

    def test_bounds_are_still_enforced_before_computation(self):
        p = crowded()
        original = p["ground_truth"][0]
        p["ground_truth"] = [dict(original, id=f"g{i}") for i in range(501)]
        original = p["runs"][0]["predictions"][0]
        p["runs"][0]["predictions"] = [dict(original, id=f"p{i}") for i in range(1000)]
        with self.assertRaises(EvidenceError) as failed:
            resolve(p, select("p999"))
        self.assertEqual(failed.exception.code, "INVALID_CASE")
        self.assertIn("pair budget", str(failed.exception))

    def test_incomplete_selected_record_does_not_invent_true_positive(self):
        p = crowded()
        invalid = {("A", "frame-last", "p120"): ({"ground_truth_id": "g120", "iou": 1}, None)}
        with patch("boxcheck_evidence.audit_selected_predictions", return_value=(audit(p), invalid)):
            with self.assertRaises(EvidenceError) as failed:
                resolve(p, select("p120"))
        self.assertEqual(failed.exception.code, "EVIDENCE_UNAVAILABLE")

    def test_public_cli_resolves_both_records_without_replacing_case(self):
        case = crowded(True)
        with tempfile.TemporaryDirectory() as d:
            casefile, request = Path(d) / "case.json", Path(d) / "query.json"
            raw = json.dumps(case).encode()
            casefile.write_bytes(raw)
            request.write_text(json.dumps(select("duplicate","p120")),encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-B", str(ROOT / "boxcheck_evidence.py"), str(casefile), str(request)],
                capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([(row["prediction_id"],row["occupied_by"]) for row in json.loads(result.stdout)["frames"]],
                             [("duplicate","p120"),("p120",None)])
            self.assertEqual(casefile.read_bytes(),raw)
