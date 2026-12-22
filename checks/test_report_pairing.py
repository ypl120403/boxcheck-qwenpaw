"""A standalone report must not mix new positions with old audit results."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from html_report import render_report
from yolo_audit import audit

ROOT = Path(__file__).resolve().parents[1]


def three_matches():
    def box(i, prefix):
        return {"id": f"{prefix}{i}", "image_id": "same-image", "label": "marker",
                "bbox": [i*20+5, 10, 10, 10]}

    return {"images": [{"id": "same-image", "width": 100, "height": 80}],
            "ground_truth_format": "coco_xywh", "ground_truth": [box(i, "gt") for i in range(3)],
            "runs": [{"name": "same-run", "format": "coco_xywh",
                      "predictions": [dict(box(i, "p"), score=.9) for i in range(3)]}]}


class ReportPairing(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.data = self.folder / "input.json"
        self.stored = self.folder / "audit.json"
        self.out = self.folder / "report.html"
        self.payload = three_matches()
        self.correct = audit(self.payload)
        self.save(self.data, self.payload)
        self.save(self.stored, self.correct)

    @staticmethod
    def save(path, value):
        path.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False), encoding="utf-8-sig")

    def run_cli(self):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "html_report.py"),
             str(self.data), str(self.stored), str(self.out)],
            cwd=self.folder, capture_output=True, check=False,
        )

    def assert_rejected(self, run, message):
        self.assertEqual(run.returncode, 2, (run.stdout, run.stderr))
        self.assertFalse(run.stdout)
        self.assertIn(message, run.stderr)
        self.assertNotIn(b"Traceback", run.stderr)

    def test_same_ids_and_frame_new_boxes_must_not_render_stale_counts(self):
        for p in self.payload["runs"][0]["predictions"]:
            p["bbox"][1] = 50
        self.save(self.data, self.payload)
        old = self.correct["runs"][0]["rules"]["class_first"]["counts"]["tp"]
        new = audit(self.payload)["runs"][0]["rules"]["class_first"]["counts"]["tp"]
        self.assertEqual((old, new), (3, 0))
        run = self.run_cli()
        self.assert_rejected(run, b"audit result does not match input")
        self.assertFalse(self.out.exists())

    def test_same_counts_but_stale_box_level_iou_must_not_replace_report(self):
        self.out.write_bytes(b"previous trusted report\n")
        self.payload["runs"][0]["predictions"][0]["bbox"][0] += 1
        self.save(self.data, self.payload)
        previous = self.correct["runs"][0]["rules"]["class_first"]
        new = audit(self.payload)["runs"][0]["rules"]["class_first"]
        self.assertEqual(previous["counts"], new["counts"])
        self.assertNotEqual(previous["diagnostics"]["matches"], new["diagnostics"]["matches"])
        self.assert_rejected(self.run_cli(), b"audit result does not match input")
        self.assertEqual(self.out.read_bytes(), b"previous trusted report\n")

    def test_stored_result_must_match_other_rule_and_preserve_boolean_types(self):
        for change in ("agnostic-only", "true-instead-of-one"):
            altered = deepcopy(self.correct)
            agnostic = altered["runs"][0]["rules"]["class_agnostic"]
            if change == "agnostic-only":
                agnostic["diagnostics"]["matches"][1]["ground_truth_label"] = "not the actual class"
            else:
                self.assertEqual(agnostic["metrics"]["precision"], 1)
                agnostic["metrics"]["precision"] = True
            self.save(self.stored, altered)
            with self.subTest(change=change):
                self.assert_rejected(self.run_cli(), b"audit result does not match input")
                self.assertFalse(self.out.exists())

    def test_valid_old_json_with_different_key_order_and_number_format(self):
        old = deepcopy(self.correct)
        rule = old["runs"][0]["rules"]["class_first"]
        rule["counts"]["tp"] = 3.0
        rule["metrics"]["precision"] = 1
        self.save(self.stored, old)
        run = self.run_cli()
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stderr, b"")
        self.assertEqual(self.out.read_text(encoding="utf-8"), render_report(self.payload, self.correct))

    def test_damaged_source_or_result_gives_clean_error_before_writing(self):
        self.out.write_bytes(b"trusted original\n")
        for path, good, broken in ((self.data, self.payload, b"\xff"),
                                   (self.stored, self.correct, b'{"runs":')):
            with self.subTest(path=path.name):
                path.write_bytes(broken)
                try:
                    self.assert_rejected(self.run_cli(), b"REPORT ERROR:")
                    self.assertEqual(self.out.read_bytes(), b"trusted original\n")
                finally:
                    self.save(path,good)
