"""Ambiguous JSON must not become an ordinary offline audit/report."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from yolo_audit import audit

ROOT = Path(__file__).resolve().parents[1]


def replace_once(text, pattern, replacement):
    altered, count = re.subn(pattern, lambda _: replacement, text, count=1)
    if count != 1:
        raise AssertionError(f"synthetic test must have one {pattern!r}")
    return altered


class DuplicateJsonFields(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.case = self.folder / "input.json"
        self.saved = self.folder / "saved-audit.json"
        self.audit_output = self.folder / "output"
        self.html_output = self.folder / "rendered.html"
        payload = json.loads((ROOT / "examples" / "demo.json").read_bytes())
        payload["images"][0]["id"] = "第一张"
        for gt in payload["ground_truth"]:
            if gt["image_id"] == "01-miss":
                gt["image_id"] = "第一张"
        for run in payload["runs"]:
            for item in run["predictions"]:
                if item["image_id"] == "01-miss":
                    item["image_id"] = "第一张"
        payload["confidence_threshold"] = .25
        self.source = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        self.result = json.dumps(audit(payload), ensure_ascii=False, separators=(",", ":"))
        self.write(self.case, self.source)
        self.write(self.saved, self.result)

    @staticmethod
    def write(path, text):
        path.write_text(text, encoding="utf-8-sig")

    def invoke(self, filename, args):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / filename), *[str(arg) for arg in args]],
            cwd=self.folder, capture_output=True, check=False,
        )

    def runner(self):
        return self.invoke("run_demo.py", ("--input", self.case, "--out", self.audit_output))

    def render(self):
        return self.invoke("html_report.py", (self.case, self.saved, self.html_output))

    def assert_duplicate(self, result, key):
        self.assertEqual(result.returncode, 2, (result.stdout, result.stderr))
        self.assertFalse(result.stdout)
        self.assertIn(b"duplicate JSON field", result.stderr)
        self.assertIn(key, result.stderr)
        self.assertNotIn(b"Traceback", result.stderr)

    def test_runner_rejects_conflicting_top_level_values_without_creating_report_folder(self):
        data = replace_once(self.source, r'"confidence_threshold":0\.25',
                            '"confidence_threshold":0.99,"confidence_threshold":0.25')
        self.write(self.case, data)
        self.assert_duplicate(self.runner(), b"confidence_threshold")
        self.assertFalse(self.audit_output.exists())

    def test_runner_rejects_equal_nested_values_without_replacing_existing_outputs(self):
        box = re.search(r'"bbox":\[[^\]]+\]', self.source).group()
        self.write(self.case, self.source.replace(box, box + "," + box, 1))
        self.audit_output.mkdir()
        siblings = {self.audit_output / "audit.json": b"existing audit",
                    self.audit_output / "report.html": b"existing report"}
        for path, original in siblings.items():
            path.write_bytes(original)
        self.assert_duplicate(self.runner(), b"bbox")
        self.assertEqual({p:p.read_bytes() for p in self.audit_output.iterdir()}, siblings)

    def test_renderer_rejects_escape_equivalent_payload_keys(self):
        data = replace_once(self.source, r'"ground_truth":',
                            r'"ground_\u0074ruth":[],"ground_truth":')
        self.write(self.case, data)
        self.assert_duplicate(self.render(), b"ground_truth")
        self.assertFalse(self.html_output.exists())

    def test_renderer_rejects_escape_equivalent_audit_keys_before_overwriting(self):
        saved = replace_once(self.result, r'"tp":3', r'"t\u0070":999,"tp":3')
        self.write(self.saved, saved)
        self.html_output.write_bytes(b"prior trusted report")
        self.assert_duplicate(self.render(), b"tp")
        self.assertEqual(self.html_output.read_bytes(), b"prior trusted report")

    def test_distinct_objects_may_reuse_keys_in_a_valid_unicode_bom_pair(self):
        result = self.runner()
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.render()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("第一张", self.html_output.read_text(encoding="utf-8"))
        self.assertEqual(self.html_output.read_bytes(), (self.audit_output / "report.html").read_bytes())
