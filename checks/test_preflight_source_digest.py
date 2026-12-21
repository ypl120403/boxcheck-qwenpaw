import codecs
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "boxcheck_preflight.py"
EXAMPLE = ROOT / "examples" / "preview" / "synthetic-case.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


class TestPreflightSourceDigest(unittest.TestCase):
    def invoke(self, directory, raw):
        source = directory / "synthetic-private-filename.json"
        output = directory / "readiness.html"
        source.write_bytes(raw)
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(ENTRY), "--case", str(source),
             "--out", str(output), "--json"],
            capture_output=True, encoding="utf-8", timeout=10,
        )
        self.assertTrue(output.is_file(), proc.stderr)
        html = output.read_text(encoding="utf-8")
        self.assertEqual(source.read_bytes(), raw)
        for body in (proc.stdout, proc.stderr, html):
            self.assertNotIn(str(source), body)
            self.assertNotIn(source.name, body)
        return proc.returncode, json.loads(proc.stdout), html

    def test_same_parsed_case_keeps_content_digest_and_distinguishes_file_bytes(self):
        case = json.loads(EXAMPLE.read_bytes())
        case["runs"][0]["name"] = "中文路线"
        pretty = (json.dumps(case, ensure_ascii=False, indent=2) + "\n").encode()
        compact = json.dumps(case, ensure_ascii=True, separators=(",", ":")).encode()
        bom = codecs.BOM_UTF8 + compact
        expected_content = digest(json.dumps(case, ensure_ascii=False, allow_nan=False,
                                             sort_keys=True, separators=(",", ":")).encode())
        distinct = set()
        with tempfile.TemporaryDirectory() as d:
            for form, raw in (("pretty", pretty), ("compact", compact), ("bom", bom)):
                with self.subTest(form=form):
                    rc, report, html = self.invoke(Path(d), raw)
                    self.assertEqual((rc, report["status"]), (0, "ready"))
                    self.assertEqual(report["input_sha256"], expected_content)
                    self.assertEqual(report.get("source_file_sha256"), digest(raw))
                    self.assertIn("原始文件字节 SHA-256", html)
                    self.assertIn("规范化 JSON SHA-256", html)
                    self.assertIn(digest(raw), html)
                    self.assertIn(expected_content, html)
                    distinct.add(report["source_file_sha256"])
        self.assertEqual(len(distinct), 3)

    def test_only_success_or_warning_contains_both_digests(self):
        case = json.loads(EXAMPLE.read_bytes())
        case["ground_truth"] = []
        raw_warning = (json.dumps(case) + "\n").encode()
        with tempfile.TemporaryDirectory() as d:
            rc, warning, html = self.invoke(Path(d), raw_warning)
            self.assertEqual((rc, warning["status"]), (0, "ready_with_warning"))
            self.assertIn("input_sha256", warning)
            self.assertEqual(warning.get("source_file_sha256"), digest(raw_warning))
            self.assertIn("原始文件字节 SHA-256", html)
            for bad in (b"{}", b"not a JSON", b" " * 200001):
                with self.subTest(length=len(bad)):
                    rc, blocked, html = self.invoke(Path(d), bad)
                    self.assertEqual((rc, blocked["status"]), (2, "blocked"))
                    self.assertEqual(set(blocked), {"status", "issues"})
                    self.assertNotIn("原始文件字节 SHA-256", html)
                    self.assertNotIn("规范化 JSON SHA-256", html)
