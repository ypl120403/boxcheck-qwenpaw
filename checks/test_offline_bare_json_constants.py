import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "run_demo.py"
HTML = ROOT / "html_report.py"
FIXTURE = ROOT / "examples" / "demo.json"
META_KEY = b'"SYNTHETIC_METADATA_MARKER"'


def with_metadata(original, value):
    trimmed = original.rstrip()
    assert trimmed.endswith(b"}")
    return trimmed[:-1] + b"," + META_KEY + b":" + value + b"}\n"


def call(entry, *args):
    return subprocess.run([sys.executable, "-B", "-X", "utf8", str(entry), *map(str, args)],
                          capture_output=True, check=False, timeout=10)


class TestOfflineBareConstants(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.case = self.root / "case.json"
        self.valid_data = FIXTURE.read_bytes()
        self.case.write_bytes(self.valid_data)
        self.out = self.root / "demo-reports"
        first = call(DEMO, "--input", self.case, "--out", self.out)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.audit = self.out / "audit.json"
        self.report = self.out / "report.html"
        self.old_audit = self.audit.read_bytes()
        self.old_html = self.report.read_bytes()
        self.standalone = self.root / "standalone.html"
        self.standalone.write_bytes(b"existing standalone report")

    def assert_constant_rejected(self, proc):
        self.assertEqual(proc.returncode, 2, proc.stdout)
        self.assertEqual(proc.stdout, b"")
        self.assertIn(b"non-finite JSON literal", proc.stderr)
        self.assertNotIn(META_KEY.strip(b'"'), proc.stderr)
        self.assertEqual(self.audit.read_bytes(), self.old_audit)
        self.assertEqual(self.report.read_bytes(), self.old_html)
        self.assertEqual(self.standalone.read_bytes(), b"existing standalone report")

    def test_bare_tokens_in_ignored_case_metadata_are_rejected_by_both_clis(self):
        for token in (b"NaN", b"Infinity", b"-Infinity"):
            self.case.write_bytes(with_metadata(self.valid_data, b"[" + token + b"]"))
            with self.subTest(entry="demo", token=token):
                self.assert_constant_rejected(call(DEMO, "--input", self.case, "--out", self.out))
            # Restore known-good output to isolate the standalone reading path.
            self.audit.write_bytes(self.old_audit)
            self.report.write_bytes(self.old_html)
            with self.subTest(entry="html", token=token):
                self.assert_constant_rejected(call(HTML, self.case, self.audit, self.standalone))
            self.standalone.write_bytes(b"existing standalone report")

    def test_saved_audit_is_parsed_strictly_before_pairing(self):
        other_audit = self.root / "saved.json"
        for token in (b"NaN", b"Infinity", b"-Infinity"):
            with self.subTest(token=token):
                raw_saved = with_metadata(self.old_audit, token)
                other_audit.write_bytes(raw_saved)
                self.assert_constant_rejected(call(HTML, self.case, other_audit, self.standalone))
                self.assertEqual(other_audit.read_bytes(), raw_saved)

    def test_quoted_tokens_and_valid_number_grammar_preserve_report_bytes(self):
        meta = b'["NaN","Infinity","-Infinity","\\u004eaN","quoted \\"Infinity\\"",1e-6,1e999]'
        self.case.write_bytes(b"\xef\xbb\xbf" + with_metadata(self.valid_data, meta))
        ready = call(DEMO, "--input", self.case, "--out", self.out)
        self.assertEqual(ready.returncode, 0, ready.stderr)
        self.assertEqual(self.audit.read_bytes(), self.old_audit)
        self.assertEqual(self.report.read_bytes(), self.old_html)
        standalone = call(HTML, self.case, self.audit, self.standalone)
        self.assertEqual(standalone.returncode, 0, standalone.stderr)
        self.assertEqual(self.standalone.read_bytes(), self.old_html)
        self.assertEqual(json.loads(self.old_audit)["schema_version"], "1.0")
