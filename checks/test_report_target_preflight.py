"""Reject a statically invalid report target before writing either artifact."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
OLD_AUDIT = b'{"previous_audit":true}\n'
OLD_REPORT = b"previous HTML"


class ReportTargetPreflight(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.audit = self.folder / "audit.json"
        self.html = self.folder / "report.html"

    def run_demo(self, out=None):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "run_demo.py"), "--out",
             str(self.folder if out is None else out)],
            cwd=self.folder,
            capture_output=True,
            check=False,
        )

    def assert_rejected(self, result, target):
        self.assertEqual(result.returncode, 2, (result.stdout, result.stderr))
        self.assertFalse(result.stdout)
        self.assertIn(target.encode("ascii"), result.stderr)
        self.assertNotIn(b"Traceback", result.stderr)

    def test_directory_second_target_does_not_replace_existing_audit(self):
        self.audit.write_bytes(OLD_AUDIT)
        self.html.mkdir()
        sentinel = self.html / "keep.txt"
        sentinel.write_bytes(b"inside existing directory")
        result = self.run_demo()
        self.assert_rejected(result, "report.html")
        self.assertEqual(self.audit.read_bytes(), OLD_AUDIT)
        self.assertEqual(sentinel.read_bytes(), b"inside existing directory")
        self.assertEqual({x.name for x in self.folder.iterdir()}, {"audit.json", "report.html"})

    def test_invalid_second_target_does_not_create_audit(self):
        self.html.mkdir()
        result = self.run_demo()
        self.assert_rejected(result, "report.html")
        self.assertFalse(self.audit.exists())
        self.assertTrue(self.html.is_dir())

    def test_invalid_first_target_does_not_replace_existing_report(self):
        self.audit.mkdir()
        self.html.write_bytes(OLD_REPORT)
        result = self.run_demo()
        self.assert_rejected(result, "audit.json")
        self.assertEqual(self.html.read_bytes(), OLD_REPORT)

    def test_file_cannot_be_the_output_directory(self):
        wrong_out = self.folder / "wrong-out"
        wrong_out.write_bytes(b"not a folder")
        result = self.run_demo(wrong_out)
        self.assert_rejected(result, "wrong-out")
        self.assertEqual(wrong_out.read_bytes(), b"not a folder")

    def test_normal_report_files_can_be_regenerated(self):
        self.audit.write_bytes(OLD_AUDIT)
        self.html.write_bytes(OLD_REPORT)
        result = self.run_demo()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("runs", json.loads(self.audit.read_bytes()))
        self.assertIn(b"<!doctype html>", self.html.read_bytes())

    @unittest.skipIf(os.name == "nt", "Windows link-to-directory replacement is not assumed")
    def test_replacement_does_not_follow_a_destination_symlink_to_directory(self):
        other = self.folder / "other"
        other.mkdir()
        sentinel = other / "keep.txt"
        sentinel.write_bytes(b"do not follow destination link")
        try:
            self.html.symlink_to(other, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"test symbolic link unavailable: {exc}")
        result = self.run_demo()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.html.is_symlink())
        self.assertIn(b"<!doctype html>", self.html.read_bytes())
        self.assertEqual(sentinel.read_bytes(), b"do not follow destination link")
