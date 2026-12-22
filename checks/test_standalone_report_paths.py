"""The standalone renderer must preserve both inputs when paths alias."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from yolo_audit import audit


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = (ROOT / "examples" / "demo.json").read_bytes()
RECEIPT = (json.dumps(audit(json.loads(ORIGINAL)), ensure_ascii=False) + "\n").encode("utf-8")


class StandaloneReportPaths(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.case = self.folder / "case.json"
        self.saved = self.folder / "stored-audit.json"
        self.old = self.folder / "older-report.html"
        self.case.write_bytes(ORIGINAL)
        self.saved.write_bytes(RECEIPT)
        self.old.write_bytes(b"existing unrelated report")

    def render(self, output, case=None, saved=None):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "html_report.py"),
             str(self.case if case is None else case), str(self.saved if saved is None else saved), str(output)],
            cwd=self.folder,
            capture_output=True,
            check=False,
        )

    def assert_protected(self, result, protected):
        self.assertEqual(result.returncode, 2, (result.stdout, result.stderr))
        self.assertFalse(result.stdout)
        self.assertIn(b"refusing to overwrite input", result.stderr)
        self.assertIn(protected.encode("ascii"), result.stderr)
        self.assertNotIn(b"Traceback", result.stderr)
        self.assertEqual(self.case.read_bytes(), ORIGINAL)
        self.assertEqual(self.saved.read_bytes(), RECEIPT)
        self.assertEqual(self.old.read_bytes(), b"existing unrelated report")

    def test_output_must_not_be_either_input(self):
        for path, contents in ((self.case, ORIGINAL), (self.saved, RECEIPT)):
            with self.subTest(path=path.name):
                try:
                    result = self.render(path)
                    with self.subTest("bytes of output alias"):
                        self.assertEqual(path.read_bytes(), contents)
                    self.assert_protected(result, path.name)
                finally:
                    path.write_bytes(contents)

    def test_dot_dot_and_relative_output_still_resolve_to_input(self):
        (self.folder / "middle").mkdir()
        self.assert_protected(self.render(Path("middle") / ".." / self.saved.name,
                                          case=self.case.name, saved=self.saved.name),
                              self.saved.name)
        self.assertEqual({x.name for x in self.folder.iterdir()},
                         {self.case.name, self.saved.name, self.old.name, "middle"})

    def test_output_symbolic_link_to_case_is_not_followed(self):
        alias = self.folder / "out.html"
        try:
            alias.symlink_to(self.case)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"test symbolic links unavailable: {exc}")
        self.assert_protected(self.render(alias), self.case.name)
        self.assertTrue(alias.is_symlink())
        self.assertTrue(alias.samefile(self.case))

    def test_source_symbolic_link_to_an_output_name_is_not_followed_for_writing(self):
        alias = self.folder / "source-alias.json"
        try:
            alias.symlink_to(self.saved)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"test symbolic links unavailable: {exc}")
        self.assert_protected(self.render(self.saved, saved=alias), self.saved.name)
        self.assertTrue(alias.is_symlink())
        self.assertTrue(alias.samefile(self.saved))

    def test_output_hard_link_to_saved_audit_is_not_written(self):
        alias = self.folder / "out.html"
        try:
            os.link(self.saved, alias)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"test hard links unavailable: {exc}")
        self.assert_protected(self.render(alias), self.saved.name)
        self.assertTrue(alias.samefile(self.saved))

    def test_separate_same_directory_report_can_be_recreated(self):
        r = self.render(self.old)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout, b"")
        self.assertEqual(r.stderr, b"")
        self.assertIn(b"<!doctype html>", self.old.read_bytes())
        self.assertEqual(self.case.read_bytes(), ORIGINAL)
        self.assertEqual(self.saved.read_bytes(), RECEIPT)
