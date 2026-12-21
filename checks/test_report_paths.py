"""Report generation must not consume its own input file."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = (ROOT / "examples" / "demo.json").read_bytes()


class ReportPaths(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def report(self, given, out):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "run_demo.py"), "--input", str(given), "--out", str(out)],
            cwd=self.folder,
            capture_output=True,
            check=False,
        )

    def assert_clash(self, result, destination):
        self.assertEqual(result.returncode, 2, (result.stdout, result.stderr))
        self.assertNotIn(b"OK:", result.stdout)
        self.assertIn(b"refusing to overwrite input", result.stderr)
        self.assertIn(destination.encode("ascii"), result.stderr)

    def test_input_audit_json_in_output_folder_survives_without_new_html(self):
        given = self.folder / "audit.json"
        given.write_bytes(SYNTHETIC)
        result = self.report("audit.json", ".")
        with self.subTest("source bytes"):
            self.assertEqual(given.read_bytes(), SYNTHETIC)
        with self.subTest("no new sibling report"):
            self.assertFalse((self.folder / "report.html").exists())
        self.assert_clash(result, "audit.json")

    def test_input_report_html_survives_with_existing_sibling(self):
        given = self.folder / "report.html"
        given.write_bytes(SYNTHETIC)
        audit_target = self.folder / "audit.json"
        previous_audit = b'{"previous_result":true}\n'
        audit_target.write_bytes(previous_audit)
        (self.folder / "nested").mkdir()
        result = self.report("report.html", Path("nested") / "..")
        self.assertEqual(given.read_bytes(), SYNTHETIC)
        self.assertEqual(audit_target.read_bytes(), previous_audit)
        self.assert_clash(result, "report.html")

    def test_existing_hard_link_to_input_is_not_replaced(self):
        given = self.folder / "input.json"
        given.write_bytes(SYNTHETIC)
        alias = self.folder / "report.html"
        try:
            os.link(given, alias)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"filesystem does not allow test hard links: {exc}")
        result = self.report(given, self.folder)
        self.assert_clash(result, "report.html")
        self.assertTrue(alias.samefile(given))
        self.assertEqual(alias.read_bytes(), SYNTHETIC)
        self.assertFalse((self.folder / "audit.json").exists())

    def test_existing_symbolic_link_to_input_is_not_replaced(self):
        given = self.folder / "input.json"
        given.write_bytes(SYNTHETIC)
        alias = self.folder / "audit.json"
        try:
            alias.symlink_to(given)
        except (NotImplementedError, OSError) as exc:
            self.skipTest(f"filesystem does not allow test symbolic links: {exc}")
        result = self.report(given, self.folder)
        self.assert_clash(result, "audit.json")
        self.assertTrue(alias.is_symlink())
        self.assertEqual(given.read_bytes(), SYNTHETIC)
        self.assertFalse((self.folder / "report.html").exists())

    def test_different_input_in_output_folder_allows_normal_reports(self):
        given = self.folder / "input.json"
        given.write_bytes(SYNTHETIC)
        result = self.report(given, self.folder)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(given.read_bytes(), SYNTHETIC)
        self.assertEqual(len(json.loads((self.folder / "audit.json").read_bytes())["runs"]), 2)
        self.assertTrue((self.folder / "report.html").is_file())
