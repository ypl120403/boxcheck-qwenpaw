import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "boxcheck_preflight.py"
FIXTURE = ROOT / "examples" / "preview" / "synthetic-case.json"


def cli(case, out):
    return subprocess.run([sys.executable,"-B","-X","utf8",str(ENTRY),"--case",str(case),
                           "--out",str(out),"--json"],capture_output=True,encoding="utf-8",timeout=10)


class TestPreflightSourceAlias(unittest.TestCase):
    def test_hardlinked_output_is_not_replaced_for_valid_or_invalid_input(self):
        for raw in (FIXTURE.read_bytes(), b'{"images":'):
            with self.subTest(size=len(raw)), tempfile.TemporaryDirectory() as d:
                case = Path(d)/"source.json"
                alias = Path(d)/"output.html"
                case.write_bytes(raw)
                try:
                    os.link(case, alias)
                except (OSError,NotImplementedError) as e:
                    self.skipTest(f"hard links unavailable in temporary directory: {type(e).__name__}")
                before = case.stat()
                proc = cli(case, alias)
                # Old atomic replacement also preserved the canonical entry;
                # the failure was detaching and overwriting its output alias.
                self.assertEqual(case.read_bytes(),raw)
                self.assertTrue(os.path.samestat(before,case.stat()))
                self.assertEqual((proc.returncode,proc.stdout),(2,""))
                self.assertIn("output must not overwrite the selected input",proc.stderr)
                self.assertEqual(alias.read_bytes(),raw)
                self.assertTrue(os.path.samestat(before,alias.stat()))
                self.assertEqual(set(Path(d).iterdir()),{case,alias})

    def test_distinct_file_with_equal_bytes_can_be_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            case,out = Path(d)/"source.json",Path(d)/"output.html"
            raw=FIXTURE.read_bytes()
            for path in (case,out):
                path.write_bytes(raw)
            self.assertFalse(os.path.samefile(case,out))
            proc=cli(case,out)
            self.assertEqual(proc.returncode,0,proc.stderr)
            self.assertEqual(json.loads(proc.stdout)["status"],"ready")
            self.assertIn("<html",out.read_text(encoding="utf-8"))
            self.assertEqual(case.read_bytes(),raw)

    def test_other_symlink_target_and_missing_case_keep_existing_behavior(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            case,out,other=root/"missing.json",root/"out.html",root/"unrelated.txt"
            other.write_bytes(b"do not replace link target")
            try:
                out.symlink_to(other)
            except (OSError,NotImplementedError) as e:
                self.skipTest(f"symbolic links unavailable in temporary directory: {type(e).__name__}")
            proc=cli(case,out)
            self.assertEqual(proc.returncode,2,proc.stderr)
            report=json.loads(proc.stdout)
            self.assertEqual(report["status"],"blocked")
            self.assertEqual(report["issues"][0]["code"],"CANNOT_READ")
            self.assertFalse(out.is_symlink())
            self.assertIn("<html",out.read_text(encoding="utf-8"))
            self.assertEqual(other.read_bytes(),b"do not replace link target")
