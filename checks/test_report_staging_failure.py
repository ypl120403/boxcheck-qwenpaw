from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_demo


class WriteFailure:
    def __init__(self, opened):
        self.file = opened
        self.name = opened.name

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self.file.__exit__(*exc)

    def close(self):
        self.file.close()

    def write(self, _text):
        self.file.write("partial staging data")
        raise OSError("injected temporary write failure")


class TestReportStagingFailure(unittest.TestCase):
    def test_second_staging_failure_keeps_existing_reports_and_leaves_no_new_ones(self):
        real_create = tempfile.NamedTemporaryFile
        for fault in ("create", "write"):
            for existing in (False, True):
                with self.subTest(fault=fault, existing=existing), tempfile.TemporaryDirectory() as d:
                    root = Path(d)
                    audit_path, html_path = root/"audit.json", root/"report.html"
                    if existing:
                        audit_path.write_bytes(b"existing audit bytes")
                        html_path.write_bytes(b"existing report bytes")
                    stage_attempts = 0

                    def create(**kwargs):
                        nonlocal stage_attempts
                        stage_attempts += 1
                        if stage_attempts != 2:
                            return real_create(**kwargs)
                        if fault == "create":
                            raise OSError("injected temporary create failure")
                        return WriteFailure(real_create(**kwargs))

                    out, err = StringIO(), StringIO()
                    with (patch.object(sys, "argv", ["run_demo.py", "--out", d]),
                          patch.object(run_demo.tempfile, "NamedTemporaryFile", side_effect=create),
                          redirect_stdout(out), redirect_stderr(err)):
                        self.assertEqual(run_demo.main(), 2)
                    self.assertEqual(stage_attempts, 2)
                    self.assertEqual(out.getvalue(), "")
                    self.assertIn(f"injected temporary {fault} failure", err.getvalue())
                    if existing:
                        self.assertEqual(audit_path.read_bytes(), b"existing audit bytes")
                        self.assertEqual(html_path.read_bytes(), b"existing report bytes")
                        self.assertEqual(set(root.iterdir()), {audit_path, html_path})
                    else:
                        self.assertEqual(list(root.iterdir()), [])

    def test_success_writes_two_reports_without_leaving_staging_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(sys, "argv", ["run_demo.py", "--out", d]), redirect_stdout(StringIO()):
                self.assertEqual(run_demo.main(), 0)
            audit_path, html_path = root/"audit.json", root/"report.html"
            self.assertTrue(json.loads(audit_path.read_bytes())["runs"])
            self.assertIn("<html", html_path.read_text(encoding="utf-8"))
            self.assertEqual(set(root.iterdir()), {audit_path, html_path})
