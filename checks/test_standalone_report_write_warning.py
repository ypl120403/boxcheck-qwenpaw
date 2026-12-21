"""After a partial standalone write, do not present the HTML as usable."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import html_report
from checks.test_standalone_report_paths import ORIGINAL, RECEIPT

WARNING="Output may be incomplete. Do not use it; regenerate the report."


class PartialTextFile:
    def __init__(self, stream, when):
        self.stream, self.when = stream, when

    def __enter__(self):
        self.stream.__enter__()
        return self

    def write(self, text):
        self.stream.write(text[:257])
        self.stream.flush()
        if self.when=="write":
            raise OSError("injected write failure")

    def __exit__(self, *exc):
        result=self.stream.__exit__(*exc)
        if self.when=="close":
            raise OSError("injected close failure")
        return result


class TestStandaloneReportWriteWarning(unittest.TestCase):
    def setUp(self):
        # Same frozen synthetic source as the existing standalone path tests.
        import tempfile
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root=Path(folder.name)
        self.case=root/"case.json"
        self.saved=root/"audit.json"
        self.output=root/"prior-report.html"
        self.case.write_bytes(ORIGINAL)
        self.saved.write_bytes(RECEIPT)

    def invoke(self, when):
        self.output.write_bytes(b"<!doctype html>\n"+b"old report\n"*1024)
        prior=self.output.read_bytes()
        original_open=Path.open
        def fault(path,mode="r",*args,**kwargs):
            if path==self.output and mode=="w":
                if when=="open":
                    raise PermissionError("injected open failure")
                return PartialTextFile(original_open(path,mode,*args,**kwargs),when)
            return original_open(path,mode,*args,**kwargs)
        out,err=StringIO(),StringIO()
        with (patch.object(Path,"open",new=fault),
              patch.object(sys,"argv",["html_report.py",str(self.case),str(self.saved),str(self.output)]),
              redirect_stdout(out),redirect_stderr(err)):
            rc=html_report.main()
        self.assertEqual((rc,out.getvalue()),(2,""))
        self.assertEqual(self.case.read_bytes(),ORIGINAL)
        self.assertEqual(self.saved.read_bytes(),RECEIPT)
        return err.getvalue(),prior,self.output.read_bytes()

    def test_partial_write_or_close_keeps_cause_and_warns_that_output_is_not_usable(self):
        for when in ("write","close"):
            with self.subTest(when=when):
                error,prior,changed=self.invoke(when)
                self.assertTrue(changed.startswith(b"<!doctype html>"))
                self.assertLess(len(changed),512)
                self.assertNotEqual(changed,prior)
                self.assertTrue(error.startswith(f"REPORT ERROR: 'injected {when} failure'\n"))
                self.assertIn(WARNING,error)

    def test_open_denial_neither_changes_prior_output_nor_adds_a_warning(self):
        error,prior,unchanged=self.invoke("open")
        self.assertEqual(unchanged,prior)
        self.assertEqual(error,"REPORT ERROR: 'injected open failure'\n")
