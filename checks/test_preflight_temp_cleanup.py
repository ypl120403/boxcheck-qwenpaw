"""The standalone preflight must not accumulate failed private HTML stages."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import boxcheck_preflight as preflight
from checks.test_preflight_cli import EXAMPLE


class PartialPreflightFile:
    def __init__(self, stream, phase, swap=None):
        self.stream,self.phase,self.swap=stream,phase,swap
        self.name=stream.name

    def __enter__(self):
        self.stream.__enter__()
        return self

    def fileno(self):
        return self.stream.fileno()

    def write(self,text):
        self.stream.write(text[:127])
        self.stream.flush()
        if self.phase=="write":
            raise OSError("injected write failure")

    def __exit__(self,*exc):
        result=self.stream.__exit__(*exc)
        if self.swap is not None:
            current=Path(self.name)
            current.replace(self.swap)
            current.write_bytes(b"later independent owner")
        if self.phase=="close":
            raise OSError("injected close failure")
        return result


class TestPreflightTempCleanup(unittest.TestCase):
    def setUp(self):
        managed=tempfile.TemporaryDirectory()
        self.addCleanup(managed.cleanup)
        self.root=Path(managed.name)
        self.case=self.root/"case.json"
        self.source=EXAMPLE.read_bytes()
        self.case.write_bytes(self.source)
        self.output=self.root/"ready.html"
        self.original=b"<!doctype html>\n<p>last known good report</p>\n"
        self.output.write_bytes(self.original)

    def invoke(self):
        out,err=StringIO(),StringIO()
        with (patch.object(sys,"argv",["boxcheck_preflight.py","--case",str(self.case),
                                         "--out",str(self.output),"--json"]),
              redirect_stdout(out),redirect_stderr(err)):
            code=preflight.main()
        self.assertEqual(self.case.read_bytes(),self.source)
        return code,out.getvalue(),err.getvalue()

    def test_failed_write_and_close_discard_only_current_stage_before_retry(self):
        make=tempfile.NamedTemporaryFile
        seen=[]
        for phase in ("write","close","close"):
            with self.subTest(phase=phase):
                def partial(*args,**kwargs):
                    real=make(*args,**kwargs)
                    seen.append(Path(real.name))
                    return PartialPreflightFile(real,phase)
                with patch.object(tempfile,"NamedTemporaryFile",new=partial):
                    self.assertEqual(self.invoke(),(1,"",f"OUTPUT_ERROR: injected {phase} failure\n"))
                self.assertEqual(self.output.read_bytes(),self.original)
                self.assertTrue(all(not path.exists() for path in seen))
                self.assertEqual(set(self.root.iterdir()),{self.case,self.output})
        status,stdout,stderr=self.invoke()
        self.assertEqual((status,stderr),(0,""))
        self.assertIn('"status": "ready"',stdout)
        expected=preflight.render_check(preflight.inspect_case(self.case)).encode("utf-8")
        self.assertEqual(self.output.read_bytes(),expected)
        self.assertEqual(set(self.root.iterdir()),{self.case,self.output})

    def test_sibling_with_another_file_identity_is_not_erased_on_close_failure(self):
        make=tempfile.NamedTemporaryFile
        moved=self.root/"moved-stage"
        seen=[]
        def replace_owner(*args,**kwargs):
            real=make(*args,**kwargs)
            seen.append(Path(real.name))
            return PartialPreflightFile(real,"close",swap=moved)
        with patch.object(tempfile,"NamedTemporaryFile",new=replace_owner):
            self.assertEqual(self.invoke(),(1,"","OUTPUT_ERROR: injected close failure\n"))
        self.assertEqual(self.output.read_bytes(),self.original)
        self.assertTrue(moved.read_bytes().startswith(b"<!doctype html>"))
        self.assertEqual(seen[0].read_bytes(),b"later independent owner")

    def test_open_and_replace_denial_keep_original_error_and_existing_output(self):
        for target,attribute,reason in ((tempfile,"NamedTemporaryFile","creation denied"),
                                        (os,"replace","replacement denied")):
            with self.subTest(reason=reason):
                with patch.object(target,attribute,side_effect=PermissionError(reason)):
                    self.assertEqual(self.invoke(),(1,"",f"OUTPUT_ERROR: {reason}\n"))
                self.assertEqual(self.output.read_bytes(),self.original)
                self.assertEqual(set(self.root.iterdir()),{self.case,self.output})

    def test_optional_cleanup_errors_do_not_mask_the_write_failure(self):
        make=tempfile.NamedTemporaryFile
        seen=[]
        def partial(*args,**kwargs):
            real=make(*args,**kwargs)
            seen.append(Path(real.name))
            return PartialPreflightFile(real,"write")
        for operation in ("lstat","unlink"):
            with self.subTest(operation=operation):
                real_path_method=getattr(Path,operation)
                denied=[]
                def cleanup(path,*args,**kwargs):
                    if seen and path==seen[-1]:
                        denied.append(path)
                        raise PermissionError("cleanup is not possible")
                    return real_path_method(path,*args,**kwargs)
                with (patch.object(tempfile,"NamedTemporaryFile",new=partial),
                      patch.object(Path,operation,new=cleanup)):
                    self.assertEqual(self.invoke(),(1,"","OUTPUT_ERROR: injected write failure\n"))
                self.assertEqual(denied,[seen[-1]])
                self.assertTrue(seen[-1].exists())
                self.assertEqual(self.output.read_bytes(),self.original)


    def test_unavailable_handle_identity_does_not_prevent_normal_publish(self):
        with patch.object(os,"fstat",side_effect=PermissionError("identity unavailable")) as blocked:
            code,stdout,stderr=self.invoke()
        self.assertTrue(blocked.called)
        self.assertEqual((code,stderr),(0,""))
        self.assertIn('"status": "ready"',stdout)
        expected=preflight.render_check(preflight.inspect_case(self.case)).encode("utf-8")
        self.assertEqual(self.output.read_bytes(),expected)
        self.assertEqual(set(self.root.iterdir()),{self.case,self.output})
