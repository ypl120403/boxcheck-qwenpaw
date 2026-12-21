"""The offline CLI warns only after a confirmed final report replacement."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
PAYLOAD={
    "images":[{"id":"frame","width":64,"height":64}],
    "ground_truth_format":"coco_xywh",
    "ground_truth":[{"id":"g","image_id":"frame","label":"square","bbox":[1,2,5,5]}],
    "runs":[{"name":"demo","format":"coco_xywh",
             "predictions":[{"id":"p","image_id":"frame","label":"square","bbox":[1,2,5,5],"score":1}]}],
}
LAUNCHER=r"""
import errno
import os
import runpy
import sys
import tempfile
from unittest.mock import patch

mode, source, output = sys.argv[1:]
sys.argv[:] = ["run_demo.py","--input",source,"--out",output]
if mode == "stage":
    real = tempfile.NamedTemporaryFile
    step = 0
    def fault(*args, **kwargs):
        global step
        step += 1
        if step == 2:
            raise OSError("injected staging failure")
        return real(*args, **kwargs)
    target, name = tempfile, "NamedTemporaryFile"
else:
    real = os.replace
    step = 0
    def fault(*args, **kwargs):
        global step
        step += 1
        if step == 2 and mode == "2-path":
            raise OSError(errno.EACCES,"injected permission error",args[0],None,args[1])
        if step == int(mode[0]):
            raise OSError("injected replacement failure")
        return real(*args, **kwargs)
    target, name = os, "replace"
with patch.object(target,name,fault):
    runpy.run_path("run_demo.py",run_name="__main__")
"""


class TestReportPartialPublish(unittest.TestCase):
    def run_fault(self, home, mode, existing):
        root=Path(home)
        source=root/"input.json"
        source.write_text(json.dumps(PAYLOAD),encoding="utf-8")
        directory=root/"out"
        directory.mkdir()
        audit,html=directory/"audit.json",directory/"report.html"
        if existing:
            audit.write_bytes(b"old audit")
            html.write_bytes(b"old HTML")
        result=subprocess.run([sys.executable,"-B","-c",LAUNCHER,mode,str(source),str(directory)],
                              cwd=ROOT,encoding="utf-8",capture_output=True,check=False)
        self.assertEqual((result.returncode,result.stdout),(2,""))
        self.assertEqual(source.read_text(encoding="utf-8"),json.dumps(PAYLOAD))
        return result.stderr,directory,audit,html

    def test_second_replacement_error_warns_against_using_the_partial_pair(self):
        for mode,existing,cause in (("2",False,"injected replacement failure"),
                                    ("2",True,"injected replacement failure"),
                                    ("2-path",True,"injected permission error")):
            with self.subTest(mode=mode,existing=existing), tempfile.TemporaryDirectory() as home:
                error,directory,audit,html=self.run_fault(home,mode,existing)
                self.assertEqual(json.loads(audit.read_bytes())["runs"][0]["rules"]["class_first"]
                                 ["counts"]["tp"],1)
                if existing:
                    self.assertEqual(html.read_bytes(),b"old HTML")
                else:
                    self.assertFalse(html.exists())
                self.assertEqual(set(directory.iterdir()),{audit,html} if existing else {audit})
                self.assertTrue(error.startswith("INPUT/OUTPUT ERROR: "))
                self.assertIn("audit.json updated",error)
                self.assertIn("report.html replacement failed",error)
                self.assertIn("Do not use these reports together; rerun",error)
                self.assertIn(cause,error)
                self.assertNotIn(home,error)

    def test_first_replacement_and_staging_errors_keep_the_existing_diagnostic(self):
        for mode,description in (("1","replacement"),("stage","staging")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as home:
                error,directory,audit,html=self.run_fault(home,mode,True)
                self.assertEqual(error,f"INPUT/OUTPUT ERROR: 'injected {description} failure'\n")
                self.assertEqual(audit.read_bytes(),b"old audit")
                self.assertEqual(html.read_bytes(),b"old HTML")
                self.assertEqual(set(directory.iterdir()),{audit,html})
