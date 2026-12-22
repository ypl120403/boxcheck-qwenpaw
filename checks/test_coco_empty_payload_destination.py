"""An explicitly empty COCO output is not the same as omitting --payload-out."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from checks.test_native_compact_payload import ROOT, native_source


class TestCocoEmptyPayloadDestination(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.command=native_source(self.root,"COCO")

    def invoke(self,*extra,command=None):
        args=self.command if command is None else command
        return subprocess.run([sys.executable,"-B",str(ROOT/args[0]),*map(str,args[1:]),*extra],
                              cwd=self.root,capture_output=True,check=False)

    def test_explicit_empty_values_are_argument_errors_not_stdout_only_success(self):
        before=sorted(p.name for p in self.root.iterdir())
        for flags in (("--payload-out",""),("--payload-out=",),("--pay",""),("--p=",)):
            with self.subTest(flags=flags):
                result=self.invoke(*flags)
                self.assertEqual((result.returncode,result.stdout),(2,b""))
                self.assertIn(b"--payload-out requires a nonempty output filename",result.stderr)
                self.assertEqual(sorted(p.name for p in self.root.iterdir()),before)

    def test_empty_precedes_missing_source_but_not_existing_argument_errors(self):
        argv=list(self.command)
        argv[2]=self.root/"missing-annotations.json"
        empty=self.invoke("--payload-out=",command=argv)
        self.assertEqual((empty.returncode,empty.stdout),(2,b""))
        self.assertIn(b"--payload-out requires a nonempty output filename",empty.stderr)
        self.assertNotIn(b"CANNOT_READ_JSON",empty.stderr)
        populated=self.invoke("--payload-out=out.json",command=argv)
        self.assertEqual((populated.returncode,populated.stdout),(2,b""))
        self.assertIn(b"CANNOT_READ_JSON",populated.stderr)
        for flags,wanted in ((("--write-compact-payload",),
                               b"--write-compact-payload requires --payload-out"),
                             (("--write-compact-payload","--payload-out="),
                               b"--write-compact-payload requires --payload-out"),
                             (("--payload-out",),b"argument --payload-out: expected one argument")):
            with self.subTest(flags=flags):
                old_error=self.invoke(*flags,command=argv)
                self.assertEqual((old_error.returncode,old_error.stdout),(2,b""))
                self.assertIn(wanted,old_error.stderr)

    def test_omission_and_nonempty_paths_keep_previous_file_and_stdout_contract(self):
        base=self.invoke()
        self.assertEqual((base.returncode,base.stderr),(0,b""))
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),["detections.json","gt.json"])
        preferred=None
        destinations = [(("--payload-out","full.json"),"full.json"),
                        (("--payload-out=equal.json",),"equal.json"),
                        (("--p","short.json"),"short.json"),
                        (("--pay=abbreviated.json",),"abbreviated.json")]
        if sys.platform != "win32":
            destinations.append((("--payload-out"," ")," "))
        for flags,name in destinations:
            with self.subTest(flags=flags):
                result=self.invoke(*flags)
                output=self.root/name
                self.assertEqual((result.returncode,result.stdout,result.stderr),
                                 (0,base.stdout,b""))
                raw=output.read_bytes()
                self.assertEqual(raw,preferred if preferred is not None else raw)
                preferred=raw
        compact=self.invoke("--payload-out=compact.json","--write-compact-payload")
        self.assertEqual((compact.returncode,compact.stdout,compact.stderr),(0,base.stdout,b""))
        self.assertEqual(json.loads((self.root/"compact.json").read_bytes()),json.loads(preferred))
        collision=self.invoke("--payload-out","full.json")
        self.assertEqual((collision.returncode,collision.stdout),(2,b""))
        self.assertIn(b"output already exists",collision.stderr)
        self.assertEqual((self.root/"full.json").read_bytes(),preferred)
