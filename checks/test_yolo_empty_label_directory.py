"""Only an explicit dot, not an empty argument, may select cwd labels."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from checks.test_native_compact_payload import ROOT


class TestYoloEmptyLabelDirectory(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.cwd=self.root/"cwd"
        self.truth=self.root/"truth"
        self.pred=self.root/"pred"
        self.other=self.root/"intended"
        for directory in (self.cwd,self.truth,self.pred,self.other):
            directory.mkdir()
        self.manifest=self.root/"images.json"
        self.manifest.write_text(json.dumps(dict(classes=["cell"],
                images=[dict(id="f",width=100,height=100)])),encoding="utf-8")
        (self.truth/"f.txt").write_text("0 .25 .25 .125 .125\n",encoding="utf-8")
        (self.pred/"f.txt").write_text("0 .25 .25 .125 .125 .9\n",encoding="utf-8")
        self.output=self.root/"normalized.json"

    def invoke(self,*args,manifest=None):
        return subprocess.run([sys.executable,"-B",str(ROOT/"boxcheck_import_yolo.py"),
                               "--manifest",str(self.manifest if manifest is None else manifest),
                               *map(str,args)],cwd=self.cwd,capture_output=True,check=False)

    def ready_counts(self,result):
        self.assertEqual((result.returncode,result.stderr),(0,b""))
        rules=json.loads(result.stdout)["runs"][0]["rules"]
        return [tuple(rule["counts"][k] for k in ("tp","fp","fn")) for rule in rules.values()]

    def assert_empty_error(self,result,opt):
        self.assertEqual((result.returncode,result.stdout),(2,b""))
        self.assertIn((opt+" requires a nonempty label directory").encode(),result.stderr)
        self.assertIn(b"use . explicitly",result.stderr)
        self.assertFalse(self.output.exists())

    def test_empty_gt_no_longer_selects_a_valid_but_different_current_directory(self):
        (self.cwd/"f.txt").write_text("0 .25 .25 .125 .125\n",encoding="utf-8")
        (self.other/"f.txt").write_text("0 .75 .75 .125 .125\n",encoding="utf-8")
        for args in (("--gt",""),("--gt=",),("--g",""),("--gt",self.other,"--gt","")):
            with self.subTest(args=args):
                self.output.unlink(missing_ok=True)
                result=self.invoke(*args,"--result","native",self.pred,"--payload-out",self.output)
                self.assert_empty_error(result,"--gt")
        dot=self.invoke("--gt=.","--result","native",self.pred)
        intended=self.invoke("--gt","","--gt",self.other,"--result","native",self.pred)
        self.assertEqual(self.ready_counts(dot),[(1,0,0)]*2)
        self.assertEqual(self.ready_counts(intended),[(0,1,1)]*2)

    def test_empty_prediction_dir_no_longer_selects_different_valid_current_labels(self):
        (self.cwd/"f.txt").write_text("0 .25 .25 .125 .125 .9\n",encoding="utf-8")
        (self.other/"f.txt").write_text("0 .75 .75 .125 .125 .9\n",encoding="utf-8")
        result=self.invoke("--gt",self.truth,"--result","native","","--payload-out",self.output)
        self.assert_empty_error(result,"--result")
        self.assertEqual(self.ready_counts(self.invoke("--gt",self.truth,"--result","native",".")),[(1,0,0)]*2)
        intended=self.invoke("--gt",self.truth,"--result","native",self.other)
        self.assertEqual(self.ready_counts(intended),[(0,1,1)]*2)
        blank_name=self.invoke("--gt",self.truth,"--result","",self.other)
        self.assertEqual((blank_name.returncode,blank_name.stdout),(2,b""))
        self.assertIn(b"results[0].name: expected",blank_name.stderr)
        self.assertNotIn(b"nonempty label directory",blank_name.stderr)

    def test_empty_directories_precede_reads_but_not_compact_usage_and_space_is_literal(self):
        unavailable=self.root/"manifest-does-not-exist.json"
        self.assert_empty_error(self.invoke("--gt","","--result","native",self.pred,
                                           manifest=unavailable),"--gt")
        self.assert_empty_error(self.invoke("--gt",self.truth,"--result","valid",self.pred,
                                           "--result","later","",manifest=unavailable),"--result")
        compact=self.invoke("--gt","","--result","native","","--write-compact-payload",
                            manifest=unavailable)
        self.assertEqual((compact.returncode,compact.stdout),(2,b""))
        self.assertIn(b"--write-compact-payload requires --payload-out",compact.stderr)
        if sys.platform != "win32":
            path=self.cwd/" "
            path.mkdir()
            (path/"f.txt").write_text("0 .75 .75 .125 .125 .9\n",encoding="utf-8")
            result=self.invoke("--gt",self.truth,"--result","native"," ")
            self.assertEqual(self.ready_counts(result),[(0,1,1)]*2)
