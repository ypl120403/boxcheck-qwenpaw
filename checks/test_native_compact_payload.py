"""Compact output is opt-in, lossless, and uses the existing exclusive output."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
LABEL="细胞"


def native_source(base, kind):
    if kind=="COCO":
        gt,pr=base/"gt.json",base/"detections.json"
        fields=dict(image_id=1,category_id=3,bbox=[10,11,15,20])
        gt.write_text(json.dumps(dict(images=[dict(id=1,width=64,height=64)],
                                     categories=[dict(id=3,name=LABEL)],
                                     annotations=[dict(fields,id=1)]),ensure_ascii=False),encoding="utf-8")
        pr.write_text(json.dumps([dict(fields,score=.9)]),encoding="utf-8")
        return "boxcheck_import_coco.py","--gt",gt,"--result","demo",pr
    manifest,gt,pr=base/"manifest.json",base/"gt",base/"pred"
    manifest.write_text(json.dumps(dict(classes=[LABEL],images=[
        dict(id="frame",width=64,height=64)]),ensure_ascii=False),encoding="utf-8")
    gt.mkdir();pr.mkdir()
    (gt/"frame.txt").write_bytes(b"0 .5 .5 .25 .25\n")
    (pr/"frame.txt").write_bytes(b"0 .5 .5 .25 .25 .9\n")
    return "boxcheck_import_yolo.py","--manifest",manifest,"--gt",gt,"--result","demo",pr


def run(command,*extra):
    return subprocess.run([sys.executable,"-B",str(ROOT/command[0]),*map(str,command[1:]),
                           *map(str,extra)],cwd=ROOT,check=False,capture_output=True)


class TestNativeCompactPayload(unittest.TestCase):
    def test_opt_in_writes_lossless_utf8_and_keeps_default_and_stdout(self):
        for kind in ("COCO","YOLO"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                base=Path(d)
                cmd=native_source(base,kind)
                default_path,compact_path=base/"default.json",base/"compact.json"
                default=run(cmd,"--payload-out",default_path)
                compact=run(cmd,"--payload-out",compact_path,"--write-compact-payload")
                self.assertEqual((default.returncode,default.stderr),(0,b""),default.stderr)
                self.assertEqual((compact.returncode,compact.stderr),(0,b""),compact.stderr)
                self.assertEqual(compact.stdout,default.stdout)
                expanded=default_path.read_bytes()
                smaller=compact_path.read_bytes()
                payload=json.loads(expanded)
                self.assertEqual(json.loads(smaller),payload)
                self.assertEqual(payload["ground_truth"][0]["label"],LABEL)
                nl="\n" if kind=="COCO" else os.linesep
                legacy=json.dumps(payload,ensure_ascii=kind=="YOLO",indent=2).replace("\n",nl)+nl
                self.assertEqual(expanded,legacy.encode("utf-8"))
                self.assertEqual(smaller,(json.dumps(payload,ensure_ascii=False,separators=(",",":"))+
                                          nl).encode("utf-8"))
                self.assertLess(len(smaller),len(expanded))
                for path in (default_path,compact_path):
                    out=base/(path.stem+"-reports")
                    demo=run(("run_demo.py","--input",path,"--out",out))
                    self.assertEqual((demo.returncode,demo.stderr),(0,b""),demo.stderr)
                    self.assertEqual(json.loads((out/"audit.json").read_bytes()),json.loads(default.stdout))
                self.assertEqual((base/"default-reports/report.html").read_bytes(),
                                 (base/"compact-reports/report.html").read_bytes())

    def test_compact_requires_output_and_keeps_new_file_only_contract(self):
        for kind in ("COCO","YOLO"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                base=Path(d)
                cmd=native_source(base,kind)
                no_path=run(cmd,"--write-compact-payload")
                self.assertEqual((no_path.returncode,no_path.stdout),(2,b""))
                self.assertIn(b"--write-compact-payload requires --payload-out",no_path.stderr)

                existing=base/"existing.json"
                existing.write_bytes(b"must not change")
                rejected=run(cmd,"--payload-out",existing,"--write-compact-payload")
                self.assertEqual((rejected.returncode,rejected.stdout),(2,b""))
                self.assertIn(b"output already exists",rejected.stderr)
                self.assertEqual(existing.read_bytes(),b"must not change")

                missing=base/"absent"/"output.json"
                rejected=run(cmd,"--payload-out",missing,"--write-compact-payload")
                self.assertEqual((rejected.returncode,rejected.stdout),(2,b""))
                self.assertIn(b"output parent directory does not exist",rejected.stderr)
                self.assertFalse(missing.parent.exists())

    def test_coco_existing_confidence_shorthand_still_selects_the_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            cmd=native_source(Path(d),"COCO")
            full=run(cmd,"--confidence-threshold",".91")
            self.assertEqual((full.returncode,full.stderr),(0,b""))
            self.assertEqual(json.loads(full.stdout)["confidence_threshold"],.91)
            for option in ("--c","--co"):
                with self.subTest(option=option):
                    short=run(cmd,option,".91")
                    self.assertEqual((short.returncode,short.stderr,short.stdout),(0,b"",full.stdout))
