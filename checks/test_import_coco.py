import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from boxcheck_import_coco import CocoImportError, convert_coco
from yolo_audit import audit


def fixture():
    gt={"images":[{"id":42,"width":120,"height":80,"file_name":"not-read.png"},
                  {"id":19,"width":128,"height":100}],
        "categories":[{"id":7,"name":"circle"},{"id":90,"name":"square"}],
        "annotations":[{"id":901,"image_id":42,"category_id":90,"bbox":[9,12,25,21],"iscrowd":0},
                       {"id":333,"image_id":19,"category_id":7,"bbox":[6,5,10,12],"ignore":False}]}
    runs={"current":[{"image_id":42,"category_id":90,"bbox":[9,12,25,21],"score":.9},
                     {"image_id":42,"category_id":90,"bbox":[10,12,25,21],"score":.8},
                     {"image_id":19,"category_id":7,"bbox":[6,5,10,12],"score":.2}],
          "empty":[]}
    return gt,runs


class TestCocoImport(unittest.TestCase):
    def rejected(self, code, gt, runs, **kw):
        with self.assertRaises(CocoImportError) as cm:
            convert_coco(gt,runs,**kw)
        self.assertEqual(cm.exception.code,code)

    def test_native_shape_two_matches_no_file_reads(self):
        gt,runs=fixture()
        x=convert_coco(gt,runs)
        self.assertEqual(x["ground_truth_format"],"coco_xywh")
        self.assertEqual(x["ground_truth"][0]["id"],"gt:901")
        self.assertEqual(x["ground_truth"][0]["image_id"],"42")
        self.assertEqual(x["ground_truth"][0]["label"],"square")
        self.assertEqual(x["runs"][0]["predictions"][0]["id"],"pred:00001")
        self.assertEqual(x["runs"][0]["predictions"][2]["score"],.2)
        a=audit(x)
        self.assertEqual([(r["rules"]["class_first"]["counts"]["tp"],
                           r["rules"]["class_first"]["counts"]["fp"],
                           r["rules"]["class_first"]["counts"]["fn"]) for r in a["runs"]],
                         [(1,1,1),(0,0,2)])
        self.assertEqual(a["runs"][0]["rules"]["class_first"]["diagnostics"]["false_positives"][0]["kind"],"duplicates")

    def test_empty_vs_omitted(self):
        gt,runs=fixture()
        gt.pop("annotations")
        self.rejected("MISSING_ANNOTATIONS",gt,runs)
        gt["annotations"]=None
        self.rejected("MISSING_ANNOTATIONS",gt,runs)
        gt["annotations"]=[]
        a=audit(convert_coco(gt,runs))
        self.assertEqual(a["ground_truth_count"],0)
        self.rejected("INVALID_RESULTS",gt,{"bad":{}})
        self.rejected("INVALID_RESULTS",gt,{})
        self.rejected("INVALID_RESULTS",gt,{"bad":None})

    def test_bad_global_keys_or_sparse_reference(self):
        for mutate,code in (
            (lambda g,r:g["images"].append(dict(g["images"][0])),"DUPLICATE_IMAGE_ID"),
            (lambda g,r:g["categories"].append({"id":11,"name":"circle"}),"DUPLICATE_CATEGORY_NAME"),
            (lambda g,r:g["categories"].append({"id":7,"name":"other"}),"DUPLICATE_CATEGORY_ID"),
            (lambda g,r:g["annotations"].append(dict(g["annotations"][0])),"DUPLICATE_ANNOTATION_ID"),
            (lambda g,r:g["images"][0].update(width=True),"INVALID_SIZE"),
            (lambda g,r:g["annotations"][0].update(category_id=8),"UNKNOWN_CATEGORY_ID"),
            (lambda g,r:r["current"][0].update(image_id=430),"UNKNOWN_IMAGE_ID"),
            (lambda g,r:r["current"][0].update(image_id="42"),"INVALID_ID"),
            (lambda g,r:r["current"][0].update(image_id=True),"INVALID_ID"),
            (lambda g,r:r["current"][0].update(category_id=9),"UNKNOWN_CATEGORY_ID")):
            with self.subTest(code=code):
                g,r=fixture()
                mutate(g,r)
                self.rejected(code,g,r)

    def test_invalid_geometry_scores_ignore_and_crowds(self):
        for k,v,code in (
            ("bbox", [0,0,0,9],"INVALID_AUDIT_INPUT"),
            ("bbox", [110,0,20,40],"INVALID_AUDIT_INPUT"),
            ("bbox", [0,0,5],"INVALID_AUDIT_INPUT"),
            ("score",-1,"INVALID_AUDIT_INPUT"),
            ("score",float("inf"),"INVALID_AUDIT_INPUT"),
            ("score",None,"INVALID_AUDIT_INPUT"),
            ("iscrowd",1,"UNSUPPORTED_IGNORED_BOX"),
            ("ignore",True,"UNSUPPORTED_IGNORED_BOX"),
            ("ignore",0.0,"UNSUPPORTED_IGNORED_BOX")):
            with self.subTest(key=k,value=v):
                g,r=fixture()
                r["current"][0][k]=v
                self.rejected(code,g,r)
        g,r=fixture()
        g["annotations"][0]["iscrowd"]=1
        self.rejected("UNSUPPORTED_IGNORED_BOX",g,r)

    def test_case_threshold_core_is_enforced(self):
        gt,runs=fixture()
        self.rejected("INVALID_AUDIT_INPUT",gt,runs, confidence_threshold=2)
        result=convert_coco(gt,runs, confidence_threshold=.1, iou_threshold=.60)
        self.assertEqual(audit(result)["runs"][0]["rules"]["class_first"]["counts"]["tp"],2)

    def test_cli_native_paths_checked_before_output(self):
        cli=Path(__file__).resolve().parents[1]/"boxcheck_import_coco.py"
        with tempfile.TemporaryDirectory() as dirname:
            g,r=fixture()
            d=Path(dirname)
            gt,current,empty,out=[d/f for f in ("标注.json","A.json","B.json","output.json")]
            for p,v in [(gt,g),(current,r["current"]),(empty,[])]:
                p.write_text(json.dumps(v),encoding="utf-8")
            command=[sys.executable,str(cli),"--gt",str(gt),"--result","one",str(current),"--result","two",str(empty),"--payload-out",str(out)]
            get=lambda cmd:subprocess.run(cmd,capture_output=True,text=True,encoding="utf8")
            p=get(command)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(len(json.loads(p.stdout)["runs"]),2)
            self.assertEqual(len(json.loads(out.read_text(encoding="utf8"))["runs"]),2)
            again=get(command)
            self.assertEqual(again.returncode,2)
            self.assertFalse(again.stdout)
            args=command[:-2]
            empty.write_text('',encoding='utf8')
            bad=get(args)
            self.assertEqual(bad.returncode,2)
            self.assertFalse(bad.stdout)
            empty.unlink()
            self.assertEqual(get(args).returncode,2)
            current.write_text('[{"score":0.6,"score":0.8}]',encoding='utf8')
            bad=get(command[:7])
            self.assertNotEqual(bad.returncode,0)
