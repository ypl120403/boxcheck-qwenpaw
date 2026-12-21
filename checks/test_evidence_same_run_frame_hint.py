"""Explain points to the real frame of an existing ID, in its requested run only."""
import json
from pathlib import Path
import tempfile
import unittest

from boxcheck_evidence import EvidenceError, resolve
from checks.test_native_compact_payload import run


def focus(route, image, number):
    return dict(run=route,image_id=image,prediction_id=f"pred:{number:05}")


def native_case(root):
    boxes = {image:dict(image_id=image,category_id=1,bbox=[10,10,15,15])
             for image in (100,200,300)}
    gt=root/"gt.json"
    gt.write_text(json.dumps(dict(
        images=[dict(id=i,width=64,height=64) for i in boxes],
        categories=[dict(id=1,name="cell")],
        annotations=[dict(box,id=i) for i,box in boxes.items()])),encoding="utf-8")
    a,b=root/"A.json",root/"B.json"
    for path,rows in ((a,[(100,.9),(200,.8),(200,.1)]),
                      (b,[(300,.9),(100,.8),(200,.75),(300,.7)])):
        path.write_text(json.dumps([dict(boxes[i],score=score) for i,score in rows]),encoding="utf-8")
    normalized=root/"case.json"
    return normalized,run(("boxcheck_import_coco.py","--gt",gt,"--result","A",a,"--result","B",b),
                          "--payload-out",normalized)


class TestEvidenceSameRunFrameHint(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.case,imported=native_case(self.root)
        self.assertEqual((imported.returncode,imported.stderr),(0,b""))
        self.request=self.root/"request.json"

    def invoke(self,*frames,rule="class_first",fmt="json"):
        self.request.write_text(json.dumps(dict(action="explain",rule=rule,frames=frames)),encoding="utf-8")
        return run(("boxcheck_evidence.py",self.case,self.request),"--format",fmt)

    def test_existing_prediction_on_another_frame_hints_only_its_requested_run(self):
        cases=(("A","100","200",("200","A")),("B","300","100",("100","B")))
        for rule,fmt in (("class_first","json"),("class_agnostic","html")):
            for route,wrong,actual,(image,owner) in cases:
                with self.subTest(rule=rule,fmt=fmt,run=route):
                    focused=focus(route,wrong,2)
                    rejected=self.invoke(focused,rule=rule,fmt=fmt)
                    self.assertEqual((rejected.returncode,rejected.stdout),(2,b""))
                    prefix=f"UNKNOWN_PREDICTION: {route} / {wrong} 没有预测框 pred:00002，不会借用另一条路同名的框。"
                    hint=f"该预测框在所选预测路中所属的图片：{actual}。"
                    self.assertEqual(rejected.stderr.decode(),prefix+hint+"\n")
                    recovered=self.invoke(focus(owner,image,2),rule=rule)
                    self.assertEqual((recovered.returncode,recovered.stderr),(0,b""))
                    result=json.loads(recovered.stdout)["frames"][0]
                    self.assertEqual((result["run"],result["image_id"],result["iou"]),(owner,image,1.0))

    def test_absent_run_image_prediction_excluded_and_invalid_precedence_do_not_guess(self):
        cases=((focus("A","100",4),"UNKNOWN_PREDICTION"),
               (focus("missing","100",2),"UNKNOWN_RUN"),
               (focus("A","missing",2),"UNKNOWN_IMAGE"),
               (focus("A","200",3),"EXCLUDED_BY_CONFIDENCE"))
        for frame,code in cases:
            with self.subTest(code=code):
                result=self.invoke(frame)
                self.assertEqual((result.returncode,result.stdout),(2,b""))
                self.assertTrue(result.stderr.startswith((code+": ").encode()))
                self.assertNotIn("所属的图片".encode(),result.stderr)
        payload=json.loads(self.case.read_bytes())
        payload["runs"][0]["predictions"][1]["id"]=payload["runs"][0]["predictions"][0]["id"]
        self.case.write_text(json.dumps(payload),encoding="utf-8")
        invalid=self.invoke(focus("A","200",1))
        self.assertEqual((invalid.returncode,invalid.stdout),(2,b""))
        self.assertTrue(invalid.stderr.startswith(b"INVALID_CASE:"))
        self.assertNotIn("所属的图片".encode(),invalid.stderr)

    def test_no_partial_batch_response_before_the_wrong_frame_message(self):
        rejected=self.invoke(focus("B","100",2),focus("A","100",2))
        self.assertEqual((rejected.returncode,rejected.stdout),(2,b""))
        self.assertTrue(rejected.stderr.startswith(b"UNKNOWN_PREDICTION: A / 100"))
        self.assertIn("所属的图片：200。".encode(),rejected.stderr)

    def test_python_custom_row_image_id_keeps_old_equality_without_guessing(self):
        class Normalized(str):
            pass

        class EqualityOnlyImage(str):
            def strip(self):
                return Normalized(super().strip())

            def __ne__(self, value):
                if type(value) is not Normalized:
                    raise RuntimeError("legacy lookup never used inequality here")
                return str.__ne__(self,value)

        payload=json.loads(self.case.read_bytes())
        payload["runs"][0]["predictions"][1]["image_id"]=EqualityOnlyImage("200")
        request=dict(action="explain",rule="class_first",frames=[focus("A","200",2)])
        result=resolve(payload,request)["frames"][0]
        self.assertEqual((result["kind"],result["image_id"],result["iou"]),
                         ("true_positive","200",1.0))
        request["frames"]=[focus("A","100",2)]
        with self.assertRaises(EvidenceError) as failure:
            resolve(payload,request)
        self.assertEqual(failure.exception.code,"UNKNOWN_PREDICTION")
        self.assertNotIn("所属的图片",str(failure.exception))
