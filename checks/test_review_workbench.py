"""Local browser review contracts; synthetic inputs only."""
import base64
import json
from pathlib import Path
import tempfile
import unittest

from boxcheck_review_ui import render
from checks.test_visual_review import data,png


class Workbench(unittest.TestCase):
    def call(self,**overrides):
        req=dict(mode="case",id="a",before="before",after="after",reverse=False,
                 kind="calibration",photo=base64.b64encode(png(4,3)).decode(),
                 payload=json.dumps(data()))
        with tempfile.TemporaryDirectory() as d:
            return render(dict(req,**overrides),Path(d))

    def test_canonical_frame_and_swap(self):
        a=self.call()
        self.assertIn("4x3 标定图功能预验（待真实照片终核）",a)
        self.assertIn('修复的漏检（1）：<a href="#gt-1-0">gt1</a>',a)
        self.assertIn('新增的漏检（1）：<a href="#gt-1-0">gt1</a>',self.call(reverse=True))

    def test_missing_truth_or_wrong_size_cannot_open_report(self):
        case=data()
        del case["ground_truth"]
        with self.assertRaisesRegex(ValueError,"缺少人工标注"): self.call(payload=json.dumps(case))
        with self.assertRaisesRegex(ValueError,"拒绝叠框"): self.call(photo=base64.b64encode(png(5,3)).decode())

    def test_native_coco_does_not_rename_evidence_to_frozen_ids(self):
        gt=dict(images=[dict(id=1,width=4,height=3)],categories=[dict(id=1,name="cell")],
                annotations=[dict(id=123,image_id=1,category_id=1,bbox=[1,1,2,1])])
        predictions=[dict(image_id=1,category_id=1,bbox=[1,1,2,1],score=.9)]
        out=self.call(mode="coco",id="1",gt=json.dumps(gt),a=json.dumps(predictions),b="[]")
        self.assertIn('新增的漏检（1）：<a href="#gt-1-0">gt:123</a>',out)
        del gt["annotations"]
        with self.assertRaisesRegex(ValueError,"annotations"): self.call(mode="coco",id="1",gt=json.dumps(gt),a="[]",b="[]")

    def test_native_yolo_missing_file_is_not_an_empty_label_file(self):
        manifest=json.dumps(dict(images=[dict(id="a",width=4,height=3)],classes=["cell"]))
        req=dict(mode="yolo",manifest=manifest,gt=[["a.txt","0 .5 .5 .5 .3"]],a=[["a.txt","0 .5 .5 .5 .3 .9"]],b=[["a.txt",""]])
        out=self.call(**req)
        self.assertIn('新增的漏检（1）：<a href="#gt-1-0">img0001:line00000001</a>',out)
        with self.assertRaisesRegex(ValueError,"ground truth"): self.call(**dict(req,gt=[]))
