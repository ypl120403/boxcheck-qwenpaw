import copy
import re
import base64
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

from boxcheck_visual_review import VisualReviewError, build_review, load_photo, to_html


def data():
    def row(i,label,s=None):
        return dict(id=i,image_id="a",label=label,bbox=[1,1,2,1],**({"score":s} if s is not None else {}))
    return dict(images=[dict(id="a",width=4,height=3)], ground_truth_format="coco_xywh",
                ground_truth=[row("gt1","cell")], iou_threshold=.5, confidence_threshold=.25,
                runs=[dict(name="before",format="coco_xywh",predictions=[row("bad","other",.9)]),
                      dict(name="after",format="coco_xywh",predictions=[row("good","cell",.95)])])


def png(w,h):
    def crc(t,x):return struct.pack(">I",len(x))+t+x+struct.pack(">I",zlib.crc32(t+x))
    return (b"\x89PNG\r\n\x1a\n" + crc(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))
            + crc(b"IDAT",zlib.compress((b"\0" + b"\x18\x35\x49"*w)*h))+crc(b"IEND",b""))


class TestReview(unittest.TestCase):
    def test_same_gt_was_fixed_or_regressed_with_run_order(self):
        x=data()
        r=build_review(x,"a","before","after")
        self.assertEqual(r["fixed"],["gt1"])
        self.assertEqual(r["regressed"],[])
        self.assertEqual(r["runs"][0]["counts"]["fp"],1)
        self.assertEqual(r["runs"][1]["counts"]["fn"],0)
        self.assertEqual(build_review(x,"a","after","before")["regressed"],["gt1"])
        self.assertEqual(r["runs"][0]["false_positives"][0]["kind"],"wrong_class_matched")

    def test_identity_and_missing_evidence_fail_closed(self):
        from unittest.mock import patch
        x=data()
        calls=(("b","before","after"),("a","before","before"),("a","before","unknown"))
        for args in calls:
            with self.subTest(args=args), self.assertRaises(VisualReviewError):
                build_review(x,*args)
        with patch("yolo_audit.MAX_DETAIL",0), self.assertRaises(VisualReviewError):
            build_review(x,"a","before","after")
        x.pop("ground_truth")
        with self.assertRaises(VisualReviewError):
            build_review(x,"a","before","after")

    def test_does_not_imply_schematic_is_original(self):
        r=build_review(data(),"a","before","after")
        html=to_html(r)
        self.assertIn("坐标示意",html)
        self.assertNotIn("data:image/",html)

    def test_explicit_photo_repeated_same_hash_with_real_coordinate_box(self):
        x=data()
        x["runs"][0]["name"]="<script>alert(1)</script>"
        r=build_review(x,"a",x["runs"][0]["name"],"after")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"local.png"
            b=png(4,3);p.write_bytes(b)
            photo=load_photo(p,4,3)
            rendered=to_html(r,photo)
            images=re.findall(r'href="data:image/png;base64,([^"]+)"',rendered)
            self.assertEqual(len(images),2)
            self.assertTrue(all(base64.b64decode(code)==b for code in images))
            self.assertIn('viewBox="0 0 4 3"',rendered)
            self.assertIn('x="1" y="1" width="2" height="1"',rendered)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;",rendered)
            self.assertNotIn("<script>",rendered)
            self.assertIn('Content-Security-Policy',rendered)
            with self.assertRaises(VisualReviewError):load_photo(p,6,4)
            p.write_bytes(b[:-5]+b'12345')
            with self.assertRaises(VisualReviewError):load_photo(p,4,3)
            p.write_text('<svg width="4" height="3"></svg>')
            with self.assertRaises(VisualReviewError):load_photo(p,4,3)

    def test_cli_no_result_if_invalid_photo(self):
        cli=Path(__file__).resolve().parents[1]/"boxcheck_visual_review.py"
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);case=d/"data.json";case.write_text(json.dumps(data()))
            photo=d/"wrong.png";photo.write_bytes(png(3,4))
            cmd=[sys.executable, str(cli), str(case),"--image-id","a","--before","before","--after","after"]
            run=lambda arg:subprocess.run(cmd+arg,capture_output=True,text=True,encoding='utf8')
            bad=run(["--photo",str(photo)]); self.assertEqual(bad.returncode,2)
            self.assertFalse(bad.stdout)
            good=run([]);self.assertEqual(good.returncode,0,good.stderr)
            self.assertIn("gt1",good.stdout)
