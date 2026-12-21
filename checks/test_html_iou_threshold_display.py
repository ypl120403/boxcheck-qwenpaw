from html import unescape
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from html_report import render_report
from yolo_audit import audit

ENTRY = Path(__file__).resolve().parents[1] / "run_demo.py"


def make_box(id_, coords, **other):
    return dict(id=id_, image_id="frame", label="square", bbox=coords, **other)


class TestHtmlIouThresholdDisplay(unittest.TestCase):
    def render(self, truth, prediction, threshold=.5):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            source=root/"input.json"
            case=dict(images=[dict(id="frame",width=100,height=100)],
                      ground_truth_format="coco_xywh", iou_threshold=threshold,
                      ground_truth=[make_box("gt",truth)], runs=[
                          dict(name="A",format="coco_xywh",predictions=[make_box("p",prediction,score=.9)])
                      ])
            source.write_text(json.dumps(case),encoding="utf-8")
            proc=subprocess.run([sys.executable,"-B","-X","utf8",str(ENTRY),
                                 "--input",str(source),"--out",str(root/"out")],
                                capture_output=True,encoding="utf-8",timeout=10)
            self.assertEqual(proc.returncode,0,proc.stderr)
            out=root/"out"
            result=json.loads((out/"audit.json").read_bytes())
            html=(out/"report.html").read_text(encoding="utf-8")
        rows=[[unescape(td) for td in re.findall(r"<td>(.*?)</td>", tr)]
              for tr in re.findall(r"<tr>(.*?)</tr>", html)]
        diagnostic_rows=[r for r in rows if len(r)==7 and r[0]=="frame"]
        return result,diagnostic_rows,html

    def test_below_half_does_not_look_like_it_met_threshold(self):
        result,rows,html=self.render([10,10,30,20],[20.000000012,10,30,20])
        for rule in result["runs"][0]["rules"].values():
            fp,=rule["diagnostics"]["false_positives"]
            self.assertEqual((fp["kind"],fp["iou"]),("localization_error",.49999999955))
        self.assertEqual(len(rows),4)
        self.assertTrue(all("定位偏差" in r[1] for r in rows))
        self.assertEqual([r[-1] for r in rows],["0.49999999955"]*4)

    def test_exact_and_above_half_keep_short_visible_value(self):
        for x,truth_iou in ((20,.5),(19.999999988,.50000000045)):
            with self.subTest(x=x):
                result,rows,html=self.render([10,10,30,20],[x,10,30,20])
                for rule in result["runs"][0]["rules"].values():
                    match,=rule["diagnostics"]["matches"]
                    self.assertEqual((match["correct_class"],match["iou"]),(True,truth_iou))
                self.assertEqual([(r[1],r[-1]) for r in rows],[("匹配正确","0.5")]*2)

    def test_true_match_uses_machine_threshold_not_display_or_raw_request(self):
        result,rows,html=self.render([0,0,10,10],[0,0,5.00000004,10],.5000000040004)
        self.assertEqual(result["iou_threshold"],.500000004)
        self.assertIn("IoU 阈值 0.500000004，", html)
        self.assertNotIn("0.5000000040004", html)
        for rule in result["runs"][0]["rules"].values():
            match,=rule["diagnostics"]["matches"]
            self.assertEqual((match["correct_class"],match["iou"]),(True,.500000004))
        self.assertEqual([(r[1],r[-1]) for r in rows],[("匹配正确","0.500000004")]*2)

    def test_missing_machine_threshold_keeps_old_short_format(self):
        case=dict(images=[dict(id="frame",width=100,height=100)], ground_truth_format="coco_xywh",
                  iou_threshold=.500000004, ground_truth=[make_box("gt",[0,0,10,10])],
                  runs=[dict(name="A",format="coco_xywh",
                             predictions=[make_box("p",[0,0,5.00000004,10],score=.9)])])
        result=audit(case)
        result.pop("iou_threshold")
        html=render_report(case,result)
        # The report can still print the old input-derived header fallback,
        # but must not infer a machine threshold for changing the rows.
        self.assertIn("IoU 阈值 0.500000004，", html)
        self.assertEqual(html.count("<td>0.5</td>"),2)

    def test_no_iou_remains_an_em_dash(self):
        _,rows,_=self.render([10,10,30,20],[70,10,20,20])
        self.assertEqual(len(rows),4)
        self.assertTrue(all(r[-1]=="—" for r in rows))
