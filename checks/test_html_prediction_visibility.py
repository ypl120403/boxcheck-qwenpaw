from xml.etree import ElementTree as ET
import re
import unittest

from html_report import render_report
from yolo_audit import audit


def box(id_, bounds, *, label="square", **kwargs):
    return dict(id=id_,image_id="frame",label=label,bbox=bounds,**kwargs)


def scene(count=121,predictions=None):
    truth=[box(f"g{j:03}",[10+(j%11)*30,10+(j//11)*30,10,10]) for j in range(count)]
    if predictions is None:
        predictions=[
            box("p-background",[390,390,10,10],score=.99),
            box("p-tp",truth[0]["bbox"],score=.95),
            # Both have the same confidence and late reference; ID breaks tie.
            box("p-z",[314,310,10,10],score=.8),
            box("p-a",[314,310,10,10],score=.8),
        ]
    return dict(images=[dict(id="frame",width=500,height=450)], ground_truth_format="coco_xywh",
                ground_truth=truth,confidence_threshold=.25, runs=[
                    dict(name="a",format="coco_xywh",predictions=predictions)])


def frames(html):
    return [ET.fromstring(v).findall("rect") for v in re.findall(r"<svg\b[^>]*>.*?</svg>",html)]


def titles(rects, role):
    return [r.findtext("title") for r in rects if r.findtext("title").startswith(role+" ")]


class TestHtmlPredictionVisibility(unittest.TestCase):
    def test_gt_saturation_reserves_a_real_fp_and_its_late_reference_in_both_rules(self):
        p=scene()
        result=audit(p)
        for rule in result["runs"][0]["rules"].values():
            self.assertEqual((rule["counts"]["tp"],rule["counts"]["fp"]),(1,3))
            by_id={r["prediction_id"]:r for r in rule["diagnostics"]["false_positives"]}
            self.assertEqual((by_id["p-a"]["kind"],by_id["p-a"]["ground_truth_id"]),
                             ("localization_error","g120"))
        html=render_report(p,result)
        self.assertEqual(len(frames(html)),2)
        for rects in frames(html):
            self.assertEqual(len(rects),120)
            predictions=titles(rects,"预测")
            self.assertEqual(len(predictions),1)
            pred=predictions[0]
            self.assertIn("预测 p-a",pred)
            self.assertIn("误报 · 定位偏差",pred)
            self.assertEqual(rects[-1].attrib["stroke"],"#ffbb72")
            ids=[s.split()[1] for s in titles(rects,"标注")]
            self.assertEqual(ids,[f"g{j:03}" for j in range(118)]+["g120"])
        self.assertEqual(html.count("诊断参考不是配对"),2)

    def test_known_matches_and_missing_diagnostic_fallback_keep_distinct_colors(self):
        for reason,label,color in (("匹配正确","square","#72b8ff"),
                                   ("匹配但错类","alien","#ffbb72"),
                                   ("未列出","square","#b3a2ce")):
            with self.subTest(reason=reason):
                p=scene(predictions=[box("p-selected",[310,310,10,10],label=label,score=.9)])
                result=audit(p)
                for rule in result["runs"][0]["rules"].values():
                    if label=="alien":
                        # The complete match is still known when its FP list is truncated.
                        self.assertIs(rule["diagnostics"]["matches"][0]["correct_class"],False)
                        rule["diagnostics"]["false_positives"]=[]
                    elif reason=="未列出":
                        self.assertEqual(rule["counts"]["tp"],1)  # not enough to classify this displayed prediction
                        rule["diagnostics"]["matches"]=[]
                html=render_report(p,result)
                for rects in frames(html):
                    self.assertEqual(len(rects),120)
                    predictions=titles(rects,"预测")
                    self.assertEqual(len(predictions),1)
                    self.assertIn("p-selected",predictions[0])
                    self.assertIn(reason,predictions[0])
                    self.assertEqual(rects[-1].attrib["stroke"],color)
                    rendered_gt={t.split()[1] for t in titles(rects,"标注")}
                    self.assertEqual("g120" in rendered_gt,reason!="未列出")
                    self.assertNotIn("诊断参考不是配对",html)

    def test_originally_visible_predictions_and_no_eligible_prediction_keep_old_sampling(self):
        for count,score,expected in ((118,.9,2),(119,.9,1),(121,.1,0)):
            with self.subTest(count=count,score=score):
                p=scene(count,[box("p-first",[390,390,10,10],score=score),
                               box("p-second",[10,10,10,10],score=score)])
                html=render_report(p,audit(p))
                self.assertNotIn("部分显示",html)
                for rects in frames(html):
                    ids=[s.split()[1] for s in titles(rects,"预测")]
                    self.assertEqual(ids,["p-first","p-second"][:expected])
                    self.assertEqual(len(rects),120)

    def test_wrong_class_fp_proves_actual_match_when_match_details_are_truncated(self):
        payload=scene(predictions=[box("p-wrong",[310,310,10,10],label="alien",score=.7)])
        # These two frames fill the match detail cap without starving their own graphics.
        for image in ("aux-a","aux-b"):
            payload["images"].append(dict(id=image,width=500,height=450))
            for j in range(60):
                bounds=[(j%10)*30,(j//10)*30,10,10]
                payload["ground_truth"].append(dict(id=f"{image}-g{j}",image_id=image,
                                                    label="square",bbox=bounds))
                payload["runs"][0]["predictions"].append(dict(id=f"{image}-p{j}",image_id=image,
                                                              label="square",bbox=bounds,score=.9))
        result=audit(payload)
        for rule in result["runs"][0]["rules"].values():
            detail=rule["diagnostics"]
            self.assertEqual(detail["omitted"]["matches"],1)
            self.assertNotIn("p-wrong",{m["prediction_id"] for m in detail["matches"]})
            fp=next(r for r in detail["false_positives"] if r["prediction_id"]=="p-wrong")
            self.assertEqual((fp["image_id"],fp["kind"],fp["ground_truth_id"],fp["iou"]),
                             ("frame","wrong_class_matched","g120",1.0))
        html=render_report(payload,result)
        affected=[r for r in frames(html) if any(t.startswith("预测 p-wrong ") for t in titles(r,"预测"))]
        self.assertEqual(len(affected),2)
        for rects in affected:
            self.assertEqual(len(rects),120)
            self.assertEqual(titles(rects,"预测"),["预测 p-wrong · alien · 误报 · 匹配但错类"])
            self.assertEqual(rects[-1].attrib["stroke"],"#ffbb72")
            self.assertTrue(any(t.startswith("标注 g120 ") for t in titles(rects,"标注")))
        self.assertEqual(html.count("部分显示"),2)
        self.assertNotIn("诊断参考不是配对",html)
