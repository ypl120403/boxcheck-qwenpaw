import copy
import json
import unittest

from yolo_audit import AuditInputError, audit

def gt(i, label, bbox, image="x"):
    return dict(id=i, label=label, bbox=bbox, image_id=image)

def pred(i, label, bbox, score, image="x"):
    return dict(gt(i,label,bbox,image), score=score)

def payload(truth=(), preds=(), fmt="coco_xywh"):
    return {"images":[{"id":"x","width":100,"height":100}],
            "ground_truth_format":"coco_xywh","ground_truth":list(truth),
            "runs":[{"name":"A","format":fmt,"predictions":list(preds)}]}

class AuditTests(unittest.TestCase):
    def test_miss_duplicate_background_separated(self):
        g=gt("g1","A",[10,10,20,20])
        miss=gt("g2","A",[30,30,20,20])
        rows=[pred("p1","A",g["bbox"],.9),pred("p2","A",g["bbox"],.8),pred("p3","A",[70,70,5,5],.7)]
        p=audit(payload([g,miss],rows))["runs"][0]["rules"]["class_first"]
        self.assertEqual([p["counts"][k] for k in ("tp","fp","fn","duplicates","background")],[1,2,1,1,1])
        self.assertEqual(p["diagnostics"]["misses"][0]["ground_truth_id"],"g2")
    def test_match_rule_sensitivity_no_map_claim(self):
        g=gt("g1","A",[10,10,20,20])
        p=audit(payload([g],[pred("bad","B",g["bbox"],.99),pred("good","A",g["bbox"],.8)]))
        r=p["runs"][0]["rules"]
        self.assertEqual(r["class_first"]["counts"]["tp"],1)
        self.assertEqual(r["class_agnostic"]["counts"]["tp"],0)
        self.assertEqual(r["class_agnostic"]["counts"]["wrong_class_matched"],1)
        self.assertNotIn("mAP",r["class_first"]["metrics"])
    def test_cross_image_never_matches(self):
        raw=payload([gt("g","A",[10,10,20,20])],[pred("p","A",[10,10,20,20],.9,"y")])
        raw["images"].append({"id":"y","width":100,"height":100})
        self.assertEqual(audit(raw)["runs"][0]["rules"]["class_first"]["counts"]["tp"],0)
    def test_sort_scores_tie_break_ids(self):
        g=gt("g","A",[10,10,20,20]); ps=[pred("b","A",g["bbox"],.8),pred("a","A",g["bbox"],.8)]
        a=audit(payload([g],ps))
        b=audit(payload([g],reversed(ps)))
        self.assertEqual(a,b)
        self.assertEqual(a["runs"][0]["rules"]["class_first"]["diagnostics"]["matches"][0]["prediction_id"],"a")
    def test_yolo_center_matches_coco_pixel(self):
        g=gt("g","A",[25,25,50,50])
        p=audit(payload([g],[pred("p","A",[.5,.5,.5,.5],.8)],"yolo_cxcywh"))
        self.assertEqual(p["runs"][0]["rules"]["class_first"]["counts"]["tp"],1)
    def test_missing_format_rejected_even_empty(self):
        r=payload(); del r["runs"][0]["format"]
        with self.assertRaisesRegex(AuditInputError,"format"): audit(r)
        r=payload(); del r["ground_truth_format"]
        with self.assertRaisesRegex(AuditInputError,"ground_truth_format"): audit(r)
    def test_wrong_yolo_coordinates_rejected(self):
        with self.assertRaisesRegex(AuditInputError,"image bounds"):
            audit(payload([], [pred("p","A",[30,30,20,20],.8)],"yolo_cxcywh"))
    def test_score_threshold_inclusive(self):
        z=payload([gt("g","A",[10,10,20,20])],[pred("p","A",[10,10,20,20],.5)])
        z["confidence_threshold"]=.5
        self.assertEqual(audit(z)["runs"][0]["rules"]["class_first"]["counts"]["tp"],1)
        z["confidence_threshold"]=.5001
        self.assertEqual(audit(z)["runs"][0]["rules"]["class_first"]["counts"]["tp"],0)
    def test_iou_threshold_inclusive(self):
        z=payload([gt("g","A",[0,0,20,20])],[pred("p","A",[0,0,10,20],.9)])
        self.assertEqual(audit(z)["runs"][0]["rules"]["class_first"]["counts"]["tp"],1)
    def test_yolo_decimal_conversion_iou_threshold(self):
        g=gt("g","A",[3,10,2,10])
        z=payload([g],[pred("p","A",[.0875,.15,.025,.1],.9)],"yolo_cxcywh")
        z["images"][0]["width"]=40
        for mode in ("class_first","class_agnostic"):
            report=audit(z)["runs"][0]["rules"][mode]
            self.assertEqual(report["counts"]["tp"],1)
            self.assertEqual(report["diagnostics"]["matches"][0]["iou"],.5)
        z["iou_threshold"]=.500000000002
        self.assertEqual(audit(z)["runs"][0]["rules"]["class_first"]["counts"]["tp"],0)
    def test_unrepresentable_iou_threshold_rejected(self):
        z=payload()
        z["iou_threshold"]=1e-14
        with self.assertRaisesRegex(AuditInputError,"1e-12"):
            audit(z)

    def test_unknown_image_duplicate_and_non_finite_rejected(self):
        with self.assertRaisesRegex(AuditInputError,"unknown image_id"):
            audit(payload([], [pred("p","A",[10,10,20,20],.5,"y")]))
        g=gt("g","A",[10,10,20,20])
        with self.assertRaisesRegex(AuditInputError,"duplicate id"): audit(payload([g,g]))
        with self.assertRaisesRegex(AuditInputError,"finite"):
            audit(payload([], [pred("p","A",[10,10,20,20],float("nan"))]))
    def test_contract_empty_and_json_stability(self):
        z=payload(); frozen=copy.deepcopy(z); report=audit(z)
        self.assertEqual(z,frozen)
        self.assertEqual(report,json.loads(json.dumps(report,allow_nan=False)))
        self.assertIsNone(report["runs"][0]["rules"]["class_first"]["metrics"]["precision"])
    def test_limits_before_pairing(self):
        z=payload([gt(str(i),"A",[10,10,20,20]) for i in range(1001)],
                  [pred(str(i),"A",[10,10,20,20],.5) for i in range(1001)])
        with self.assertRaisesRegex(AuditInputError,"pair budget"): audit(z)
    def test_duplicate_run_names_rejected(self):
        z=payload(); z["runs"].append(copy.deepcopy(z["runs"][0]))
        with self.assertRaisesRegex(AuditInputError,"duplicate run name"): audit(z)

if __name__ == "__main__":
    unittest.main()
