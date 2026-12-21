"""Independent public-contract QA: run with PYTHONPATH=<dir containing yolo_audit.py> python -B test_boxcheck_public.py -v."""
import copy
import math
import random
import unittest
from yolo_audit import AuditInputError, audit

RULES = ("class_first", "class_agnostic")
def pred(pid, xywh, label="cell", score=.8, image="A"):
    return dict(id=pid, image_id=image, label=label, score=score, bbox=xywh)
def gt(gid, xywh, label="cell", image="A"):
    return dict(id=gid, image_id=image, label=label, bbox=xywh)
def payload(g, p, fmt="coco_xywh", **kwargs):
    return dict(images=[dict(id="A", width=100, height=100),dict(id="B",width=100,height=100)],
                ground_truth=g, ground_truth_format="coco_xywh",
                runs=[dict(name="RUN",format=fmt,predictions=p)], **kwargs)
def rules(d):
    return audit(d)["runs"][0]["rules"]
def trio(rule):
    return tuple(rule["counts"][k] for k in ("tp","fp","fn"))
B=[10,20,40,20]
class PublicContractQA(unittest.TestCase):
    def assert_both(self, d, expect):
        r=rules(d)
        for k in RULES:
            self.assertEqual(trio(r[k]),expect)
        return r
    def test_01_missed_duplicate_background_are_distinct(self):
        gg=[gt("g1",B),gt("g2",[70,70,15,20])]
        pp=[pred("p1",B,score=.99),pred("p2",B,score=.9),pred("p3",[0,75,4,4],score=.8)]
        r=self.assert_both(payload(gg,pp),(1,2,1))
        for rule in r.values():
            self.assertEqual(rule["counts"]["duplicates"],1)
            self.assertEqual(rule["counts"]["background"],1)
            self.assertAlmostEqual(rule["metrics"]["precision"],1/3)
            self.assertAlmostEqual(rule["metrics"]["recall"],.5)
    def test_02_wrong_class_alone_is_not_tp(self):
        r=self.assert_both(payload([gt("g",B)],[pred("p",B,label="other")]),(0,1,1))
        for k in RULES:
            self.assertEqual(r[k]["counts"]["wrong_class_matched"],1)
    def test_03_same_data_gives_different_results_by_rule(self):
        r=rules(payload([gt("g",B)],[pred("wrong",B,label="other",score=.99),pred("right",B,score=.75)]))
        self.assertEqual(trio(r["class_first"]),(1,1,0))
        self.assertEqual(trio(r["class_agnostic"]),(0,2,1))
    def test_04_equivalent_coco_yolo_normalized(self):
        # (10,20,40,20) in 100x100 => center (30,30)/100
        d=payload([gt("g",B)],[pred("p",B)])
        y=payload([gt("g",B)],[pred("p",[.3,.3,.4,.2])],fmt="yolo_cxcywh")
        self.assert_both(d,(1,0,0))
        self.assert_both(y,(1,0,0))
    def test_05_no_cross_image_matching(self):
        self.assert_both(payload([gt("g",B)],[pred("p",B,image="B")]),(0,1,1))
    def test_06_zero_predictions(self):
        self.assert_both(payload([gt("g",B)],[]),(0,0,1))
    def test_07_zero_gt(self):
        r=self.assert_both(payload([],[pred("p",B)]),(0,1,0))
        self.assertEqual(r["class_first"]["counts"]["background"],1)
    def test_08_confidence_inclusive(self):
        d=payload([gt("g",B)],[pred("p",B,score=.5)],confidence_threshold=.5)
        self.assert_both(d,(1,0,0))
        d["confidence_threshold"]=.50001
        self.assert_both(d,(0,0,1))
    def test_09_iou_edge_inclusive(self):
        for t,ex in [(.5,(1,0,0)),(.50001,(0,1,1))]:
            self.assert_both(payload([gt("g",[0,0,20,10])],[pred("p",[0,0,10,10])],iou_threshold=t),ex)
    def test_10_tie_order_independent_of_prediction_order(self):
        pp=[pred("a",B),pred("z",B)]
        a=rules(payload([gt("g",B)],pp)); b=rules(payload([gt("g",B)],list(reversed(pp))))
        for k in RULES:
            self.assertEqual(a[k]["diagnostics"]["matches"], b[k]["diagnostics"]["matches"])
            self.assertEqual(a[k]["counts"]["duplicates"],1)
    def test_11_invalid_coordinate_formats(self):
        for fmt,b in [(None,B),("guess",B),("yolo_cxcywh",B),("coco_xywh",[-1,2,3,4]),("coco_xywh",[0,0,0,4]),("coco_xywh",[0,0,float("nan"),4])]:
            with self.subTest(fmt=fmt,b=b):
                som=payload([gt("g",B)],[pred("p",b)],fmt=fmt)
                if fmt is None: del som["runs"][0]["format"]
                with self.assertRaises(AuditInputError): rules(som)
    def test_12_input_not_modified(self):
        orig=payload([gt("g",B)],[pred("p",B)]); frozen=copy.deepcopy(orig)
        audit(orig)
        self.assertEqual(orig,frozen)
    def test_13_independent_oracle_random_grid_fixed_seed(self):
        # Boxes are exactly equal or pairwise disjoint. Independent multiset accounting
        # predicts class-first TP without using any greedy or IoU implementation.
        rng=random.Random(20261221)
        from collections import Counter
        for case in range(100):
            g=[]; p=[]; gn=Counter(); pn=Counter()
            for typ, target, counts in [("g",g,gn),("p",p,pn)]:
                for i in range(rng.randrange(10)):
                    key=(rng.choice(["A","B"]),rng.randrange(6),rng.choice(["cell","other"]))
                    img,j,c=key
                    b=[(j%3)*20,(j//3)*20,10,10]
                    v=gt(f"g{i}",b,c,img) if typ=="g" else pred(f"p{i}",b,c,rng.choice([.3,.8]),img)
                    target.append(v); counts[key]+=1
            result=rules(payload(g,p))
            ss=sum((gn&pn).values())
            self.assertEqual(trio(result["class_first"]),(ss,len(p)-ss,len(g)-ss))
            for k in RULES:
                t,f,n=trio(result[k])
                self.assertEqual(t+f,len(p)); self.assertEqual(t+n,len(g))
    def test_14_normalized_half_iou_matches_coco_including_small_boxes(self):
        # Geometry: P is the left half of G. Mathematically IoU=1/2 in both formats.
        for W in (40,100,416,640):
            for x in (1,3,9,13):
                for w in (2,4,10):
                    b=[x,10,w,10]
                    y=[(x+w/4)/W,.15,(w/2)/W,.1]
                    for fmt,bb in (("coco_xywh",[x,10,w/2,10]),("yolo_cxcywh",y)):
                        data=payload([gt("g",b)],[pred("p",bb)],fmt=fmt)
                        data["images"][0]["width"]=W
                        with self.subTest(W=W,x=x,w=w,fmt=fmt):
                            self.assert_both(data,(1,0,0))
                            data["iou_threshold"]=.500001
                            self.assert_both(data,(0,1,1))
    def test_15_two_runs_share_truth_and_have_separate_results(self):
        data=payload([gt("g",B)],[pred("p",B)])
        data["runs"].append(dict(name="ALT",format="coco_xywh",predictions=[pred("p",B,label="other")]))
        r=audit(data)["runs"]
        self.assertEqual([x["name"] for x in r],["RUN","ALT"])
        self.assertEqual(trio(r[0]["rules"]["class_first"]),(1,0,0))
        self.assertEqual(trio(r[1]["rules"]["class_first"]),(0,1,1))
        by_class={x["label"]:(x["tp"],x["fp"],x["fn"]) for x in r[1]["rules"]["class_first"]["per_class"]}
        self.assertEqual(by_class,{"cell":(0,0,1),"other":(0,1,0)})
    def test_16_detail_truncation_not_count_truncation(self):
        data=payload([gt(str(i),B) for i in range(200)],[])
        r=self.assert_both(data,(0,0,200))
        for k in RULES:
            d=r[k]["diagnostics"]
            self.assertGreater(d["omitted"]["misses"],0)
            self.assertEqual(len(d["misses"])+d["omitted"]["misses"],200)
    def test_17_reject_unknown_image_and_duplicate_ids(self):
        for d in (payload([gt("g",B,image="absent")],[pred("p",B)]),
                  payload([gt("g",B),gt("g",B)],[pred("p",B)]),
                  payload([gt("g",B)],[pred("p",B),pred("p",B)])):
            with self.assertRaises(AuditInputError): audit(d)
if __name__=="__main__": unittest.main()

