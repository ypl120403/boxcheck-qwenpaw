from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from boxcheck_review_ui import ReviewSession
from plugin.workbench import answer_review
from boxcheck_visual_review import rule_flip

class Contest031(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)
        self.s=ReviewSession()

    def selected(self, name, rule="class_first", reverse=False, share=True):
        info=self.s.example(name,self.p)
        q=dict(dataset=info["dataset"],id=info["images"][0]["id"],before="A",after="B",reverse=reverse,rule=rule,share=share,photo_id=info["photo_id"])
        html=self.s.view(q,self.p)
        return html,self.s.receipt[1] if share else None

    def test_blue_example_uses_real_bundled_imports_photo_and_receipt(self):
        page,r=self.selected("01")
        self.assertEqual([x["counts"] for x in r["runs"]],[dict(tp=1,fp=1,fn=1),dict(tp=2,fp=0,fn=0)])
        self.assertEqual(r["rule_flip"]["status"],"unchanged")
        self.assertIn("data:image/png",page)
        self.assertIn('id="rule-flip"',page)
        self.assertIn('id="diagnostic-advice"',page)
        self.assertIn("NMS",r["diagnostic_advice"])
        self.assertIn("1/1",r["diagnostic_advice"])
        self.assertIn("不是",r["diagnostic_advice"])
        summary=answer_review(r,"summary")
        self.assertIn(r["diagnostic_advice"],summary)
        self.assertIn("Rule-Flip",summary)

    def test_receipt_explains_unchanged_truth_and_does_not_assert_nms(self):
        _,r=self.selected("01")
        summary=answer_review(r,"summary")
        self.assertIn("人工标注未改变",summary)
        self.assertIn("A漏检→B正确匹配",summary)
        dup=answer_review(r,"item",run="A",box_id="pred:00002")
        self.assertIn("没有 NMS 执行证据",dup)
        self.assertIn("不评价模型能力",dup)
        good=answer_review(r,"item",run="B",box_id="pred:00002")
        self.assertIn("同名框仅在所属预测路中有效",good)
        self.assertNotIn("pred:00003",good)

    def test_cross_rule_flip_is_tie_to_b_not_reversal_and_scope_is_preserved(self):
        page,r=self.selected("02","class_agnostic")
        v=r["rule_flip"]
        self.assertEqual(v["status"],"tie_to_winner")
        self.assertIsNone(v["class_first"]["winner"])
        self.assertEqual(v["class_agnostic"]["winner"],"B")
        self.assertEqual(v["class_first"]["counts"],{"A":{"tp":2,"fp":0,"fn":0},"B":{"tp":2,"fp":0,"fn":0}})
        self.assertEqual(v["class_agnostic"]["counts"],{"A":{"tp":0,"fp":2,"fn":2},"B":{"tp":2,"fp":0,"fn":0}})
        self.assertIn("2/2",r["diagnostic_advice"])
        self.assertIn("类别",r["diagnostic_advice"])
        self.assertIn("平局",page)
        self.assertIn("B",answer_review(r,"summary"))
        # Lane-order reversal must not change rank identities.
        q=dict(dataset=self.s.key,id=r["image_id"],before="A",after="B",rule="class_agnostic",reverse=True,share=True)
        self.s.view(q,self.p)
        self.assertEqual(self.s.receipt[1]["rule_flip"],v)

    def test_missing_and_wrong_size_revoke_then_confirmed_zero(self):
        self.selected("01")
        with self.assertRaisesRegex(ValueError,"tile.txt"):
            self.s.example("03",self.p)
        self.assertIsNone(self.s.receipt)
        self.assertIsNone(self.s.key)
        with self.assertRaisesRegex(ValueError,"拒绝叠框"):
            self.s.example("03-wrong-size",self.p)
        self.assertIsNone(self.s.receipt)
        self.assertIsNone(self.s.key)
        html,r=self.selected("03-empty")
        self.assertTrue(all(x["counts"]=={"tp":0,"fp":0,"fn":0} for x in r["runs"]))
        self.assertIsNone(r["diagnostic_advice"])
        self.assertNotIn('id="diagnostic-advice"',html)

    def test_example_whitelist(self):
        self.selected("01")
        for bad in ("../",{},None,"049"):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.s.example(bad,self.p)
        # No old consent after any attempted dataset change.
        self.assertIsNone(self.s.receipt)

    def test_rank_codes_and_exact_fraction(self):
        def r(name, f, a):
            return {"name":name,"rules":{"class_first":{"counts":dict(zip(("tp","fp","fn"),f))},"class_agnostic":{"counts":dict(zip(("tp","fp","fn"),a))}}}
        cases=[
            ([r("A",(2,0,0),(0,2,2)),r("B",(0,2,2),(2,0,0))],"reversal"),
            ([r("A",(2,0,0),(1,1,1)),r("B",(0,2,2),(1,1,1))],"winner_to_tie"),
            ([r("A",(1,1,1),(2,2,2)),r("B",(2,2,2),(1,1,1))],"unchanged"),
            ([r("A",(0,0,0),(0,0,0)),r("B",(0,0,0),(0,0,0))],"unchanged"),
            # Scores change but ranking does not.
            ([r("A",(5,2,1),(4,2,2)),r("B",(2,2,2),(1,2,3))],"unchanged"),
        ]
        for rows,status in cases:
            with self.subTest(status=status): self.assertEqual(rule_flip(rows)["status"],status)
