"""Acceptance for the public offline review experience. Synthetic data only."""
import base64, copy, json, tempfile, unittest
from pathlib import Path
from boxcheck_visual_review import build_review,to_html
import boxcheck_review_ui as ui
from checks.test_visual_review import png

ROOT=Path(__file__).resolve().parents[1]
def demo():return json.loads((ROOT/"examples/demo.json").read_text())
class ReviewUX(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.p=Path(self.tmp.name)
    def test_coordinate_only_and_image_refusal(self):
        q=dict(mode="case",payload=json.dumps(demo()),id="01-miss",before="A-baseline",after="B-control",reverse=False,kind="unverified")
        html=ui.render(q,self.p)
        self.assertIn("坐标示意",html);self.assertNotIn("data:image/",html)
        for blob in (base64.b64encode(png(181,100)).decode(),""):
            with self.subTest(blob=blob[:4]),self.assertRaises(ValueError):
                ui.render(dict(q,photo=blob),self.p)
    def test_session_catalog_and_direction_without_resubmitting(self):
        book=ui.ReviewSession()
        info=book.bind(dict(mode="demo"),self.p)
        self.assertEqual([i["id"] for i in info["images"]],["01-miss","02-duplicate","03-rule-shift"])
        self.assertEqual(info["runs"],["A-baseline","B-control"])
        q=dict(dataset=info["dataset"],id="01-miss",before=info["runs"][0],after=info["runs"][1],reverse=False)
        self.assertIn('修复的漏检（1）：<a',book.view(q,self.p))
        self.assertIn('新增的漏检（1）：<a',book.view(dict(q,reverse=True),self.p))
        old=info["dataset"];book.bind(dict(mode="demo"),self.p)
        with self.assertRaises(ValueError):book.view(dict(q,dataset=old),self.p)
    def test_rules_thresholds_and_recovery(self):
        book=ui.ReviewSession(); info=book.bind(dict(mode="demo"),self.p)
        q=dict(dataset=info["dataset"],id="03-rule-shift",before=info["runs"][0],after=info["runs"][1],reverse=False)
        for spec,num in (({},0),({"rule":"class_agnostic"},2),({"iou":.7},1),({},0)):
            self.assertIn(f"修复的漏检（{num}）",book.view(dict(q,**spec),self.p))
        for bad in ({"conf":True},{"conf":1.2},{"iou":0},{"iou":None},{"rule":"guess"}):
            with self.subTest(bad=bad),self.assertRaises(ValueError):book.view(dict(q,**bad),self.p)
    def test_errors_list_valid_choices(self):
        for img,b,r in (("bad","A-baseline","01-miss"),("01-miss","bad","A-baseline")):
            with self.assertRaisesRegex(ValueError,r):build_review(demo(),img,b,"B-control")
    def test_clickable_duplicate_owner_and_scoped_targets(self):
        for before,after,lane in (("A-baseline","B-control","0"),("B-control","A-baseline","1")):
            h=to_html(build_review(demo(),"02-duplicate",before,after))
            for identifier,ref in (("a2","pred-"+lane+"-1"),("g2","gt-"+lane+"-0"),("a1","pred-"+lane+"-0")):
                self.assertIn(f'id="{ref}"',h);self.assertIn(f'<a href="#{ref}">{identifier}</a>',h)
    def test_app_contract(self):
        html=(ROOT/"review_ui/index.html").read_text(encoding="utf-8")
        for element in ('id="demo"','<select id="image-id"','id="rule"','id="iou"','id="conf"','id="wizard"','id="wizard-confirm"','id="stale"'):
            self.assertIn(element,html)
        self.assertNotRegex(html,r'id="photo"[^>]*required')
        cmd=(ROOT/"START-WINDOWS.cmd").read_text(encoding="utf-8")
        self.assertIn("--open-browser",cmd)
        doc=(ROOT/"README-VISUAL-REVIEW.md").read_text(encoding="utf-8")
        self.assertIn("--image-id 01-miss",doc.split("```")[1])
    def test_image_metadata_real_sizes_not_guess(self):
        for w,h in [(123,47),(72,155)]:
            self.assertEqual(ui.photo_dims(png(w,h)),(w,h))
        with self.assertRaises(ValueError):ui.photo_dims(b"invalid")
    def test_swap_reuses_verified_geometry_and_keeps_lane_ids(self):
        from unittest.mock import patch
        book=ui.ReviewSession(); bound=book.bind({"mode":"demo"},self.p)
        q=dict(dataset=bound["dataset"],id="01-miss",before=bound["runs"][0],after=bound["runs"][1],reverse=False)
        book.view(q,self.p)
        with patch.object(ui,"build_review",side_effect=AssertionError("recomputed on pure swap")):
            self.assertIn("新增的漏检（1）",book.view(dict(q,reverse=True),self.p))
        self.assertIn("修复的漏检（1）",book.view(q,self.p))
    def test_bad_threshold_is_valueerror_not_overflow(self):
        book=ui.ReviewSession(); info=book.bind({"mode":"demo"},self.p)
        with self.assertRaises(ValueError):book.view(dict(dataset=info["dataset"],id="01-miss",before="A-baseline",after="B-control",reverse=False,iou=10**500),self.p)
    def test_old_visual_model_still_displays_without_invented_owner(self):
        review=build_review(demo(),"02-duplicate","A-baseline","B-control")
        for r in review["runs"]:r.pop("matches",None);r.pop("filtered",None)
        page=to_html(review)
        self.assertIn("重复框",page);self.assertNotIn("缺省占位",page)
        self.assertNotIn('href="#pred-0-0">a1</a>',page)
    def test_duplicate_group_has_three_real_targets_and_shows_filtered(self):
        review=build_review(demo(),"02-duplicate","A-baseline","B-control")
        page=to_html(review)
        self.assertIn('href="#fp-0-0"',page)
        group=page.split('id="fp-0-0"',1)[1].split("</g>",1)[0]
        for marker in ("a2","g2","a1"):self.assertIn(marker,group)
        x=demo();x["confidence_threshold"]=0.7
        h=to_html(build_review(x,"02-duplicate","A-baseline","B-control"))
        self.assertIn("低于置信度而过滤：1",h)
    def test_bound_controls_and_navigation(self):
        from html.parser import HTMLParser
        controls={}
        class P(HTMLParser):
            def handle_starttag(self,tag,attrs):
                a=dict(attrs)
                if "id" in a:controls[a["id"]]=a
        P().feed((ROOT/"review_ui/index.html").read_text(encoding="utf-8"))
        self.assertIn("disabled",controls["photo"])
        for s in ("prev-image","next-image","iou","conf","rule"):self.assertIn(s,controls)
