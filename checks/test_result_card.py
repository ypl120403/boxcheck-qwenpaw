import copy
import json
from pathlib import Path
import tempfile
import unittest

from boxcheck_card import CaseError, ReceiptFeed, prepare_case, render_html, glossary_html

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "examples" / "preview"


def fixture():
    g={"id":"g","image_id":"im","label":"mark","bbox":[2,3,6,8]}
    p={"id":"p","image_id":"im","label":"mark","bbox":[2,3,6,8],"score":0.9}
    return {"images":[{"id":"im","width":50,"height":50}],"ground_truth_format":"coco_xywh",
            "ground_truth":[g],"runs":[{"name":"A","format":"coco_xywh","predictions":[p]}]}


def event(**data):
    return {"object":"content","status":"completed","type":"data","data":{
        "name":"boxcheck_audit_selected","call_id":"c1",**data}}


def tool(case,key="A",**extra):
    return json.dumps({"input_sha256":case.digest,"counts":{key:{"TP":1,"FP":0,"FN":0}},**extra})


class Preflight(unittest.TestCase):
    def test_distinguish_no_image_no_truth_and_empty_scene(self):
        d=fixture()
        self.assertEqual(prepare_case(d).report["ground_truth_count"],1)
        d["ground_truth"]=[]
        self.assertEqual(prepare_case(d).report["ground_truth_count"],0)
        self.assertEqual(prepare_case(d).report["runs"][0]["rules"]["class_first"]["counts"]["fp"],1)
        del d["ground_truth"]
        with self.assertRaisesRegex(CaseError,"MISSING_GROUND_TRUTH"):
            prepare_case(d)
        d["images"]=[]
        with self.assertRaisesRegex(CaseError,"MISSING_IMAGES"):
            prepare_case(d)

    def test_invalid_coordinates_fail_before_call(self):
        d=fixture()
        d["runs"][0]["predictions"][0]["bbox"]=[-9,1,3,4]
        with self.assertRaisesRegex(CaseError,"INVALID_CASE.*outside image bounds"):
            prepare_case(d)

    def test_missing_runs_are_not_confused_with_zero_predictions(self):
        d=fixture()
        d["runs"][0]["predictions"]=[]
        self.assertEqual(prepare_case(d).report["runs"][0]["rules"]["class_first"]["counts"]["fn"],1)
        del d["runs"]
        with self.assertRaisesRegex(CaseError,"MISSING_PREDICTIONS"):
            prepare_case(d)


class Receipt(unittest.TestCase):
    def setUp(self):
        self.case=prepare_case(fixture())
        self.feed=ReceiptFeed(self.case,strict=False)

    def test_keep_pending_without_matching_call_and_before_completion(self):
        self.feed.accept(event(output=tool(self.case)))
        self.assertIsNone(self.feed.accepted)
        self.feed.accept(event(arguments='{"case_id":"selected"}'))
        reading=event(output=tool(self.case))
        reading["status"]="in_progress"
        self.feed.accept(reading)
        self.assertIsNone(self.feed.accepted)

    def test_trace_lifecycle_requires_match_and_canonical_truth(self):
        self.feed.accept(event(arguments='{"case_id":"selected"}'))
        self.feed.accept(event(call_id="other",output=tool(self.case)))
        self.assertIsNone(self.feed.accepted)
        bad=json.loads(tool(self.case));bad["counts"]["A"]["TP"]=0
        self.feed.accept(event(output=json.dumps(bad)))
        self.assertIsNone(self.feed.accepted)
        self.assertIn("COUNT_MISMATCH",repr(self.feed.issues))
        self.feed.accept(event(output=tool(self.case)))
        self.assertIsNotNone(self.feed.accepted)
        page=render_html(self.feed)
        self.assertIn("已核对工具回执",page)
        self.assertIn("本地确定性复算",page)

    def test_counts_match_but_different_hash_rejected(self):
        self.feed.accept(event(arguments='{"case_id":"selected"}'))
        bad=json.loads(tool(self.case));bad["input_sha256"]="0"*64
        self.feed.accept(event(output=json.dumps(bad)))
        self.assertIsNone(self.feed.accepted)
        self.assertIn("HASH_MISMATCH",repr(self.feed.issues))

    def test_no_tool_route_does_not_display_audit_counts(self):
        msg={"object":"response","status":"completed","id":"r","output":[]}
        self.feed.accept(msg)
        page=render_html(self.feed)
        self.assertIn("没有可核对的框检工具结果",page)
        self.assertNotIn("已核对工具回执",page)
        glossary=glossary_html()
        self.assertIn("真实目标没有被正确检出",glossary)
        self.assertNotIn(">11<",glossary)

    def test_render_escapes_user_controlled_labels_and_names(self):
        d=fixture()
        d["runs"][0]["name"]='<script>alert(1)</script>'
        c=prepare_case(d); f=ReceiptFeed(c,strict=False)
        f.accept(event(arguments='{"case_id":"selected"}'))
        f.accept(event(output=tool(c,key=d["runs"][0]["name"])))
        page=render_html(f)
        self.assertIn("&lt;script&gt;",page)
        self.assertNotIn("<script>",page)

    def test_synthetic_replay_result_precedes_final_and_never_claims_real_console(self):
        p=FIXTURES/"synthetic-console.sse"
        case_path=FIXTURES/"synthetic-case.json"
        case=prepare_case(json.loads(case_path.read_text()))
        feed=ReceiptFeed(case)
        for raw in p.read_text().splitlines():
            if raw.startswith('data: {'):
                feed.accept(json.loads(raw[6:]))
                if feed.accepted:
                    break
        self.assertIsNotNone(feed.accepted)
        self.assertFalse(feed.complete)
        html=render_html(feed)
        self.assertIn("a-dup",html)
        self.assertIn("b-low",html)
        self.assertIn("0.490000",html)
        self.assertIn("合成样例回放（不是真实 QwenPaw 调用）",html)

    def test_duplicate_call_id_cannot_cross_response_or_session(self):
        self.feed.accept({"object":"response","status":"created","id":"a","session_id":"user-turn-1"})
        self.feed.accept(event(arguments='{"case_id":"selected"}'))
        self.feed.accept({"object":"response","status":"created","id":"b","session_id":"user-turn-2"})
        self.feed.accept(event(output=tool(self.case)))
        self.assertTrue(self.feed.blocked)
        self.assertIsNone(self.feed.accepted)
        self.assertIn("CROSS_RESPONSE",repr(self.feed.issues))

    def test_replay_draws_svg_with_truth_and_prediction_on_original_coordinate_frame(self):
        d=fixture()
        d["runs"][0]["predictions"]=[
            d["runs"][0]["predictions"][0],
            {"id":"p-ear","image_id":"im","label":"mark","bbox":[2,3,6,8],"score":0.7},
        ]
        case=prepare_case(d)
        feed=ReceiptFeed(case,strict=False)
        feed.accept(event(arguments='{"case_id":"selected"}'))
        feed.accept(event(output=json.dumps({"input_sha256":case.digest,"counts":{"A":{"TP":1,"FP":1,"FN":0}}})))
        rendered=render_html(feed)
        self.assertIn('viewBox="0 0 50 50"',rendered)
        self.assertIn('class="gtbox" x="2" y="3" width="6" height="8"',rendered)
        self.assertIn('class="predbox" x="2" y="3" width="6" height="8"',rendered)
        self.assertIn('坐标示意，不是原图',rendered)

    def test_strict_cli_rejects_missing_envelope_and_mismatching_thresholds(self):
        f=ReceiptFeed(self.case)
        f.accept(event(arguments='{"case_id":"selected"}'))
        self.assertIn("MISSING_RESPONSE_ENVELOPE",f.issues)
        f.accept({"object":"response","status":"created","id":"rr","session_id":"ss",
                  "metadata":{"turn_id":"turn1"}})
        f.accept(event(arguments='{"case_id":"selected"}'))
        f.accept(event(output=tool(self.case, iou_threshold=0.3, confidence_threshold=0.0)))
        self.assertIsNone(f.accepted)
        self.assertIn("THRESHOLD_MISMATCH",f.issues)
        f.accept(event(output=tool(self.case, iou_threshold=0.5, confidence_threshold=0.0)))
        self.assertIsNotNone(f.accepted)

    def test_explicit_image_049_must_be_exact_public_original(self):
        from boxcheck_card import with_image_049
        data=fixture()
        ident="000000000049"
        data["images"]=[{"id":ident,"width":381,"height":500}]
        data["ground_truth"][0]["image_id"]=ident
        data["runs"][0]["predictions"][0]["image_id"]=ident
        case=prepare_case(data)
        with tempfile.TemporaryDirectory() as tmp:
            fake=Path(tmp)/"not-target.jpg"
            fake.write_bytes(b"not-the-official-public-049")
            with self.assertRaisesRegex(CaseError,"IMAGE_049_HASH_MISMATCH"):
                with_image_049(case,fake)
