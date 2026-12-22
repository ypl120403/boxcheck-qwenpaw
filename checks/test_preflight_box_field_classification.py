"""Only a validator's controlled field path can identify a coordinate error."""
from html import escape
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import boxcheck_preflight as preflight
from checks.test_native_compact_payload import run
from checks.test_preflight_cli import example

MARKER="sample.bbox<&>"


class TestPreflightBoxFieldClassification(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root=Path(folder.name)
        self.source=root/"case.json"
        self.output=root/"preflight.html"

    def invoke(self, data):
        original=(json.dumps(data,ensure_ascii=False)+"\n").encode("utf-8")
        self.source.write_bytes(original)
        result=run(("boxcheck_preflight.py","--case",self.source,"--out",self.output),"--json")
        self.assertEqual((result.returncode,result.stderr),(2,b""))
        self.assertEqual(self.source.read_bytes(),original)
        report=json.loads(result.stdout)
        self.assertEqual(report["status"],"blocked")
        self.assertEqual(len(report["issues"]),1)
        issue=report["issues"][0]
        self.assertIn(escape(issue["message"]),self.output.read_text(encoding="utf-8"))
        return issue

    def test_identifiers_with_bbox_text_are_not_mistaken_for_coordinate_problems(self):
        for change,wanted_field in (("image","images[1].id:"),("gt","ground_truth[1].id:"),
                                    ("prediction","runs[0].predictions[1].id:"),
                                    ("run","runs[1].name:"),
                                    ("unknown","runs[0].predictions[0].image_id:")):
            with self.subTest(change=change):
                data=example()
                if change=="image":
                    data["images"][0]["id"]=MARKER
                    data["images"].append(dict(data["images"][0]))
                elif change=="gt":
                    for g in data["ground_truth"][:2]:
                        g["id"]=MARKER
                elif change=="prediction":
                    for p in data["runs"][0]["predictions"][:2]:
                        p["id"]=MARKER
                elif change=="run":
                    for r in data["runs"]:
                        r["name"]=MARKER
                else:
                    data["runs"][0]["predictions"][0]["image_id"]=MARKER
                issue=self.invoke(data)
                self.assertEqual(issue["code"],"INVALID_CASE")
                self.assertEqual(issue["title"],"输入不符合框检规则")
                self.assertIn(wanted_field,issue["message"])
                self.assertIn(MARKER,issue["message"])
                self.assertNotIn(MARKER,self.output.read_text(encoding="utf-8"))

    def test_true_coordinate_whole_field_and_components_still_report_their_locations(self):
        for role,field in (("truth","ground_truth[0].bbox"),("prediction","runs[1].predictions[1].bbox")):
            for component in (None,0,1,2,3):
                with self.subTest(role=role,component=component):
                    data=example()
                    row=(data["ground_truth"][0] if role=="truth" else data["runs"][1]["predictions"][1])
                    if component is None:
                        row["bbox"]=[10,20]
                        location=field
                    else:
                        row["bbox"][component]="bad component"
                        location=f"{field}[{component}]"
                    issue=self.invoke(data)
                    self.assertEqual(issue["code"],"INVALID_COORDINATES")
                    self.assertEqual(issue["title"],"框坐标无法使用")
                    self.assertIn(location+":",issue["message"])

    def test_non_audit_cause_with_identical_text_remains_generic(self):
        self.source.write_text(json.dumps(example()),encoding="utf-8")
        def unavailable(_payload):
            try:
                raise ValueError("ground_truth[0].bbox: external synthetic reason")
            except ValueError as exc:
                raise preflight.CaseError("INVALID_CASE："+str(exc)) from exc
        with patch.object(preflight,"prepare_case",new=unavailable):
            result=preflight.inspect_case(self.source)
        self.assertEqual(result["issues"][0]["code"],"INVALID_CASE")
        self.assertIn("external synthetic reason",result["issues"][0]["message"])
