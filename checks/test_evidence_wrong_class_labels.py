"""Only true wrong-class pairs name the confirmed labels in an existing reason."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import boxcheck_evidence
from yolo_audit import audit, audit_selected_predictions

ROOT=Path(__file__).resolve().parents[1]
TRUE="训练标签 <&> 核对"
PRED={"A":"预测甲 <a>&","B":"预测乙 &<b>"}
BACKGROUND="按当前审计精度未记录到非零重叠；极小的正重叠可能被舍入为零"


def case():
    names=[f"i{j:03}" for j in range(121)]
    images=[dict(id=image,width=100,height=100) for image in names]
    truth=[dict(id=f"gt:{j:03}",image_id=image,label=TRUE if j==120 else "前排标注",
                bbox=[10,10,20,20]) for j,image in enumerate(names)]
    runs=[dict(name=name,format="coco_xywh",predictions=[
        dict(id=f"p{j:03}",image_id=image,label=label,bbox=[10,10,20,20],score=.9)
        for j,image in enumerate(names)]) for name,label in PRED.items()]
    runs[0]["predictions"].append(dict(id="background",image_id="i119",label=PRED["A"],
                                        bbox=[70,10,20,20],score=.9))
    runs[1]["predictions"].append(dict(id="under-floor",image_id="i120",label=PRED["B"],
                                        bbox=[70,10,20,20],score=.1))
    return dict(images=images,ground_truth_format="coco_xywh",ground_truth=truth,
                confidence_threshold=.25,runs=runs)


def request(rule,frames):
    return dict(action="explain",rule=rule,
                frames=[dict(run=run,image_id=image,prediction_id=pid) for run,image,pid in frames])


def command(where, source, query, format_):
    req=where/"request.json"
    req.write_text(json.dumps(query),encoding="utf-8")
    return subprocess.run([sys.executable,"-B",str(ROOT/"boxcheck_evidence.py"),
                           str(source),str(req),"--format",format_],check=False,cwd=ROOT,
                          capture_output=True,encoding="utf-8")


def expected_reason(run):
    return f"与标注匹配，但类别不同：标注类别「{TRUE}」，预测类别「{PRED[run]}」"


class TestWrongClassEvidenceLabels(unittest.TestCase):
    def test_both_rules_and_run_qualified_targets_retain_the_exact_labels_beyond_cap(self):
        payload=case()
        for run in audit(payload)["runs"]:
            for rule in run["rules"].values():
                diagnostics=rule["diagnostics"]
                self.assertEqual(diagnostics["omitted"]["matches"],1)
                self.assertNotIn("p120",{r["prediction_id"] for r in diagnostics["matches"]})
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            source=base/"case.json"
            source.write_text(json.dumps(payload,ensure_ascii=False),encoding="utf-8")
            for rule in ("class_first","class_agnostic"):
                with self.subTest(rule=rule):
                    query=request(rule,[("B","i120","p120"),("A","i120","p120"),
                                        ("A","i119","background")])
                    result=command(base,source,query,"json")
                    self.assertEqual((result.returncode,result.stderr),(0,""))
                    values=json.loads(result.stdout)
                    self.assertEqual(values["rule"],rule)
                    frames=values["frames"]
                    self.assertEqual([f["run"] for f in frames],["B","A","A"])
                    for frame,run in zip(frames,("B","A")):
                        self.assertEqual(frame,dict(run=run,image_id="i120",prediction_id="p120",
                                                   kind="wrong_class_matched",reason=expected_reason(run),
                                                   ground_truth_id="gt:120",iou=1.0,prediction_label=PRED[run],
                                                   confidence=.9,occupied_by=None))
                    self.assertEqual((frames[2]["kind"],frames[2]["reason"]),("background",BACKGROUND))
                    result=command(base,source,query,"html")
                    self.assertEqual((result.returncode,result.stderr),(0,""))
                    self.assertIn("标注类别「训练标签 &lt;&amp;&gt; 核对」",result.stdout)
                    self.assertIn("预测类别「预测乙 &amp;&lt;b&gt;」",result.stdout)
                    self.assertIn("预测类别「预测甲 &lt;a&gt;&amp;」",result.stdout)
                    self.assertNotIn(PRED["A"],result.stdout)
                    self.assertNotIn(TRUE,result.stdout)

    def test_contradictory_wrong_class_record_cannot_guess_labels(self):
        payload=case()
        selected=("B","i120","p120")
        report,records=audit_selected_predictions(payload,"class_first",[selected])
        row,owner=records[selected]
        self.assertEqual(row["kind"],"wrong_class_matched")
        for alteration in (dict(ground_truth_id=None),dict(ground_truth_id="gt:119"),
                           dict(image_id="i119"),dict(prediction_label="错误的冗余类别"),
                           dict(correct_class=True),dict(correct_class=1),dict(correct_class="false")):
            with self.subTest(alteration=alteration):
                altered={selected:(dict(row,**alteration),owner)}
                with (patch.object(boxcheck_evidence,"audit_selected_predictions",return_value=(report,altered)),
                      patch.object(boxcheck_evidence,"_audit_explain_subset",return_value=(report,altered))):
                    with self.assertRaises(boxcheck_evidence.EvidenceError) as failure:
                        boxcheck_evidence.resolve(payload,request("class_first",[selected]))
                self.assertEqual(failure.exception.code,"EVIDENCE_UNAVAILABLE")
        exact={selected:(dict(row,correct_class=False),owner)}
        with (patch.object(boxcheck_evidence,"audit_selected_predictions",return_value=(report,exact)),
              patch.object(boxcheck_evidence,"_audit_explain_subset",return_value=(report,exact))):
            result=boxcheck_evidence.resolve(payload,request("class_first",[selected]))
        self.assertEqual(result["frames"][0]["reason"],expected_reason("B"))
