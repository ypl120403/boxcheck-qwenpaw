"""Only absence from a complete match list can support an unmatched cell."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree as ET

from yolo_audit import audit_selected_predictions

ROOT=Path(__file__).resolve().parents[1]
UNKNOWN="配对明细已截断，无法确认"


def data():
    return dict(images=[dict(id="frame",width=1600,height=1600)],ground_truth_format="coco_xywh",
                ground_truth=[],runs=[dict(name="demo",format="coco_xywh",predictions=[])])


def box(id_,coordinates,label="WBC",**extra):
    return dict(id=id_,image_id="frame",bbox=coordinates,label=label,**extra)


def grid(i):
    return [20+(i%20)*45,20+(i//20)*42,12,12]


def ranked_case():
    payload=data()
    gt=payload["ground_truth"]
    pred=payload["runs"][0]["predictions"]
    for j in range(120):
        bounds=grid(j)
        gt.append(box(f"gs{j:03}",bounds))
        pred.append(box(f"a-stable-{j:03}",bounds,score=.80))
    for j in range(100):
        bounds=grid(120+j)
        gt.append(box(f"gc{j:03}",bounds))
        pred.extend((box(f"b-early-{j:03}",bounds,"RBC",score=.99),
                     box(f"c-late-{j:03}",bounds,score=.40)))
    # Both rule lists still include this prediction. Its known change would
    # sort after more than 80 unknown rows if sorted purely by record ID.
    gt.extend((box("g-rbc",[1000,1000,12,12],"RBC"),box("g-wbc",[1004,1000,12,12])))
    pred.append(box("z-confirmed",[1000,1000,12,12],score=.96))
    return payload


def fp_only_case():
    payload=data()
    bounds=[1000,1000,12,12]
    payload["ground_truth"].append(box("g-known",bounds))
    pred=payload["runs"][0]["predictions"]
    pred.extend((box("p-early",bounds,"RBC",score=.99),box("p-late",bounds,score=.96)))
    pred.extend(box(f"background-{j:03}",grid(j),score=.8) for j in range(121))
    return payload


def compare_html(payload):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        path=root/"case.json"
        path.write_text(json.dumps(payload),encoding="utf-8")
        subprocess.run([sys.executable,"-B",str(ROOT/"run_demo.py"),"--input",str(path),"--out",str(root)],
                       check=True,cwd=ROOT,capture_output=True)
        subprocess.run([sys.executable,"-B",str(ROOT/"html_report.py"),str(path),str(root/"audit.json"),
                        str(root/"standalone.html")],check=True,cwd=ROOT,capture_output=True)
        html=(root/"report.html").read_text(encoding="utf-8")
        standalone=(root/"standalone.html").read_text(encoding="utf-8")
        result=json.loads((root/"audit.json").read_text(encoding="utf-8"))
    table=html.split("<h3>同一预测，换规则后</h3><div class=\"scroll\">",1)[1].split("</table>",1)[0]+"</table>"
    return html,standalone,result["runs"][0]["rules"],[
        tuple(td.text for td in tr) for tr in ET.fromstring(table).findall("tbody/tr")]


class TestHtmlRuleComparisonTruncation(unittest.TestCase):
    def test_true_same_match_is_unknown_if_absent_from_one_truncated_list_and_confirmed_goes_first(self):
        payload=ranked_case()
        html,standalone,rules,rows=compare_html(payload)
        self.assertEqual(html,standalone)
        self.assertEqual(len(rows),80)
        self.assertIn("变化列表仅展示前 80 条",html)
        for mode in ("class_first","class_agnostic"):
            self.assertGreater(rules[mode]["diagnostics"]["omitted"]["matches"],0)
        stable=("demo","frame","a-stable-020")
        first_screened,other_screened=(rules[mode]["diagnostics"]["matches"] for mode in ("class_first","class_agnostic"))
        self.assertIn(stable[2],{r["prediction_id"] for r in first_screened})
        self.assertNotIn(stable[2],{r["prediction_id"] for r in other_screened})
        for mode in ("class_first","class_agnostic"):
            _,found=audit_selected_predictions(payload,mode,[stable])
            actual,owner=found[stable]
            self.assertEqual((actual["ground_truth_id"],actual["iou"],owner),("gs020",1.0,None))
            self.assertIs(actual["correct_class"],True)
        lookup={row[1]:row[2:] for row in rows}
        self.assertEqual(lookup["a-stable-020"],("gs020 · 正确",UNKNOWN))
        self.assertEqual(rows[0],("frame","z-confirmed","g-wbc · 正确","g-rbc · 错类"))
        self.assertEqual(rows[1][1],"a-stable-019")  # Relative ID ordering remains for unknowns.

    def test_fp_only_omissions_do_not_make_complete_match_lists_unknown(self):
        html,standalone,rules,rows=compare_html(fp_only_case())
        self.assertEqual(html,standalone)
        for mode in ("class_first","class_agnostic"):
            omitted=rules[mode]["diagnostics"]["omitted"]
            self.assertEqual(omitted["matches"],0)
            self.assertGreater(omitted["false_positives"],0)
        self.assertEqual(rows,[
            ("frame","p-early","无配对记录","g-known · 错类"),
            ("frame","p-late","g-known · 正确","无配对记录")])
        self.assertNotIn(UNKNOWN,html)
