"""Use both offline CLIs to test the two independent detail limits."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def case(truth, false_positives):
    def box(id_, bounds, **extra):
        return dict(id=id_, image_id="frame", label="square", bbox=bounds, **extra)
    return dict(images=[dict(id="frame", width=1000, height=1000)],
                ground_truth_format="coco_xywh",
                ground_truth=[box(f"g{i:03}",[10+(i%11)*20,10+(i//11)*20,10,10]) for i in range(truth)],
                runs=[dict(name="demo", format="coco_xywh", predictions=[
                    box(f"p{i:03}",[900,900,10,10],score=.9) for i in range(false_positives)])])


def command(filename,*args):
    return subprocess.run([sys.executable,"-B",str(ROOT/filename),*(str(a) for a in args)],
                          cwd=ROOT,check=True,capture_output=True)


class TestDiagnosticTableCounts(unittest.TestCase):
    def test_each_rule_counts_only_rendered_rows_and_reports_two_distinct_limits(self):
        # GT has no overlap with prediction: every prediction is FP and every GT is FN.
        for truth,fp,hidden,core_omitted in ((60,60,0,0),(61,60,1,0),
                                             (100,100,80,0),(121,99,99,1)):
            with self.subTest(truth=truth,fp=fp), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                source=root/"source.json"
                source.write_text(json.dumps(case(truth,fp)),encoding="utf-8")
                command("run_demo.py","--input",source,"--out",root)
                command("html_report.py",source,root/"audit.json",root/"standalone.html")
                report=root/"report.html"
                self.assertEqual((root/"standalone.html").read_bytes(),report.read_bytes())
                data=json.loads((root/"audit.json").read_text(encoding="utf-8"))
                for rule in data["runs"][0]["rules"].values():
                    self.assertEqual((rule["counts"]["tp"],rule["counts"]["fp"],rule["counts"]["fn"]),
                                     (0,fp,truth))
                    self.assertEqual(sum(rule["diagnostics"]["omitted"].values()),core_omitted)
                html=report.read_text(encoding="utf-8")
                sections=re.findall(r'<details><summary>(框级记录[^<]*)</summary>.*?(<table>.*?</table>).*?<small>([^<]*)</small></details>',html)
                self.assertEqual(len(sections),2)
                for heading,table,note in sections:
                    rows=ET.fromstring(table).findall("tbody/tr")
                    self.assertEqual(len(rows),120)
                    self.assertEqual([r[2].text for r in rows],
                                     [f"p{i:03}" for i in range(fp)]+["—"]*(120-fp))
                    self.assertEqual(heading,"框级记录 · 120 条可见记录"
                                     +(f"（本表未显示 {hidden} 条）" if hidden else ""))
                    self.assertIn(f"核心明细省略：{core_omitted} 条",note)
