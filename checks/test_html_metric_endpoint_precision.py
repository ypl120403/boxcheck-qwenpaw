"""HTML metric formatting must not turn an interior ratio into an endpoint."""
from html import unescape
import json
from pathlib import Path
import re
import tempfile
import unittest

from checks.test_native_compact_payload import run
from checks.test_preflight_cli import example
from html_report import pct, render_report
from yolo_audit import audit


def native_fixture(folder):
    images=[dict(id=i,width=128,height=128) for i in range(1,101)]
    truth,good,bad=[],[],[]
    for im in images:
        for j in range(25):
            x,y=5+20*(j%5),5+20*(j//5)
            row=dict(image_id=im["id"],category_id=1,bbox=[x,y,10,10])
            truth.append(dict(row,id=len(truth)+1))
            good.append(dict(row,score=.9))
            bad.append(dict(row,bbox=[x+10,y,10,10],score=.9))
    runs={"near-perfect":good[:-1],"near-zero":good[:1]+bad[1:],"perfect":good,
          "zero":bad[:1],"empty":[],"ordinary":good[:1250]}
    gt=folder/"gt.json"
    gt.write_text(json.dumps(dict(images=images,categories=[dict(id=1,name="cell")],annotations=truth)),
                  encoding="utf-8")
    args=["boxcheck_import_coco.py","--gt",gt]
    for name,rows in runs.items():
        predictions=folder/f"{name}.json"
        predictions.write_text(json.dumps(rows),encoding="utf-8")
        args+=["--result",name,predictions]
    return args


def shown_metrics(doc,name):
    block=doc.split(f"<h2>{name}</h2>",1)[1].split("</section>",1)[0]
    table=re.search(r"<tbody>(.*?)</tbody>",block,re.S)[1]
    rules=[tuple(unescape(v) for v in re.findall(r"<td>(.*?)</td>",tr)[-2:])
           for tr in re.findall(r"<tr>(.*?)</tr>",table,re.S)]
    f1=[unescape(v) for v in re.findall(r"<small>F1</small><em>(.*?)</em>",block)]
    return rules,f1


class TestHtmlMetricEndpointPrecision(unittest.TestCase):
    def test_actual_coco_import_and_both_html_entrypoints_keep_accurate_endpoints(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            normalized=root/"normalized.json"
            imported=run(native_fixture(root),"--payload-out",normalized)
            self.assertEqual((imported.returncode,imported.stderr),(0,b""))
            output=root/"output"
            demo=run(("run_demo.py","--input",normalized,"--out",output))
            self.assertEqual((demo.returncode,demo.stderr),(0,b""))
            stored=output/"audit.json"
            self.assertEqual(stored.read_bytes(),imported.stdout)
            standalone=root/"standalone.html"
            standalone_result=run(("html_report.py",normalized,stored,standalone))
            self.assertEqual((standalone_result.returncode,standalone_result.stdout,standalone_result.stderr),
                             (0,b"",b""))
            html=(output/"report.html").read_bytes()
            self.assertEqual(standalone.read_bytes(),html)
            text=html.decode("utf-8")
            expected={
                "near-perfect":((2499,0,1), ("100.0%","99.96%"),"99.98%"),
                "near-zero":((1,2499,2499), ("0.04%","0.04%"),"0.04%"),
                "perfect":((2500,0,0), ("100.0%","100.0%"),"100.0%"),
                "zero":((0,1,2500), ("0.0%","0.0%"),"0.0%"),
                "empty":((0,0,2500), ("—","0.0%"),"0.0%"),
                "ordinary":((1250,0,1250), ("100.0%","50.0%"),"66.7%"),
            }
            for group in json.loads(stored.read_bytes())["runs"]:
                name=group["name"]
                with self.subTest(name=name):
                    wanted_counts,table,card=expected[name]
                    for rule in group["rules"].values():
                        self.assertEqual(tuple(rule["counts"][k] for k in ("tp","fp","fn")),wanted_counts)
                    self.assertEqual(shown_metrics(text,name),([table]*2,[card]*2))

    def test_exotic_interior_bounds_are_escaped_and_other_formatting_is_preserved(self):
        class FloatOnce:
            calls=0
            def __float__(self):
                self.calls+=1
                return .999999

        boxed=FloatOnce()
        self.assertEqual(pct(boxed),">99.9%")
        self.assertEqual(boxed.calls,1)
        for value,wanted in ((None,"—"),(0,"0.0%"),(1,"100.0%"),(.333333,"33.3%"),
                            (1.1,"110.0%"),(float("inf"),"inf%"),(float("nan"),"nan%")):
            with self.subTest(value=value):
                self.assertEqual(pct(value),wanted)
        payload=example()
        report=audit(payload)
        for rule in report["runs"][0]["rules"].values():
            rule["metrics"]["precision"]=.00000001
            rule["metrics"]["f1"]=.999999
        html=render_report(payload,report)
        self.assertIn("&lt;0.1%",html)
        self.assertIn("&gt;99.9%",html)
        self.assertNotIn("<0.1%",html)
