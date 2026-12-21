"""A capped static gallery should not show only empty panels when boxes exist."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree as ET

from html_report import render_report

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL=["1","10","11","12","13","2","3","4","5","6","7","8"]


def report_case(mode, count=13):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        late=dict(image_id=9,category_id=1,bbox=[20,20,12,12])
        truth=[dict(late,id=1)] if mode in ("matched","error") else []
        pred=[dict(late,score=.95)] if truth else []
        if mode=="low":
            pred.append(dict(late,score=.1))
        elif mode=="error":
            pred.append(dict(late,image_id=8,score=.95))
        gt=dict(images=[dict(id=i,width=128,height=96) for i in range(1,count+1)],
                categories=[dict(id=1,name="square")],annotations=truth)
        (root/"gt.json").write_text(json.dumps(gt),encoding="utf-8")
        (root/"pred.json").write_text(json.dumps(pred),encoding="utf-8")
        normalized=root/"case.json"
        def call(name,*args):
            return subprocess.run([sys.executable,"-B",str(ROOT/name),*map(str,args)],
                                  cwd=ROOT,check=True,capture_output=True)
        importer=call("boxcheck_import_coco.py","--gt",root/"gt.json","--result","demo",
                      root/"pred.json","--payload-out",normalized)
        call("run_demo.py","--input",normalized,"--out",root/"report")
        output=root/"report"
        call("html_report.py",normalized,output/"audit.json",root/"standalone.html")
        return (json.loads(normalized.read_bytes()),json.loads(importer.stdout),
                json.loads((output/"audit.json").read_bytes()),
                (output/"report.html").read_text(encoding="utf-8"),
                (root/"standalone.html").read_text(encoding="utf-8"))


def views(html):
    out=[]
    for raw in re.findall(r"<svg\b[^>]*>.*?</svg>",html):
        svg=ET.fromstring(raw)
        out.append((svg.attrib["aria-label"].split(" · ",1)[0],
                    [r.findtext("title") for r in svg.findall("rect")]))
    return out


class TestHtmlGalleryVisibility(unittest.TestCase):
    def test_native_report_replaces_one_empty_slot_with_the_only_true_match(self):
        _,imported,result,report,standalone=report_case("matched")
        self.assertEqual(report,standalone)
        self.assertEqual(result,imported)
        for rule in result["runs"][0]["rules"].values():
            counts=rule["counts"]
            self.assertEqual((counts["tp"],counts["fp"],counts["fn"]),(1,0,0))
            self.assertEqual([m["image_id"] for m in rule["diagnostics"]["matches"]],["9"])
        expected=ORIGINAL[:-1]+["9"]
        selected=views(report)
        self.assertEqual([i for i,_ in selected],expected*2)
        for image,titles in selected:
            self.assertEqual(len(titles),2 if image=="9" else 0)
            if image=="9":
                self.assertTrue(all(t.endswith("匹配正确") for t in titles))

    def test_gallery_stays_put_if_empty_or_below_floor_or_already_shows_error(self):
        for mode,expected,visible in (("empty",ORIGINAL,0),("low",ORIGINAL,0),
                                      ("error",["8"]+ORIGINAL[:-1],1)):
            with self.subTest(mode=mode):
                _,imported,result,report,standalone=report_case(mode)
                self.assertEqual(report,standalone)
                self.assertEqual(result,imported)
                selected=views(report)
                self.assertEqual([i for i,_ in selected],expected*2)
                self.assertEqual(sum(len(t) for i,t in selected),2*visible)

    def test_existing_twelve_and_unused_render_formats_keep_the_old_order(self):
        _,_,_,short,standalone=report_case("matched",12)
        self.assertEqual(short,standalone)
        order=sorted(map(str,range(1,13)))
        self.assertEqual([i for i,_ in views(short)],order*2)
        payload,_,result,_,_=report_case("matched")
        # The viewer skips unsupported formats; selection must not promote
        # a panel whose boxes it would not draw.
        payload["ground_truth_format"]="unused"
        payload["runs"][0]["format"]="unused"
        selected=views(render_report(payload,result))
        self.assertEqual([i for i,_ in selected],ORIGINAL*2)
        self.assertFalse(any(titles for _,titles in selected))
