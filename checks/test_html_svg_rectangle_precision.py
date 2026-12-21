"""Audit outcomes and the serialized static SVG should not contradict each other."""
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
EXTENT=1_000_000


def transpose(box):
    x,y,w,h=box
    return [y,x,h,w]


def synthetic_case():
    first=[999999.991,15,.001,20]
    second=[999999.994,15,.001,20]
    edge=[999999.999,15,.001,20]
    corner=[999999.999,999999.999,.001,.001]
    typical=[2,3,4,5]
    scenes=(
        ("x-separated",EXTENT,100,first,second),
        ("y-separated",100,EXTENT,transpose(second),transpose(first)),
        ("x-edge",EXTENT,100,edge,edge),
        ("y-edge",100,EXTENT,transpose(edge),transpose(edge)),
        ("corner",EXTENT,EXTENT,corner,corner),
        ("typical",60,40,typical,typical),
    )
    images=[dict(id=name,width=w,height=h) for name,w,h,_,_ in scenes]
    gen=lambda role,name,bbox:dict(id=role+"-"+name,image_id=name,label="square",bbox=bbox)
    return dict(images=images,ground_truth_format="coco_xywh",
                ground_truth=[gen("g",name,gt) for name,_,_,gt,_ in scenes],
                runs=[dict(name="demo",format="coco_xywh",predictions=[
                    dict(gen("p",name,p),score=.9) for name,_,_,_,p in scenes])])


def command(program,*args):
    subprocess.run([sys.executable,"-B",str(ROOT/program),*map(str,args)],
                   check=True,cwd=ROOT,capture_output=True)


def svg_frames(html):
    out=defaultdict(list)
    for svg in re.findall(r"<svg\b[^>]*>.*?</svg>",html):
        element=ET.fromstring(svg)
        key=element.attrib["aria-label"].split(" · ",1)[0]
        out[key].append(element)
    return out


def interval(rect,axis):
    start=Decimal(rect.attrib[axis])
    span=Decimal(rect.attrib["width" if axis=="x" else "height"])
    return start,start+span


class TestSvgRectanglePrecision(unittest.TestCase):
    def test_disjoint_narrow_boxes_remain_separate_and_true_edge_boxes_are_not_erased(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            source=root/"case.json"
            source.write_text(json.dumps(synthetic_case()),encoding="utf-8")
            command("run_demo.py","--input",source,"--out",root)
            command("html_report.py",source,root/"audit.json",root/"standalone.html")
            audit=json.loads((root/"audit.json").read_text(encoding="utf-8"))
            for rule in audit["runs"][0]["rules"].values():
                counts=rule["counts"]
                self.assertEqual((counts["tp"],counts["fp"],counts["fn"]),(4,2,2))
                self.assertEqual([m["iou"] for m in rule["diagnostics"]["matches"]],[1.0]*4)
            html=(root/"report.html").read_text(encoding="utf-8")
            self.assertEqual((root/"standalone.html").read_text(encoding="utf-8"),html)
            frames=svg_frames(html)
            self.assertEqual(set(frames),{"x-separated","y-separated","x-edge","y-edge","corner","typical"})
            for frame,pair in frames.items():
                self.assertEqual(len(pair),2)
                for svg in pair:
                    truth,predicted=svg.findall("rect")
                    with self.subTest(frame=frame,rule=svg.attrib["aria-label"]):
                        if frame.endswith("separated"):
                            axis=frame[0]
                            a,b=sorted([interval(truth,axis),interval(predicted,axis)])
                            self.assertLess(a[1],b[0])
                        elif frame!="typical":
                            axes="xy" if frame=="corner" else frame[0]
                            for axis in axes:
                                self.assertEqual(interval(truth,axis),interval(predicted,axis))
                                lo,hi=interval(truth,axis)
                                self.assertGreater(min(Decimal(EXTENT),hi),lo)
                        else:
                            for rect in (truth,predicted):
                                self.assertEqual(tuple(rect.attrib[k] for k in ("x","y","width","height")),
                                                 ("2","3","4","5"))
