"""Check actual SVG prediction positions independently of the matching engine."""
import json
from pathlib import Path
import tempfile
import unittest

from checks.test_html_svg_rectangle_precision import command, svg_frames


# Independent pixel coordinates and normalized predictions on square and
# transposed canvases. For "separate" the detached box stays separate.
SCENES = {
    "landscape": ((320,80),(40,40,80,20),(.25,.625,.25,.25),(40,40,80,20)),
    "portrait": ((80,320),(40,40,20,80),(.625,.25,.25,.25),(40,40,20,80)),
    "square": ((80,80),(10,40,20,20),(.25,.625,.25,.25),(10,40,20,20)),
    "separate": ((320,80),(40,40,80,20),(.25,.25,.25,.25),(40,10,80,20)),
}


def fixture():
    return dict(
        images=[dict(id=name,width=size[0],height=size[1])
                for name,(size,_,_,_) in SCENES.items()],
        ground_truth_format="coco_xywh",
        ground_truth=[dict(id="g-"+name,image_id=name,label="square",bbox=truth)
                      for name,(_,truth,_,_) in SCENES.items()],
        runs=[dict(name="demo",format="yolo_cxcywh",predictions=[
            dict(id="p-"+name,image_id=name,label="square",bbox=normalized,score=.9)
            for name,(_,_,normalized,_) in SCENES.items()])],
    )


def serialized_pixels(rect):
    return tuple(float(rect.attrib[k]) for k in ("x","y","width","height"))


class TestYoloSvgCoordinates(unittest.TestCase):
    def test_yolo_predicted_y_uses_canvas_height_not_width_on_both_offline_html_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"case.json"
            source.write_text(json.dumps(fixture()),encoding="utf-8")
            command("run_demo.py","--input",source,"--out",root)
            command("html_report.py",source,root/"audit.json",root/"standalone.html")
            audit=json.loads((root/"audit.json").read_bytes())
            for rule in audit["runs"][0]["rules"].values():
                counts=rule["counts"]
                self.assertEqual((counts["tp"],counts["fp"],counts["fn"]),(3,1,1))
                self.assertEqual({m["image_id"]:m["iou"] for m in rule["diagnostics"]["matches"]},
                                 {name:1.0 for name in ("landscape","portrait","square")})
            primary=(root/"report.html").read_text(encoding="utf-8")
            self.assertEqual(primary,(root/"standalone.html").read_text(encoding="utf-8"))
            frames=svg_frames(primary)
            self.assertEqual(set(frames),set(SCENES))
            for name,((w,h),expected_truth,_,expected_prediction) in SCENES.items():
                self.assertEqual(len(frames[name]),2)
                for svg in frames[name]:
                    with self.subTest(frame=name,canvas=svg.attrib["viewBox"]):
                        self.assertEqual(svg.attrib["viewBox"],f"0 0 {w} {h}")
                        truth,prediction=svg.findall("rect")
                        self.assertTrue(truth.findtext("title").startswith(f"标注 g-{name} · "))
                        self.assertTrue(prediction.findtext("title").startswith(f"预测 p-{name} · "))
                        self.assertNotIn("stroke-dasharray",truth.attrib)
                        self.assertIn("stroke-dasharray",prediction.attrib)
                        self.assertEqual(serialized_pixels(truth),expected_truth)
                        x,y,bw,bh=serialized_pixels(prediction)
                        self.assertLess(y,h,"predicted rectangle origin is below the canvas")
                        self.assertEqual((x,y,bw,bh),expected_prediction)
                        if name=="separate":
                            self.assertLess(y+bh,expected_truth[1])
