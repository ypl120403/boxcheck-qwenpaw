"""Six-digit export repair needs a feasible precursor on the spilled side."""
from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

from checks.test_native_compact_payload import run


class TestYoloDirectionalEdgeBins(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root=Path(folder.name)
        self.manifest=root/"images.json"
        self.manifest.write_text(json.dumps(dict(classes=["cell"],
                images=[dict(id="f",width=1000,height=1000)])),encoding="utf-8")
        self.truth,self.pred=root/"gt",root/"pred"
        self.truth.mkdir()
        self.pred.mkdir()
        (self.truth/"f.txt").write_text("0 .5 .5 1 1\n",encoding="utf-8")
        self.output=root/"payload.json"

    def invoke(self, axis, center, width, *flags):
        xywh=[".5",".5","1","1"]
        xywh[axis],xywh[axis+2]=center,width
        (self.pred/"f.txt").write_text("0 "+" ".join(xywh)+" .9\n",encoding="utf-8")
        return run(("boxcheck_import_yolo.py","--manifest",self.manifest,"--gt",self.truth,
                    "--result","A",self.pred),"--payload-out",self.output,*flags)

    def test_no_six_digit_preimage_can_match_the_impossible_power_of_ten_spills(self):
        for axis in (0,1):
            for center,extent in ((".500001","1"),(".499999","1"),
                                  (".0499999","1e-1"),("1","1.1e-6")):
                with self.subTest(axis=axis,center=center,extent=extent):
                    self.output.unlink(missing_ok=True)
                    result=self.invoke(axis,center,extent)
                    self.assertEqual(result.returncode,2,result.stderr)
                    self.assertEqual(result.stdout,b"")
                    self.assertIn(b"prediction A/f.txt:1: normalized bbox lies outside the image",result.stderr)
                    self.assertNotIn(b"warning",result.stderr)
                    self.assertFalse(self.output.exists())
                    self.assertEqual((self.pred/"f.txt").read_text(encoding="utf-8").split()[axis+1],center)

    def test_genuine_unrounded_edge_precursors_still_clip_warn_and_keep_the_same_result(self):
        exact_width=Decimal(".9999988")
        for axis in (0,1):
            for center,right in ((".5000006",True),(".4999994",False)):
                with self.subTest(axis=axis,center=center):
                    boundary=Decimal(center)+(exact_width/2 if right else -exact_width/2)
                    self.assertEqual(boundary,int(right))
                    printed_center=format(float(center),".6g")
                    printed_width=format(float(exact_width),".6g")
                    spill=self.invoke(axis,printed_center,printed_width)
                    self.assertEqual(spill.returncode,0,spill.stderr)
                    self.assertIn(b"clipped 1 box(es), 1 edge(s)",spill.stderr)
                    self.assertEqual(json.loads(spill.stdout)["runs"][0]["rules"]["class_first"]["counts"]["tp"],1)
                    payload=json.loads(self.output.read_bytes())
                    bbox=payload["runs"][0]["predictions"][0]["bbox"]
                    edge=bbox[axis]+(bbox[axis+2]/2 if right else -bbox[axis+2]/2)
                    self.assertAlmostEqual(edge,int(right),places=14)
                    self.output.unlink()
                    strict=self.invoke(axis,printed_center,printed_width,"--strict-edges")
                    self.assertEqual((strict.returncode,strict.stdout),(2,b""))
                    self.assertIn(b"normalized bbox lies outside the image",strict.stderr)
                    self.assertFalse(self.output.exists())

    def test_an_exactly_bounded_box_is_not_repaired_even_in_strict_mode(self):
        result=self.invoke(0,".5","1","--strict-edges")
        self.assertEqual((result.returncode,result.stderr),(0,b""))
        self.assertEqual(json.loads(self.output.read_bytes())["runs"][0]["predictions"][0]["bbox"],
                         [.5,.5,1.,1.])

    def test_smaller_feasible_precursors_survive_both_significance_boundaries(self):
        for center,extent,right in ((".049999945",".09999989",False),
                                    (".9999995000001",".0000009999997",True)):
            with self.subTest(center=center,extent=extent):
                c,w=Decimal(center),Decimal(extent)
                self.assertGreaterEqual(c-w/2,0)
                self.assertLessEqual(c+w/2,1)
                printed_center,printed_width=(format(float(v),".6g") for v in (c,w))
                result=self.invoke(0,printed_center,printed_width)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn(b"clipped 1 box(es), 1 edge(s)",result.stderr)
                bbox=json.loads(self.output.read_bytes())["runs"][0]["predictions"][0]["bbox"]
                self.assertAlmostEqual(bbox[0]+(bbox[2]/2 if right else -bbox[2]/2),
                                       int(right),places=14)
                self.output.unlink()

    def test_large_image_pixel_epsilon_and_signed_zero_keep_legacy_no_warning(self):
        self.manifest.write_text(json.dumps(dict(classes=["cell"],
                images=[dict(id="f",width=1_000_000,height=1_000_000)])),encoding="utf-8")
        great=(("9.99999999999995e-2","2e-1"),("9.000000000000005e-1","2e-1"),("-0","1e-16"))
        for axis in (0,1):
            for c,w in great:
                with self.subTest(axis=axis,center=c,extent=w):
                    result=self.invoke(axis,c,w,"--strict-edges")
                    self.assertEqual((result.returncode,result.stderr),(0,b""))
                    bbox=json.loads(self.output.read_bytes())["runs"][0]["predictions"][0]["bbox"]
                    self.assertEqual((bbox[axis],bbox[axis+2]),(float(c),float(w)))
                    if c=="-0":
                        self.assertTrue(Decimal(str(bbox[axis])).is_signed())
                    self.output.unlink()
