"""R2 package must contain all offline workbench and original examples."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import json, unittest
from build_contest_plugin import build
from boxcheck_import_coco import convert_coco
from boxcheck_import_yolo import build_payload
from yolo_audit import audit

ROOT=Path(__file__).resolve().parents[1]

def counts(report,mode):
    return [tuple(r['rules'][mode]['counts'][k] for k in ('tp','fp','fn')) for r in report['runs']]

class ContestRound2(unittest.TestCase):
    def test_portable_package_contains_ui_and_original_fixtures(self):
        with TemporaryDirectory() as d:
            zpath=Path(d)/'plugin.zip'; build(zpath)
            with ZipFile(zpath) as z:
                for name in ('workbench.py','boxcheck_review_ui.py','boxcheck_import_coco.py','boxcheck_import_yolo.py','boxcheck_visual_review.py','boxcheck_evidence.py','review_ui/index.html','review_ui/app.js','examples/demo.json',
                             'cases/01-blue/scene.png','cases/02-cross/scene.png','cases/03-empty/wrong-size.png','README.md'):
                    self.assertIn(name,z.namelist())
                self.assertEqual(z.read('yolo_audit.py'),(ROOT/'plugin/yolo_audit.py').read_bytes())
                self.assertIn(b'boxcheck_open_workbench',z.read('plugin.py'))

    def test_exact_original_cases(self):
        a=ROOT/'cases/01-blue'
        load=lambda p:json.loads(p.read_text(encoding='utf8'))
        out=audit(convert_coco(load(a/'GT.json'),{'A':load(a/'A.json'),'B':load(a/'B.json')}))
        self.assertEqual(counts(out,'class_first'),[(1,1,1),(2,0,0)])
        self.assertEqual(out['runs'][0]['rules']['class_first']['counts']['duplicates'],1)
        b=ROOT/'cases/02-cross'
        out=audit(build_payload(b/'images.json',b/'GT',[('A',b/'A'),('B',b/'B')]))
        self.assertEqual(counts(out,'class_first'),[(2,0,0),(2,0,0)])
        self.assertEqual(counts(out,'class_agnostic'),[(0,2,2),(2,0,0)])
        c=ROOT/'cases/03-empty'
        out=audit(build_payload(c/'images.json',c/'GT',[('A',c/'A'),('B',c/'B')]))
        self.assertEqual(counts(out,'class_first'),[(0,0,0),(0,0,0)])
        with self.assertRaises(ValueError):build_payload(c/'images.json',c/'missing-GT',[('A',c/'A'),('B',c/'B')])
