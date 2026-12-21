import json, subprocess, tempfile, unittest, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class LocalFlow(unittest.TestCase):
    def test_demo(self):
        with tempfile.TemporaryDirectory() as temp:
            p=subprocess.run([sys.executable,str(ROOT/'run_demo.py'),'--out',temp],capture_output=True)
            self.assertEqual(p.returncode,0,p.stderr.decode(errors='replace'))
            self.assertTrue((Path(temp)/'report.html').is_file())
            counts=json.loads((Path(temp)/'audit.json').read_text(encoding='utf-8'))['runs'][0]['rules']['class_first']['counts']
            self.assertEqual((counts['tp'],counts['fp'],counts['fn'],counts['duplicates']),(3,2,1,1))
    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as temp:
            p=subprocess.run([sys.executable,str(ROOT/'run_demo.py'),'--input',str(ROOT/'examples'/'invalid-format.json'),'--out',temp],capture_output=True)
            self.assertEqual(p.returncode,2)
            self.assertIn(b"outside image bounds",p.stderr)
            self.assertFalse((Path(temp)/'report.html').exists())
if __name__=='__main__': unittest.main()
