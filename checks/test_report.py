import unittest
from html_report import render_report
class TestReport(unittest.TestCase):
 def setUp(self):
  self.p={"images":[{"id":"tile<svg>","width":100,"height":80}],"ground_truth_format":"coco_xywh","ground_truth":[{"id":"g","image_id":"tile<svg>","label":"cell","bbox":[10,10,20,20]}],"runs":[{"name":"A","format":"yolo_cxcywh","predictions":[{"id":"p","image_id":"tile<svg>","label":"cell","score":0.95,"bbox":[.2,.25,.2,.25]}]}]}
  rule={"counts":{"tp":1,"fp":0,"fn":0},"metrics":{"precision":1,"recall":1,"f1":1},"diagnostics":{"matches":[{"image_id":"tile<svg>","ground_truth_id":"g","prediction_id":"p","correct_class":True,"iou":1.,"score":.95}],"false_positives":[],"misses":[],"omitted":{}},"per_class":[]}
  self.r={"iou_threshold":.5,"confidence_threshold":0,"runs":[{"name":"A","rules":{"class_first":rule,"class_agnostic":rule}}]}
 def test_logical_svg(self):
  s=render_report(self.p,self.r)
  self.assertIn('viewBox="0 0 100 80"',s); self.assertIn('x="10" y="10" width="20" height="20"',s); self.assertIn("100.0%",s)
 def test_safe(self):
  s=render_report(self.p,self.r); self.assertNotIn("tile<svg>",s);self.assertIn("tile&lt;svg&gt;",s);self.assertNotIn("<script",s)
 def test_zero(self):
  self.r['runs'][0]['rules']['class_first']['metrics']['precision']=None
  self.assertIn('—',render_report(self.p,self.r))
 def test_navigation(self):
  s=render_report(self.p,self.r); self.assertIn("类别优先",s);self.assertIn("不看类别",s);self.assertIn("框级记录",s)
if __name__=='__main__':unittest.main()
