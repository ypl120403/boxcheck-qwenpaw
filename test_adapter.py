"""Contract tests for QwenPaw BoxCheck adapter; use host SDK when available."""
import unittest, json, asyncio, importlib.util, sys, types
from pathlib import Path
ROOT = Path(__file__).resolve().parent
def load_plugin():
    p=ROOT/'plugin'
    s=importlib.util.spec_from_file_location("boxcheckplug",p/"plugin.py",submodule_search_locations=[str(p)])
    m=importlib.util.module_from_spec(s);sys.modules["boxcheckplug"]=m;s.loader.exec_module(m)
    return m
class TestAdapter(unittest.TestCase):
    def setUp(self): self.m=load_plugin()
    def test_contract(self):
        class R:
            def register_tool(self,s): self.s=s
        r=R(); self.m.plugin.register(r); self.assertEqual(r.s.name,"boxcheck_audit")
        self.assertEqual(r.s.input_schema["required"],["payload"])
        self.assertFalse(r.s.input_schema.get("additionalProperties",True))
    def test_reject_path(self):
        result=asyncio.run(self.m.handle(None,{"path":"not-a-file"})); self.assertIn("invalid_arguments",repr(result))
    def test_no_silent_missing(self):
        result=asyncio.run(self.m.handle(None,{"payload":{}})); self.assertIn("invalid_payload",repr(result))
    def test_no_nan(self):
        result=asyncio.run(self.m.handle(None,{"payload":{"val":float("nan")}})); self.assertIn("invalid_payload",repr(result))
    def test_limits(self):
        result=asyncio.run(self.m.handle(None,{"payload":{"images":[{} for _ in range(33)]}}));self.assertIn("limit_exceeded",repr(result))
    def test_one(self):
        p={"images":[{"id":"a","width":100,"height":100}],"ground_truth_format":"coco_xywh","ground_truth":[{"id":"g","image_id":"a","label":"cell","bbox":[0,0,20,20]}],"runs":[{"name":"A","format":"coco_xywh","predictions":[{"id":"p","image_id":"a","label":"cell","bbox":[0,0,20,20],"score":0.98}]}]}
        result=asyncio.run(self.m.handle(None,{"payload":p})); self.assertIn("report",repr(result)); self.assertNotIn("invalid_payload",repr(result))
if __name__=="__main__":unittest.main()

