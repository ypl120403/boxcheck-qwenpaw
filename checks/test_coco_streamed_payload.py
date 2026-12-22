"""Default native COCO archive streaming preserves bytes and failed-write cleanup."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import boxcheck_import_coco as coco
from checks.test_native_compact_payload import run
from checks.test_payload_write_failure import FaultedWrite, run_entry


def native_command(base):
    gt, detected = base/"annotations.json", base/"detections.json"
    frames = [dict(id=i,width=64,height=64) for i in range(1,97)]
    boxes = [dict(image_id=i,category_id=3,bbox=[x,11,15,20])
             for i in range(1,97) for x in (1e-6,32.0)]
    label = '细胞 "核" \\ 𐐷🧫'
    gt.write_text(json.dumps(dict(images=frames,categories=[dict(id=3,name=label)],
                                 annotations=[dict(box,id=i) for i,box in enumerate(boxes,1)]),
                             ensure_ascii=False),encoding="utf-8")
    detected.write_text(json.dumps([dict(box,score=.9) for box in boxes]),encoding="utf-8")
    return "boxcheck_import_coco.py","--gt",str(gt),"--result","示例",str(detected)


def legacy_bytes(raw):
    return (json.dumps(json.loads(raw),ensure_ascii=False,allow_nan=False,indent=2)+"\n").encode("utf-8")


class TestCocoStreamedPayload(unittest.TestCase):
    def test_real_cli_default_unicode_bytes_match_legacy_and_stdout_and_compact_stay(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            command=native_command(base)
            pretty,compact=base/"pretty.json",base/"compact.json"
            p=run(command,"--payload-out",pretty)
            c=run(command,"--payload-out",compact,"--write-compact-payload")
            s=run(command)
            self.assertEqual((p.returncode,p.stderr),(0,b""))
            self.assertEqual((c.returncode,c.stderr,c.stdout),(0,b"",p.stdout))
            self.assertEqual((s.returncode,s.stderr,s.stdout),(0,b"",p.stdout))
            raw=pretty.read_bytes()
            self.assertEqual(raw,legacy_bytes(raw))
            self.assertEqual(json.loads(raw),json.loads(compact.read_bytes()))
            self.assertIn('𐐷🧫'.encode("utf-8"),raw)
            self.assertIn(b"1e-06",raw)

    def test_failed_later_body_write_cleans_the_new_entry_and_an_exact_retry_succeeds(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            command=native_command(base)
            dest=base/"payload.json"
            original_open=Path.open
            observed=[]
            class LaterFailure(FaultedWrite):
                def write(self, value):
                    if len(value) > 1:
                        observed.append(len(value))
                        if len(observed)==2:
                            self.fault="write"
                    return super().write(value)
            def path_open(path,mode="r",*args,**kwargs):
                stream=original_open(path,mode,*args,**kwargs)
                return LaterFailure(stream,None) if path==dest and mode=="xb" else stream
            with patch.object(Path,"open",new=path_open):
                status,out,err=run_entry(coco.main,command[1:],dest)
            self.assertEqual(len(observed),2,"expected a second body write, not just the final newline")
            self.assertEqual((status,out),(2,b""))
            self.assertIn("CANNOT_WRITE_PAYLOAD",err)
            self.assertIn("synthetic write failure",err)
            self.assertFalse(dest.exists())
            status,out,err=run_entry(coco.main,command[1:],dest)
            self.assertEqual((status,err),(0,""))
            self.assertEqual(json.loads(out)["runs"][0]["rules"]["class_first"]["counts"]["tp"],192)
            raw=dest.read_bytes()
            self.assertEqual(raw,legacy_bytes(raw))
