"""Large explicit YOLO blank files are still validated but need no row list."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from boxcheck_import_yolo import YoloImportError, build_payload
from yolo_audit import audit

TRUTH="0 .5 .5 .25 .25"
PREDICTION=TRUTH+" .9"
MIXED_BLANK="\r\n\t\v\f\x1c\x1d\x1e\x85\u00a0\u2003\u2028\u2029"


def inputs(root, gt, prediction):
    manifest=root/"manifest.json"
    manifest.write_text(json.dumps(dict(classes=["square"],images=[
        dict(id="frame",width=96,height=96)])),encoding="utf-8")
    gt_dir,pred_dir=root/"gt",root/"pred"
    gt_dir.mkdir()
    pred_dir.mkdir()
    (gt_dir/"frame.txt").write_bytes(gt)
    (pred_dir/"frame.txt").write_bytes(prediction)
    return manifest,gt_dir,[("demo",pred_dir)]


class TestYoloBlankLabelsFastPath(unittest.TestCase):
    @unittest.skipUnless(sys.implementation.name=="cpython","requires C builtin profiling events")
    def test_long_validated_blanks_do_not_materialize_a_line_list(self):
        for n in (4095,4096):
            with self.subTest(characters=n), tempfile.TemporaryDirectory() as tmp:
                whitespace=(MIXED_BLANK*400)[:n]
                args=inputs(Path(tmp),b"\n"*n,b"\xef\xbb\xbf"+whitespace.encode("utf-8"))
                line_splits=[]
                def observe(frame,event,call):
                    if (event=="c_call" and frame.f_code.co_name=="_read_dir"
                            and getattr(call,"__name__",None)=="splitlines"):
                        line_splits.append(len(call.__self__))
                old=sys.getprofile()
                try:
                    sys.setprofile(observe)
                    payload=build_payload(*args)
                finally:
                    sys.setprofile(old)
                self.assertEqual(payload["ground_truth"],[])
                self.assertEqual(payload["runs"][0]["predictions"],[])
                self.assertEqual(line_splits,[4095,4095] if n==4095 else [])

    def test_large_nonempty_files_keep_real_line_ids_and_box_counts(self):
        for prefix,suffix in (("", "\n"*4100),("\n"*2050,"\n"*2050),("\n"*4100,"")):
            with self.subTest(prefix=len(prefix)), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                args=inputs(root,(prefix+TRUTH+"\n"+suffix).encode("utf-8"),
                            (prefix+PREDICTION+"\n"+suffix).encode("utf-8"))
                payload=build_payload(*args)
                wanted=f"img0001:line{len(prefix)+1:08d}"
                self.assertEqual([b["id"] for b in payload["ground_truth"]],[wanted])
                self.assertEqual([b["id"] for b in payload["runs"][0]["predictions"]],[wanted])
                for rule in audit(payload)["runs"][0]["rules"].values():
                    c=rule["counts"]
                    self.assertEqual((c["tp"],c["fp"],c["fn"]),(1,0,0))

    def test_only_whitespace_is_blank_and_decode_precedes_classification(self):
        for raw,message in (
            (("\n"*4100+"\u200b\n").encode("utf-8"),r"ground truth/frame\.txt:4101: expected 5 columns"),
            (b"\n"*4100+b"\xff",r"ground truth/frame\.txt: expected UTF-8 text"),
        ):
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                args=inputs(Path(tmp),raw,b"\n"*4100)
                with self.assertRaisesRegex(YoloImportError,message):
                    build_payload(*args)

    @unittest.skipUnless(sys.implementation.name=="cpython","requires C builtin profiling events")
    def test_padded_single_line_with_legal_box_does_not_scan_for_blank_file(self):
        padding=b" "*1_310_720
        # Both short whitespace samples match, but the single physical line
        # has no per-line allocation to save and contains a real label.
        with tempfile.TemporaryDirectory() as tmp:
            args=inputs(Path(tmp),padding+TRUTH.encode("utf-8")+b" "*64,PREDICTION.encode("utf-8"))
            full_probes=[]
            def observe(frame,event,call):
                if (event=="c_call" and frame.f_code.co_name=="_read_dir"
                        and getattr(call,"__name__",None)=="isspace"
                        and len(call.__self__)>4096):
                    full_probes.append(len(call.__self__))
            old=sys.getprofile()
            try:
                sys.setprofile(observe)
                payload=build_payload(*args)
            finally:
                sys.setprofile(old)
            self.assertEqual(payload["ground_truth"][0]["id"],"img0001:line00000001")
            c=audit(payload)["runs"][0]["rules"]["class_first"]["counts"]
            self.assertEqual((c["tp"],c["fp"],c["fn"]),(1,0,0))
            self.assertEqual(full_probes,[])
