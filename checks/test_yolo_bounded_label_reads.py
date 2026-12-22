"""Use a size hint for allocation, never as proof of label bytes read."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import boxcheck_import_yolo


class TracedFile:
    def __init__(self,stream,requests):
        self.stream=stream
        self.requests=requests

    def __enter__(self):
        self.stream.__enter__()
        return self

    def __exit__(self,*args):
        return self.stream.__exit__(*args)

    def fileno(self):
        return self.stream.fileno()

    def read(self,size):
        self.requests.append(size)
        return self.stream.read(size)


def trace(path,size_hint,requests):
    original_open=Path.open
    original_fstat=os.fstat
    def traced_open(file,*args,**kwargs):
        stream=original_open(file,*args,**kwargs)
        return TracedFile(stream,requests) if file==path else stream
    def hinted_fstat(fd):
        actual=original_fstat(fd)
        info=dict(st_dev=actual.st_dev,st_ino=actual.st_ino,st_mode=actual.st_mode)
        if size_hint is not None:
            info["st_size"]=size_hint
        return SimpleNamespace(**info)
    return patch.object(Path,"open",traced_open),patch.object(os,"fstat",hinted_fstat)


class TestYoloBoundedLabelReads(unittest.TestCase):
    def test_reliable_small_file_does_not_request_whole_remaining_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"frame.txt"
            path.write_bytes(b"abc")
            budget=boxcheck_import_yolo._InputBudget()
            budget.remaining=20
            requests=[]
            open_patch,stat_patch=trace(path,3,requests)
            with open_patch,stat_patch:
                self.assertEqual(budget.read(path,"label",missing_hint="missing",seen_files=set()),"abc")
            self.assertEqual(budget.remaining,17)
            self.assertEqual(requests,[4])

    def test_stale_and_absent_hints_preserve_real_bytes_and_utf8_order(self):
        for hint,raw,remaining,requests_wanted,text in (
            (3,b"\xef\xbb\xbfABC",6,[4,3],"ABC"),
            (0,b"x",1,[1,1],"x"),
            (99_999_999,b"x",2,[3],"x"),
            (None,b"x",2,[3],"x"),
            (-1,b"x",2,[3],"x"),
            (0,b"\xff"*6,5,[1,5],None),
        ):
            with self.subTest(hint=hint,raw=raw), tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/"frame.txt"
                path.write_bytes(raw)
                budget=boxcheck_import_yolo._InputBudget()
                budget.remaining=remaining
                requests=[]
                open_patch,stat_patch=trace(path,hint,requests)
                with open_patch,stat_patch:
                    if text is None:
                        with self.assertRaisesRegex(boxcheck_import_yolo.YoloImportError,"combined input limit"):
                            budget.read(path,"label",missing_hint="missing",seen_files=set())
                    else:
                        self.assertEqual(budget.read(path,"label",missing_hint="missing",seen_files=set()),text)
                self.assertEqual(budget.remaining,remaining if text is None else remaining-len(raw))
                self.assertEqual(requests,requests_wanted)

    def test_manifest_gt_and_prediction_charge_exact_combined_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            manifest,gt,pred=base/"manifest.json",base/"gt",base/"pred"
            gt.mkdir();pred.mkdir()
            meta=json.dumps(dict(classes=["square"],images=[dict(id="frame",width=64,height=64)]))
            manifest.write_bytes(b"\xef\xbb\xbf"+meta.encode("utf-8"))
            (gt/"frame.txt").write_bytes(b"0 .5 .5 .25 .25\n")
            target=pred/"frame.txt"
            raw=b"\xef\xbb\xbf0 .5 .5 .25 .25 .9\n"
            target.write_bytes(raw)
            limit=sum(p.stat().st_size for p in (manifest,gt/"frame.txt",target))
            with patch.object(boxcheck_import_yolo,"MAX_INPUT_BYTES",limit):
                normalized=boxcheck_import_yolo.build_payload(manifest,gt,[("demo",pred)])
                self.assertEqual(normalized["runs"][0]["predictions"][0]["score"],.9)
                target.write_bytes(raw+b"\n")
                with self.assertRaisesRegex(boxcheck_import_yolo.YoloImportError,
                                            r"prediction demo/frame\.txt: combined input limit"):
                    boxcheck_import_yolo.build_payload(manifest,gt,[("demo",pred)])
