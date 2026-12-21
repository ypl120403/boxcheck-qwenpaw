from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, TextIOWrapper
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import boxcheck_import_coco as coco
import boxcheck_import_yolo as yolo

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "examples"
COMMANDS = [
    (coco.main, ["--gt", str(INPUTS/"coco-native/annotations.json"),
                 "--result", "A", str(INPUTS/"coco-native/path-a.json")], "CANNOT_WRITE_PAYLOAD"),
    (yolo.main, ["--manifest", str(INPUTS/"yolo/images.json"), "--gt", str(INPUTS/"yolo/truth"),
                 "--result", "A", str(INPUTS/"yolo/A")], "YOLO import"),
]


class FaultedWrite:
    def __init__(self, stream, fault, replace=None):
        self.stream = stream
        self.fault = fault
        self.replace = replace

    def __enter__(self):
        self.stream.__enter__()
        return self

    def fileno(self):
        return self.stream.fileno()

    def __exit__(self, kind, error, trace):
        if kind is None and self.fault == "close":
            self.stream.close()
            raise OSError("synthetic close failure")
        return self.stream.__exit__(kind, error, trace)

    def write(self, value):
        if self.fault != "write":
            return self.stream.write(value)
        self.stream.write(value[:3])
        self.stream.flush()
        if self.replace is not None:
            self.stream.close()
            os.replace(*self.replace)
        raise OSError("synthetic write failure")


def run_entry(main, arguments, output):
    raw_out, raw_err = BytesIO(), BytesIO()
    out, err = TextIOWrapper(raw_out, encoding="utf-8"), TextIOWrapper(raw_err, encoding="utf-8")
    with redirect_stdout(out), redirect_stderr(err):
        status = main([*arguments, "--payload-out", str(output)])
    out.flush()
    err.flush()
    return status, raw_out.getvalue(), raw_err.getvalue().decode("utf-8")


class TestPayloadWriteFailure(unittest.TestCase):
    def test_failed_new_payload_does_not_block_a_later_retry(self):
        original = Path.open
        for main, args, marker in COMMANDS:
            for fault in ("write", "close"):
                with self.subTest(module=main.__module__, fault=fault), tempfile.TemporaryDirectory() as d:
                    dest = Path(d)/"payload.json"

                    def path_open(path, mode="r", *args, **kwargs):
                        stream = original(path, mode, *args, **kwargs)
                        return FaultedWrite(stream, fault) if path == dest and mode in ("x", "xb") else stream

                    with patch.object(Path, "open", new=path_open):
                        status, out, err = run_entry(main, args, dest)
                    self.assertEqual((status, out), (2, b""))
                    self.assertIn(marker, err)
                    self.assertIn(f"synthetic {fault} failure", err)
                    self.assertEqual(list(Path(d).iterdir()), [])
                    status, out, err = run_entry(main, args, dest)
                    self.assertEqual(status, 0, err)
                    self.assertTrue(json.loads(out)["runs"])
                    self.assertTrue(json.loads(dest.read_bytes())["runs"])
                    self.assertEqual(list(Path(d).iterdir()), [dest])

    def test_write_failure_does_not_remove_a_recognizable_later_file(self):
        original = Path.open
        for main, args, marker in COMMANDS:
            with self.subTest(module=main.__module__), tempfile.TemporaryDirectory() as d:
                dest, later = Path(d)/"payload.json", Path(d)/"someone-elses-file"
                later.write_bytes(b"independent contents")

                def path_open(path, mode="r", *args, **kwargs):
                    stream = original(path, mode, *args, **kwargs)
                    return FaultedWrite(stream, "write", (later, dest)) if path == dest and mode in ("x", "xb") else stream

                with patch.object(Path, "open", new=path_open):
                    status, out, err = run_entry(main, args, dest)
                self.assertEqual((status, out), (2, b""))
                self.assertIn(marker, err)
                self.assertIn("synthetic write failure", err)
                self.assertEqual(dest.read_bytes(), b"independent contents")
                self.assertEqual(list(Path(d).iterdir()), [dest])
