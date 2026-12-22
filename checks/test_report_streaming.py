"""Large offline audit artifacts, tested through the real CLI main and staging."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from html_report import render_report
import run_demo
from yolo_audit import audit


def case(classes):
    images, truth, predictions = [], [], []
    for i in range(classes):
        if i % 24 == 0:
            image = f"frame-{i // 24}"
            images.append(dict(id=image, width=672, height=384))
        q = i % 24
        box = dict(id=f"box-{i}", image_id=image, label=f"细胞🌔-{i}",
                   bbox=[3 + q % 6 * 90, 4 + q // 6 * 70, 20, 11])
        truth.append(box)
        predictions.append(dict(box, score=.88))
    return dict(images=images, ground_truth_format="coco_xywh", ground_truth=truth,
                runs=[dict(name=name, format="coco_xywh", predictions=predictions)
                      for name in ("路线甲", "路线乙")])


class RunDemoStreamTests(unittest.TestCase):
    def _run(self, src, out, *, fault=None):
        create = tempfile.NamedTemporaryFile
        writes = []
        temps = []

        class ObservedAuditFile:
            def __init__(self, real):
                self.real = real
                self.name = real.name

            def __enter__(self):
                self.real.__enter__()
                return self

            def __exit__(self, *exc):
                closed = self.real.__exit__(*exc)
                if fault == "close":
                    raise OSError("injected audit close failed")
                return closed

            def write(self, text):
                writes.append(len(text))
                if fault == "write" and len(writes) == 2:
                    self.real.write(text[:16])
                    self.real.flush()
                    raise OSError("injected audit write failed")
                return self.real.write(text)

        def open_stage(**kwargs):
            real = create(**kwargs)
            temps.append(Path(real.name))
            return real if len(temps) > 1 else ObservedAuditFile(real)

        stdout, stderr = StringIO(), StringIO()
        with (patch.object(sys, "argv", ["run_demo.py", "--input", str(src), "--out", str(out)]),
              patch.object(run_demo.tempfile, "NamedTemporaryFile", side_effect=open_stage),
              redirect_stdout(stdout), redirect_stderr(stderr)):
            rc = run_demo.main()
        self.assertTrue(temps)
        self.assertFalse(any(p.exists() for p in temps))
        return rc, stdout.getvalue(), stderr.getvalue(), writes

    def test_gate_counts_real_per_class_rows_and_preserves_both_files_byte_for_byte(self):
        for classes in (1023, 1024):
            with self.subTest(classes=classes), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                src = root / "input.json"
                data = case(classes)
                src.write_text(json.dumps(data), encoding="utf-8")
                result = audit(data)
                rows = sum(len(r["per_class"]) for run in result["runs"]
                           for r in run["rules"].values())
                self.assertEqual(rows, classes * 4)
                legacy_json = (json.dumps(result, indent=2, ensure_ascii=False,
                                          allow_nan=False) + "\n").encode()
                out = root / "reports"
                rc, stdout, stderr, writes = self._run(src, out)
                self.assertEqual((rc, stderr), (0, ""))
                self.assertIn(f"TP={classes}, FP=0, FN=0", stdout)
                self.assertEqual((out / "audit.json").read_bytes(), legacy_json)
                self.assertEqual((out / "report.html").read_bytes(), render_report(data, result).encode())
                if rows < 4096:
                    self.assertEqual(len(writes), 1)
                else:
                    self.assertGreater(len(writes), 2)
                    self.assertEqual(writes[-1], 1)
                    self.assertLess(max(writes), sum(writes) // 2)

    def test_late_stream_write_and_close_failure_leave_previous_reports_untouched(self):
        for fault in ("write", "close"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                src = root / "input.json"
                src.write_text(json.dumps(case(1024)), encoding="utf-8")
                out = root / "reports"
                out.mkdir()
                saved = {out / "audit.json": b"original audit", out / "report.html": b"original report"}
                for path, content in saved.items():
                    path.write_bytes(content)
                rc, stdout, stderr, writes = self._run(src, out, fault=fault)
                self.assertEqual((rc, stdout), (2, ""))
                self.assertIn(f"injected audit {fault} failed", stderr)
                self.assertEqual(set(out.iterdir()), set(saved))
                for path, content in saved.items():
                    self.assertEqual(path.read_bytes(), content)
                self.assertGreaterEqual(len(writes), 2)


if __name__ == "__main__":
    unittest.main()
