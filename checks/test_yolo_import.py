"""YOLO import contract tests; run offline using the actual BoxCheck core."""
import json
from pathlib import Path, PureWindowsPath
import subprocess
import sys
import tempfile
import unittest

from boxcheck_import_yolo import YoloImportError, build_payload
from yolo_audit import audit

SCRIPT = Path(__file__).resolve().parents[1] / "boxcheck_import_yolo.py"


class ImportTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.base = Path(t.name)
        self.manifest = self.base / "images.json"
        self.meta = {"classes": ["cat", "狗"], "images": [
            {"id": "frame-A", "width": 640, "height": 480, "label_file": "part one/001.txt"},
            {"id": "frame-B", "width": 800, "height": 600},
        ]}
        self.save_manifest()
        self.gt = self.base / "gt"
        self.a = self.base / "result A"
        self.b = self.base / "result B"
        for root in (self.gt, self.a, self.b):
            (root / "part one").mkdir(parents=True)
            (root / "frame-B.txt").write_bytes(b"")
        (self.gt / "part one/001.txt").write_bytes(b"0 .25 .50 .25 .50\n1 .75 .50 .25 .50\n")
        (self.a / "part one/001.txt").write_bytes(b"0 0.25 0.5 0.25 0.5 0.95\n0 .25 .5 .25 .5 .80\n")
        (self.b / "part one/001.txt").write_bytes(b"1 .75 .5 .25 .5 .89\r\n0 .25 .5 .25 .5 .20\r\n")

    def save_manifest(self):
        self.manifest.write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8-sig")

    def payload(self, **kwargs):
        return build_payload(self.manifest, self.gt, [("甲", self.a), ("乙", self.b)], **kwargs)

    def cli(self, *extra):
        return subprocess.run([sys.executable, "-B", str(SCRIPT), "--manifest", str(self.manifest),
                               "--gt", str(self.gt), "--result", "A", str(self.a),
                               "--result", "B", str(self.b), *map(str, extra)],
                              capture_output=True, text=True, check=False)

    def test_payload_and_hand_checked_tp_fp_fn(self):
        p = self.payload()
        self.assertEqual(p["ground_truth_format"], "yolo_cxcywh")
        self.assertEqual(p["images"], [{"id": "frame-A", "width": 640, "height": 480},
                                      {"id": "frame-B", "width": 800, "height": 600}])
        self.assertEqual(p["ground_truth"][1]["label"], "狗")
        self.assertEqual(p["ground_truth"][0]["bbox"], [.25, .50, .25, .50])
        r = audit(p)
        self.assertEqual((r["iou_threshold"], r["confidence_threshold"]), (.50, .25))
        self.assertEqual([row["predictions_kept"] for row in r["runs"]], [2, 1])
        counts = [x["rules"]["class_first"]["counts"] for x in r["runs"]]
        self.assertEqual([(c["tp"], c["fp"], c["fn"]) for c in counts], [(1, 1, 1), (1, 0, 1)])
        self.assertEqual(counts[0]["duplicates"], 1)

    def test_threshold_is_applied_in_core_not_by_the_importer(self):
        p = self.payload(confidence_threshold=.20, iou_threshold=.75)
        self.assertEqual([len(x["predictions"]) for x in p["runs"]], [2, 2])
        r = audit(p)
        self.assertEqual((r["iou_threshold"], r["confidence_threshold"]), (.75, .20))
        self.assertEqual(r["runs"][1]["rules"]["class_first"]["counts"]["tp"], 2)

    def test_missing_prediction_and_ground_truth_are_not_empty(self):
        for root, key in ((self.b, "乙"), (self.gt, "ground truth")):
            file = root / "frame-B.txt"
            file.unlink()
            try:
                with self.assertRaisesRegex(YoloImportError, rf"{key}.*frame-B\.txt.*missing"):
                    self.payload()
            finally:
                file.touch()

    def test_empty_run_and_empty_truth_are_valid_explicit_input(self):
        for root, text in ((self.gt, b"\r\n \t\n"), (self.a, b""), (self.b, b"\xef\xbb\xbf")):
            (root / "part one/001.txt").write_bytes(text)
        r = audit(self.payload())
        self.assertEqual(r["ground_truth_count"], 0)
        for x in r["runs"]:
            self.assertEqual(x["predictions_total"], 0)

    def test_prediction_requires_score_and_rejects_bad_fields_before_filtering(self):
        path = self.a / "part one/001.txt"
        rows = [
            (b"0 .5 .5 .5 .5", "6 columns"),
            (b"0 .5 .5 .5 .5 .3 4", "6 columns"),
            (b"2 .5 .5 .5 .5 .3", "class_id"),
            (b"0.0 .5 .5 .5 .5 .3", "class_id"),
            (b"0 .5 .5 .5 .5 1.1", "confidence"),
            (b"0 .5 .5 .5 .5 NaN", "confidence"),
            (b"0 32 32 5 5 0", "normalized"),
            (b"0 .10 .5 .5 .5 0", "outside"),
            (b"0 .5 .5 0 .5 0", "positive"),
            (b"0 .5 .5 .1 .1 0.9\n\xff", "UTF-8"),
        ]
        for row, why in rows:
            with self.subTest(row=row):
                path.write_bytes(row)
                with self.assertRaisesRegex(YoloImportError, why):
                    self.payload()

    def test_official_six_significant_export_can_be_clipped_with_warning(self):
        path = self.a / "part one/001.txt"
        # Synthetic six-significant-digit example with a rounded right edge just beyond 1.
        path.write_bytes(b"0 0.669506 0.55 0.660989 0.4 0.82\n")
        out = self.base / "official-clipped.json"
        result = self.cli("--payload-out", out)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1 box", result.stderr)
        self.assertIn("1 edge", result.stderr)
        self.assertIn("prediction A/part one/001.txt:1", result.stderr)
        p = json.loads(out.read_bytes())
        x, y, w, h = p["runs"][0]["predictions"][0]["bbox"]
        self.assertAlmostEqual(x + w / 2, 1.0, places=14)
        self.assertAlmostEqual(x - w / 2, 0.3390115, places=14)
        self.assertEqual((y, h), (.55, .4))
        self.assertEqual(p["runs"][0]["predictions"][0]["score"], .82)
        self.assertEqual(json.loads(result.stdout), audit(p))

    def test_gt_two_sides_warn_once_and_strict_mode_rejects(self):
        path = self.gt / "part one/001.txt"
        path.write_bytes(b"0 .330494 .330494 .660989 .660989\n")
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1 box", result.stderr)
        self.assertIn("2 edge", result.stderr)
        self.assertIn("ground truth/part one/001.txt:1", result.stderr)
        strict = self.cli("--strict-edges")
        self.assertEqual(strict.returncode, 2)
        self.assertFalse(strict.stdout)
        self.assertIn("outside", strict.stderr)

    def test_large_and_non_six_digit_overflow_not_repaired(self):
        path = self.a / "part one/001.txt"
        for row in (b"0 .669507 .55 .660989 .4 .82\n",
                    b"0 .6695061 .55 .6609891 .4 .82\n"):
            with self.subTest(row=row):
                path.write_bytes(row)
                result = self.cli()
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)
                self.assertIn("outside", result.stderr)
                self.assertNotIn("warning", result.stderr)

    def test_gt_rejects_predictions_and_nonfinite_coordinate(self):
        path = self.gt / "part one/001.txt"
        for row, why in ((b"0 .5 .5 .5 .5 .9", "5 columns"),
                         (b"0 inf .5 .5 .5", "normalized"),
                         (b"0 .5 .5 .5 .5 extra segmentation stuff", "5 columns")):
            with self.subTest(row=row):
                path.write_bytes(row)
                with self.assertRaisesRegex(YoloImportError, why):
                    self.payload()

    def test_manifest_rejects_duplicate_bad_sizes_mapping_and_case_collisions(self):
        cases = [
            ("dimensions", {"width": True}),
            ("dimensions", {"height": 0}),
            ("duplicate image", {"id": "frame-A"}),
            ("label_file", {"label_file": "PART ONE/001.TXT"}),
        ]
        before = self.meta["images"][1].copy()
        for why, field in cases:
            with self.subTest(field=field):
                self.meta["images"][1] = dict(before, **field)
                self.save_manifest()
                with self.assertRaisesRegex(YoloImportError, why):
                    self.payload()
        self.meta["images"][1] = before
        for classes in (["cat", "cat"], ["cat", ""], {"0": "cat"}, []):
            self.meta["classes"] = classes
            self.save_manifest()
            with self.assertRaisesRegex(YoloImportError, "classes"):
                self.payload()

    def test_path_is_relative_and_portable(self):
        # Exercise a rooted Windows path on every host without embedding a machine path.
        windows_rooted = PureWindowsPath("C:", "/", "escape.txt")
        self.assertTrue(windows_rooted.is_absolute())
        for key in ("../escape.txt", "/outside.txt", windows_rooted.as_posix(), "a\\escape.txt",
                    "sub//a.txt", "sub/./a.txt", "CON.txt", "a.txt:ads", "bad /a.txt"):
            self.meta["images"][1]["label_file"] = key
            self.save_manifest()
            with self.subTest(key=key), self.assertRaisesRegex(YoloImportError, "label_file"):
                self.payload()

    def test_symlink_outside_selected_root_is_rejected(self):
        outside = self.base / "outside.txt"
        outside.touch()
        src = self.a / "frame-B.txt"
        src.unlink()
        try:
            src.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("test environment does not permit symbolic links")
        with self.assertRaisesRegex(YoloImportError, "outside.*root"):
            self.payload()

    def test_input_ceiling_prevents_partial_import(self):
        row = b"0 .5 .5 .5 .5 .5\n"
        (self.a / "part one/001.txt").write_bytes(row * 5001)
        with self.assertRaisesRegex(YoloImportError, "5,000|5000"):
            self.payload()
        # A very large single input hits the byte guard, not geometric processing.
        (self.a / "part one/001.txt").write_bytes(b" " * (16 * 1024 * 1024 + 1))
        with self.assertRaisesRegex(YoloImportError, "16 MiB"):
            self.payload()

    def test_report_cli_writes_payload_only_on_success_and_never_overwrites(self):
        out = self.base / "prepared.json"
        cmd = self.cli("--payload-out", out, "--iou-threshold", ".75", "--confidence-threshold", ".20")
        self.assertEqual(cmd.returncode, 0, cmd.stderr)
        self.assertEqual(cmd.stderr, "")
        saved = out.read_bytes()
        p = json.loads(saved.decode("utf-8"))
        self.assertEqual(audit(p), json.loads(cmd.stdout))
        cmd = self.cli("--payload-out", out)
        self.assertEqual(cmd.returncode, 2)
        self.assertFalse(cmd.stdout)
        self.assertEqual(out.read_bytes(), saved)
        (self.b / "frame-B.txt").unlink()
        not_out = self.base / "must-not-be-created.json"
        cmd = self.cli("--payload-out", not_out)
        self.assertEqual(cmd.returncode, 2)
        self.assertNotIn("Traceback", cmd.stderr)
        self.assertFalse(cmd.stdout)
        self.assertFalse(not_out.exists())


if __name__ == "__main__":
    unittest.main()
