import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ENTRY = Path(__file__).resolve().parents[1] / "boxcheck_import_yolo.py"


class TestYoloPhysicalLabelIdentity(unittest.TestCase):
    def setUp(self):
        scope = tempfile.TemporaryDirectory()
        self.addCleanup(scope.cleanup)
        self.root = Path(scope.name)
        self.manifest = self.root / "images.json"
        self.manifest.write_text(json.dumps(dict(classes=["square"], images=[
            dict(id=id_, width=48, height=48) for id_ in ("first", "second")
        ])), encoding="utf-8")
        self.gt = self.root / "truth"
        self.pred_a = self.root / "run-a"
        self.pred_b = self.root / "run-b"
        for directory, row in ((self.gt, b"0 .5 .5 .25 .25\n"),
                               (self.pred_a, b"0 .5 .5 .25 .25 .9\n"),
                               (self.pred_b, b"0 .5 .5 .25 .25 .9\n")):
            directory.mkdir()
            for stem in ("first", "second"):
                (directory / (stem + ".txt")).write_bytes(row)
        self.output = self.root / "payload.json"

    def cli(self):
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(ENTRY), "--manifest", str(self.manifest),
             "--gt", str(self.gt), "--result", "A", str(self.pred_a), "--result", "B", str(self.pred_b),
             "--payload-out", str(self.output)], capture_output=True, encoding="utf-8", timeout=10,
        )

    def link(self, src, target):
        try:
            os.link(src, target)
        except (OSError, NotImplementedError) as e:
            self.skipTest(f"hard links not available for the temporary directory: {type(e).__name__}")

    def assert_alias_rejected(self, directory, field):
        source, other = directory/"first.txt", directory/"second.txt"
        old = source.read_bytes()
        other.unlink()
        self.link(source, other)
        self.assertTrue(os.path.samefile(source, other))
        proc = self.cli()
        self.assertEqual((proc.returncode, proc.stdout), (2, ""))
        self.assertIn(field + "/second.txt", proc.stderr)
        self.assertIn("same physical label file", proc.stderr)
        self.assertFalse(self.output.exists())
        self.assertTrue(os.path.samefile(source, other))
        self.assertEqual(source.read_bytes(), old)

    def test_ground_truth_hardlink_cannot_count_as_two_images(self):
        self.assert_alias_rejected(self.gt, "ground truth")

    def test_prediction_hardlink_cannot_count_as_two_images_in_one_run(self):
        self.assert_alias_rejected(self.pred_b, "prediction B")

    def assert_valid_two_frames(self):
        proc = self.cli()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["ground_truth_count"], 2)
        for run in report["runs"]:
            for rule in run["rules"].values():
                self.assertEqual(tuple(rule["counts"][key] for key in ("tp", "fp", "fn")), (2, 0, 0))
        self.assertTrue(self.output.is_file())

    def test_equal_bytes_in_different_entities_remain_valid(self):
        self.assertEqual((self.gt/"first.txt").read_bytes(), (self.gt/"second.txt").read_bytes())
        self.assertFalse(os.path.samefile(self.gt/"first.txt", self.gt/"second.txt"))
        self.assert_valid_two_frames()

    def test_prediction_runs_may_share_a_file_without_sharing_a_group(self):
        target = self.pred_b/"first.txt"
        target.unlink()
        self.link(self.pred_a/"first.txt", target)
        self.assertTrue(os.path.samefile(self.pred_a/"first.txt", target))
        self.assert_valid_two_frames()
