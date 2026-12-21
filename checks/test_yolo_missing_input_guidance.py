import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "boxcheck_import_yolo.py"


class TestYoloMissingInputGuidance(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        base = Path(workspace.name)
        self.manifest = base / "images.json"
        self.gt = base / "gt"
        self.pred = base / "pred"
        self.output = base / "payload.json"
        self.manifest.write_text(json.dumps(dict(
            classes=["square"], images=[dict(id="image", width=32, height=32)],
        )), encoding="utf-8")
        for root in (self.gt, self.pred):
            root.mkdir()
            (root / "image.txt").touch()

    def run_import(self):
        return subprocess.run(
            [sys.executable, "-B", str(SCRIPT), "--manifest", str(self.manifest),
             "--gt", str(self.gt), "--result", "run-A", str(self.pred),
             "--payload-out", str(self.output)],
            capture_output=True, text=True, encoding="utf-8",
        )

    def assert_rejected(self):
        proc = self.run_import()
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertEqual(proc.stdout, "")
        self.assertFalse(self.output.exists())
        return proc.stderr

    def test_missing_manifest_asks_for_json_not_empty_txt(self):
        self.manifest.unlink()
        stderr = self.assert_rejected()
        self.assertIn("manifest: missing file", stderr)
        self.assertIn("JSON", stderr)
        self.assertIn("images", stderr)
        self.assertIn("classes", stderr)
        self.assertNotIn("TXT", stderr)

    def test_empty_json_manifest_is_not_a_valid_empty_scene(self):
        self.manifest.write_bytes(b"")
        stderr = self.assert_rejected()
        self.assertIn("manifest", stderr)
        self.assertIn("JSON", stderr)
        self.assertNotIn("TXT", stderr)

    def test_missing_yolo_txt_requires_confirmation_but_explicit_empty_is_valid(self):
        for root, role in ((self.gt, "ground truth"), (self.pred, "prediction run-A")):
            with self.subTest(role=role):
                path = root / "image.txt"
                path.unlink()
                try:
                    stderr = self.assert_rejected()
                    self.assertIn(f"{role}/image.txt: missing file", stderr)
                    self.assertIn("empty TXT", stderr)
                    self.assertIn("confirm", stderr)
                finally:
                    path.touch()
        proc = self.run_import()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)["ground_truth_count"], 0)
        payload = json.loads(self.output.read_bytes())
        self.assertEqual(payload["ground_truth"], [])
        self.assertEqual(payload["runs"][0]["predictions"], [])
