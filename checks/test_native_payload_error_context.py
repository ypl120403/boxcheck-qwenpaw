from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT/"examples"
COMMANDS = (
    ("boxcheck_import_coco.py", ["--gt", EXAMPLE/"coco-native"/"annotations.json",
                                "--result", "A", EXAMPLE/"coco-native"/"path-a.json"], "CANNOT_WRITE_PAYLOAD"),
    ("boxcheck_import_yolo.py", ["--manifest", EXAMPLE/"yolo"/"images.json", "--gt", EXAMPLE/"yolo"/"truth",
                                "--result", "A", EXAMPLE/"yolo"/"A"], "YOLO import"),
)


class TestNativePayloadErrorContext(unittest.TestCase):
    def test_real_output_path_errors_do_not_echo_private_filename(self):
        for script, args, prefix in COMMANDS:
            with self.subTest(entry=script), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                existing = root/"synthetic-private-output.json"
                existing.write_bytes(b"keep existing")
                for dest, expected in ((existing, "already exists"),
                                       (root/"synthetic-private-missing-parent"/existing.name, "parent directory"),
                                       (existing/"child.json", "parent directory")):
                    with self.subTest(reason=expected, leaf=dest.name):
                        proc = subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT/script),
                                               *map(str,args), "--payload-out", str(dest)],
                                              capture_output=True, encoding="utf-8", timeout=10)
                        self.assertEqual((proc.returncode, proc.stdout), (2, ""))
                        self.assertIn(prefix, proc.stderr)
                        self.assertIn("--payload-out", proc.stderr)
                        self.assertIn(expected, proc.stderr)
                        self.assertNotIn(str(root), proc.stderr)
                        self.assertNotIn("synthetic-private", proc.stderr)
                        self.assertEqual(existing.read_bytes(), b"keep existing")
                        self.assertEqual(list(root.iterdir()), [existing])
