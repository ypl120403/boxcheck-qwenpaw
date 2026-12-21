"""Import failures identify the selected input role without leaking its path."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TRUTH = {"images": [{"id": 1, "width": 80, "height": 60}],
         "categories": [{"id": 7, "name": "测试类别"}],
         "annotations": [{"id": 1, "image_id": 1, "category_id": 7, "bbox": [1, 2, 8, 9]}]}
PREDS = [{"image_id": 1, "category_id": 7, "bbox": [1, 2, 8, 9], "score": .9}]


class CocoJsonSourceErrors(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "private-input-location"
        self.root.mkdir()
        self.paths = [self.root / filename for filename in ("case.json","first.json","second.json")]
        self.payload = self.root / "existing-normalized.json"
        self.payload.write_bytes(b'{"already_saved": true}')
        for path, data in zip(self.paths, [TRUTH,PREDS,[]]):
            path.write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8-sig")

    def run_import(self, name0="alpha", name1="beta", output=None):
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "boxcheck_import_coco.py"),
             "--gt", str(self.paths[0]), "--result", name0, str(self.paths[1]),
             "--result", name1, str(self.paths[2]), "--payload-out", str(self.payload if output is None else output)],
            capture_output=True, check=False,
        )

    def assert_source_error(self, response, role, detail):
        self.assertEqual(response.returncode, 2, response.stderr)
        self.assertFalse(response.stdout)
        message = response.stderr.decode("utf-8")
        self.assertTrue(message.startswith("CANNOT_READ_JSON:"), message)
        self.assertIn(role,message)
        self.assertIn(detail,message)
        self.assertNotIn("private-input-location",message)
        self.assertEqual(len(response.stderr.splitlines()),1)
        self.assertEqual(self.payload.read_bytes(), b'{"already_saved": true}')

    def test_same_duplicate_input_identifies_gt_and_both_named_result_slots(self):
        errors = []
        for path,role in zip(self.paths,("--gt","--result 'alpha'","--result 'beta'")):
            good = path.read_bytes()
            try:
                path.write_bytes(b'{"repeated":0,"repeated":1}')
                result = self.run_import()
                with self.subTest(role=role):
                    self.assert_source_error(result,role,"duplicate JSON field")
                errors.append(result.stderr)
            finally:
                path.write_bytes(good)
        self.assertEqual(len(set(errors)),3)

    def test_missing_file_and_invalid_encoding_name_the_role_without_private_path(self):
        path = self.paths[1]
        path.unlink()
        self.assert_source_error(self.run_import(),"--result 'alpha'","file not found")
        path.write_bytes(b"\xff")
        self.assert_source_error(self.run_import(),"--result 'alpha'","utf-8")

    def test_invalid_name_cannot_inject_a_line_in_a_json_error(self):
        self.paths[2].write_text("{\n mistake",encoding="utf-8")
        result = self.run_import(name1="beta\nfaux")
        self.assert_source_error(result,"--result 'beta\\nfaux'","line 2 column 2")

    def test_legal_bom_and_unicode_category_or_names_still_produce_the_same_audit(self):
        fresh = self.root / "new-report.json"
        result = self.run_import(name1="第二路",output=fresh)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertFalse(result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual([r["name"] for r in report["runs"]], ["alpha","第二路"])
        self.assertEqual(report["runs"][0]["rules"]["class_first"]["counts"]["tp"],1)
        self.assertEqual(json.loads(fresh.read_bytes())["ground_truth"][0]["label"],"测试类别")
