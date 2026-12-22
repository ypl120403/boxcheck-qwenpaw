import codecs
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT/"boxcheck_evidence.py"
FIXTURE = ROOT/"examples"/"preview"/"synthetic-case.json"


class TestEvidenceJsonContext(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        root = Path(t.name)
        data = FIXTURE.read_bytes()
        case = json.loads(data)
        request = json.dumps(dict(action="compare", rule="class_first", runs=[r["name"] for r in case["runs"]])).encode()
        self.case, self.request = root/"synthetic-private-case.json", root/"synthetic-private-request.json"
        self.case.write_bytes(data)
        self.request.write_bytes(request)
        self.inputs = {self.case: data, self.request: request}

    def run_cli(self, form="json"):
        return subprocess.run([sys.executable, "-B", "-X", "utf8", str(ENTRY),
                               str(self.case), str(self.request), "--format", form],
                              capture_output=True, encoding="utf-8", timeout=10)

    def test_error_names_the_input_role_and_never_echoes_paths_or_body(self):
        for source, role in ((self.case, "案例 JSON"), (self.request, "请求 JSON")):
            for raw, reason in ((None, "找不到文件"), (b'{"synthetic-secret": 1, "synthetic-secret": 2}', "重复字段"),
                                (b'{"synthetic-secret": }', "第 1 行"), (b"\xff", "UTF-8"),
                                (b'{"synthetic-secret":-Infinity}', "NaN 或 Infinity")):
                with self.subTest(role=role, reason=reason):
                    if raw is None:
                        source.unlink()
                    else:
                        source.write_bytes(raw)
                    try:
                        proc = self.run_cli()
                        self.assertEqual((proc.returncode, proc.stdout), (2, ""))
                        self.assertIn("CANNOT_READ_JSON", proc.stderr)
                        self.assertIn(role, proc.stderr)
                        self.assertIn(reason, proc.stderr)
                        self.assertNotIn(str(source.parent), proc.stderr)
                        self.assertNotIn(source.name, proc.stderr)
                        self.assertNotIn("synthetic-secret", proc.stderr)
                    finally:
                        source.write_bytes(self.inputs[source])

    def test_bom_removal_does_not_change_success_output(self):
        for form in ("json", "html"):
            with self.subTest(form=form):
                plain = self.run_cli(form)
                self.assertEqual(plain.returncode, 0, plain.stderr)
                for p, data in self.inputs.items():
                    p.write_bytes(codecs.BOM_UTF8 + data)
                try:
                    bom = self.run_cli(form)
                    self.assertEqual((bom.returncode, bom.stdout, bom.stderr),
                                     (plain.returncode, plain.stdout, plain.stderr))
                finally:
                    for p, data in self.inputs.items():
                        p.write_bytes(data)
