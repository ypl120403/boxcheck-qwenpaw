"""Machine-readable JSON has a stable byte encoding when stdout is redirected."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class PreflightMachineJson(unittest.TestCase):
    def test_machine_json_with_gbk_pipe_is_utf8(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"case.json";path.write_text("{}",encoding="utf8")
            env=dict(os.environ,PYTHONIOENCODING="gbk",PYTHONUTF8="0")
            result=subprocess.run([sys.executable,"-B",str(root/"boxcheck_preflight.py"),"--case",str(path),"--out",str(Path(d)/"report.html"),"--json"],capture_output=True,env=env,timeout=15)
        self.assertEqual(result.returncode,2)
        self.assertEqual(json.loads(result.stdout.decode("utf8"))["status"],"blocked")
        self.assertTrue(any(x>=128 for x in result.stdout))
