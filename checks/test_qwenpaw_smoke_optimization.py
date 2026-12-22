"""The offline smoke verifier must perform its checks even under Python -O."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from checks.offline_asyncio_test_bootstrap import WINDOWS_WAKE_PAIR

ROOT=Path(__file__).resolve().parents[1]
LAUNCHER=WINDOWS_WAKE_PAIR + r"""
import json
from pathlib import Path
import runpy
import socket
import sys
from types import ModuleType, SimpleNamespace

def no_network(*args, **kwargs):
    raise RuntimeError("network disabled in this model-free fixture")
socket.socket.connect=no_network
socket.socket.connect_ex=no_network
socket.create_connection=no_network

script, plugin, fixture, selected_optimize = sys.argv[1:]
if sys.flags.optimize != int(selected_optimize):
    raise RuntimeError("wrong optimization flag for fixture")
class PluginTestHost:
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): pass
    def __init__(self, work): self.work=work
    async def load(self, path):
        if path != Path(plugin).resolve():
            raise RuntimeError("unexpected plugin argument")
    async def call_tool(self, name, args):
        if name != "boxcheck_audit" or not args["payload"]["runs"]:
            raise RuntimeError("unexpected smoke invocation")
        counts=dict(tp=0,fp=2,duplicates=0,fn=1) if fixture=="wrong" else dict(tp=1,fp=1,duplicates=1,fn=0)
        report={"runs":[{"rules":{"class_first":{"counts":counts}}}]}
        text=json.dumps({"report":report})
        return SimpleNamespace(is_error=fixture=="error",content=[SimpleNamespace(text=text)])

module=ModuleType("qwenpaw.plugins.testing")
module.PluginTestHost=PluginTestHost
sys.modules[module.__name__]=module
sys.argv[:]=[script,plugin]
runpy.run_path(script,run_name="__main__")
"""


class TestQwenPawSmokeOptimization(unittest.TestCase):
    def invoke(self,fixture,optimized):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            python_flags=["-B","-S",*(["-O"] if optimized else [])]
            env=dict(os.environ)
            env.pop("PYTHONOPTIMIZE",None)
            return subprocess.run([sys.executable,*python_flags,"-c",LAUNCHER,
                                   str(ROOT/"verify_qwenpaw.py"),str(root/"plugin"),fixture,
                                   str(int(optimized))],cwd=root,env=env,capture_output=True,
                                  encoding="utf-8",check=False)

    def test_wrong_counts_or_host_error_do_not_print_ok_in_either_execution_mode(self):
        for optimized in (False,True):
            for fixture in ("wrong","error"):
                with self.subTest(optimized=optimized,fixture=fixture):
                    result=self.invoke(fixture,optimized)
                    self.assertEqual((result.returncode,result.stdout),(1,""))
                    if fixture=="wrong":
                        self.assertTrue(result.stderr.endswith(
                            "AssertionError: {'tp': 0, 'fp': 2, 'duplicates': 0, 'fn': 1}\n"))
                    else:
                        self.assertIn("AssertionError: namespace(is_error=True,",result.stderr)

    def test_valid_receipt_keeps_its_schema_order_and_bytes(self):
        expected=json.dumps(dict(host="QwenPaw PluginTestHost",tool="boxcheck_audit",
                                 expected=[1,1,1,0],actual=[1,1,1,0],
                                 keys=["tp","fp","duplicates","fn"],ok=True))+"\n"
        for optimized in (False,True):
            with self.subTest(optimized=optimized):
                result=self.invoke("clean",optimized)
                self.assertEqual((result.returncode,result.stdout,result.stderr),(0,expected,""))
