"""Probe the real stdlib metadata lookup with local synthetic distributions."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from checks.test_public_host_report_types import CASE, ROOT

HOST = """
from types import SimpleNamespace
import json
from yolo_audit import audit
class PluginTestHost:
    def __init__(self, root): pass
    async def __aenter__(self): return self
    async def __aexit__(self, *exc): pass
    async def load(self, plugin): pass
    async def call_tool(self, name, args):
        return SimpleNamespace(is_error=False, content=[SimpleNamespace(
            text=json.dumps({"report": audit(args["payload"])}))])
"""


def fixture(directory, version, record, *, reexport=False):
    package=directory/"qwenpaw"
    plugins=package/"plugins"
    plugins.mkdir(parents=True)
    for top in (package,plugins):
        (top/"__init__.py").write_text("",encoding="utf-8")
    if reexport:
        (plugins/"testing.py").write_text("from .runtime import PluginTestHost\n",encoding="utf-8")
    (plugins/("runtime.py" if reexport else "testing.py")).write_text(HOST,encoding="utf-8")
    if version is not None:
        distro(directory,version,record)


def distro(directory, version, record):
    metadata=directory/f"qwenpaw-{version}.dist-info"
    metadata.mkdir()
    (metadata/"METADATA").write_text(f"Metadata-Version: 2.1\nName: qwenpaw\nVersion: {version}\n",
                                    encoding="utf-8")
    if record is not None:
        (metadata/"RECORD").write_text(f"qwenpaw/plugins/{record},,\n",encoding="utf-8")


class TestPublicHostRuntimeVersion(unittest.TestCase):
    def test_report_reveals_only_version_attributed_to_loaded_host(self):
        for version,record,reexport,expected in (
            ("2.3.1","testing.py",False,"2.3.1"),
            ("2.3.7","testing.py",False,"2.3.7"),
            ("2.3.7","runtime.py",True,"2.3.7"),
            (None,None,False,"unknown"),
            ("2.3.7",None,False,"unknown"),
            ("2.3.7","unrelated.py",False,"unknown"),
        ):
            with self.subTest(version=version,record=record,reexport=reexport), tempfile.TemporaryDirectory() as tmp:
                home=Path(tmp)
                fixture(home,version,record,reexport=reexport)
                case=home/"case.json"
                case.write_text(json.dumps(CASE),encoding="utf-8")
                run=subprocess.run([sys.executable,"-B","-S",str(ROOT/"verify_public_host.py"),
                                    str(case),str(home)],cwd=ROOT,check=True,
                                   env={**os.environ,"PYTHONPATH":str(home)},
                                   encoding="utf-8",capture_output=True)
                self.assertNotIn(str(home),run.stdout+run.stderr)
                self.assertEqual(run.stderr,"")
                self.assertEqual(json.loads(run.stdout),{
                    "same_as_offline":True,"tool":"boxcheck_audit","images":1,
                    "ground_truth":1,"runs":1,"host":f"QwenPaw {expected} PluginTestHost",
                    "is_real_language_model":False})


    def test_conflicting_claims_are_unknown_but_an_unrelated_distribution_does_not_shadow(self):
        for same_origin,expected in ((True,"unknown"),(False,"2.3.7")):
            with self.subTest(same_origin=same_origin), tempfile.TemporaryDirectory() as tmp:
                home=Path(tmp)
                fixture(home,"2.3.7","testing.py")
                other=home/"other"
                other.mkdir()
                distro(home if same_origin else other,"2.4.0","testing.py")
                case=home/"case.json"
                case.write_text(json.dumps(CASE),encoding="utf-8")
                run=subprocess.run([sys.executable,"-B","-S",str(ROOT/"verify_public_host.py"),
                                    str(case),str(home)],cwd=ROOT,check=True,
                                   env={**os.environ,"PYTHONPATH":os.pathsep.join(map(str,(other,home)))},
                                   encoding="utf-8",capture_output=True)
                self.assertEqual(json.loads(run.stdout)["host"],f"QwenPaw {expected} PluginTestHost")
