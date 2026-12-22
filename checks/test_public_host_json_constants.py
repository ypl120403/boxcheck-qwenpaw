"""The offline verifier requires standard JSON at both independent boundaries."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from checks.offline_asyncio_test_bootstrap import WINDOWS_WAKE_PAIR
from checks.test_public_host_report_types import CASE, LAUNCHER, ROOT


def local_launcher():
    # Keep the original actual CLI, asyncio and model-free test host; supply
    # only optional response metadata, which the verdict never examines.
    network_anchor="case, plugin, mutation = sys.argv[1:]"
    network_block='''
import socket
def deny_network(*_args, **_kwargs):
    raise AssertionError("network is not part of this local fixture")
socket.socket.connect = deny_network
socket.socket.connect_ex = deny_network
'''
    response_anchor="        return SimpleNamespace(is_error=False, content=[SimpleNamespace(text=text)])"
    envelope='''        if mutation.startswith("keys-constant-response:"):
            value=mutation.split(":",1)[1]
            text='{"private-test-field": {"value": '+value+'}, '+text[1:]
'''
    assert LAUNCHER.count(network_anchor)==1 and LAUNCHER.count(response_anchor)==1
    return WINDOWS_WAKE_PAIR + LAUNCHER.replace(network_anchor,network_block+network_anchor).replace(
        response_anchor,envelope+response_anchor)


class TestPublicHostJsonConstants(unittest.TestCase):
    def invoke(self, optional_payload, mutation):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            case=folder/"case.json"
            normal=json.dumps(CASE)
            case.write_text('{"private-test-field": {"value": '+optional_payload+'}, '+normal[1:],
                            encoding="utf-8")
            result=subprocess.run(
                [sys.executable,"-B","-c",local_launcher(),str(case),str(folder),mutation],
                cwd=ROOT,encoding="utf-8",capture_output=True,check=False)
            return result,(folder/"host-started").exists()

    def test_bare_constants_rejected_before_host_for_payload_and_after_for_envelope(self):
        for phase in ("payload","response"):
            for token in ("NaN","Infinity","-Infinity"):
                with self.subTest(phase=phase,token=token):
                    value=token if phase=="payload" else "0"
                    mode=("keys-constant-payload" if phase=="payload" else f"keys-constant-response:{token}")
                    result,started=self.invoke(value,mode)
                    self.assertEqual((result.returncode,result.stdout),(1,""))
                    expected="payload JSON" if phase=="payload" else "host response JSON"
                    self.assertIn(expected+": nonstandard numeric JSON constant",result.stderr)
                    self.assertNotIn("private-test-field",result.stderr)
                    self.assertNotIn(token,result.stderr)
                    self.assertEqual(started,phase=="response")

    def test_quoted_spellings_and_finite_exponents_preserve_exact_receipt(self):
        normal,started=self.invoke("0","keys-constant-response:0")
        self.assertEqual((normal.returncode,normal.stderr,started),(0,"",True))
        self.assertIs(json.loads(normal.stdout)["same_as_offline"],True)
        for value in ('"NaN"','"-Infinity"','"Infinity"',"4.2e+1"):
            with self.subTest(value=value):
                result,started=self.invoke(value,f"keys-constant-response:{value}")
                self.assertEqual((result.returncode,result.stdout,result.stderr,started),
                                 (0,normal.stdout,"",True))
