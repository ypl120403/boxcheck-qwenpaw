"""Contest R1: protect the native adapter and workbench from kernel drift."""
import hashlib
import json
from pathlib import Path
import unittest
import yolo_audit as cli_kernel
from plugin import yolo_audit as plugin_kernel

ROOT=Path(__file__).resolve().parents[1]

class ContestKernel(unittest.TestCase):
    def test_one_module_with_full_frame_lookup(self):
        self.assertIs(cli_kernel,plugin_kernel)
        self.assertTrue(callable(plugin_kernel.audit_selected_predictions))

    def test_legacy_plugin_demo_golden(self):
        with (ROOT/'examples/demo.json').open(encoding='utf8') as f:
            old_case=json.load(f)
        report=plugin_kernel.audit(old_case)
        canonical=json.dumps(report,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
        self.assertEqual(hashlib.sha256(canonical).hexdigest(),'6670855939521d25bdef233fea3e9bc8ce2135bdadddbc9d823833e0e357bd63')

    def test_scoped_version(self):
        manifest=json.loads((ROOT/'plugin/plugin.json').read_text(encoding='utf8'))
        self.assertEqual((ROOT/'VERSION').read_text(encoding='ascii').strip(), '0.3.1')
        self.assertEqual((manifest['id'],manifest['version']),('boxcheck-audit','0.3.1'))
