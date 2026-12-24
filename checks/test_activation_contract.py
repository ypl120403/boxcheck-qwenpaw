"""A registration must never claim runtime resource ownership before activation."""
from pathlib import Path
import importlib,sys,types,unittest
from unittest.mock import patch

class Lifecycle(unittest.TestCase):
    def test_defer_only_after_activation_and_close_all(self):
        # Local test of declaration order; the real QwenPaw runtime remains the gate.
        q=types.ModuleType('qwenpaw'); p=types.ModuleType('qwenpaw.plugins'); t=types.ModuleType('qwenpaw.plugins.tools')
        p.PluginContext=object;t.ToolContext=object;t.ToolResult=object
        t.ToolSpec=lambda **kw:kw
        with patch.dict(sys.modules,{'qwenpaw':q,'qwenpaw.plugins':p,'qwenpaw.plugins.tools':t}):
            m=importlib.import_module('plugin.plugin')
            instance=m.Plugin()
            class R:
                active=False
                cleanup=None
                def register_tool(self,s):pass
                def defer(self,cb,_):
                    if not self.active:raise AssertionError("Create resources in on_activate(), not register()")
                    self.cleanup=cb
                def on_activate(self,cb):self.activate=cb
                @property
                def resources(self):return self
            r=R();instance.register(r)
            self.assertIsNone(r.cleanup)
            r.active=True;r.activate(r)
            self.assertEqual(r.cleanup,instance.workbenches.close_all)
