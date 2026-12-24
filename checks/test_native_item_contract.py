"""Required run and frame fields and guarded close, from actual native failure."""
import asyncio,importlib,sys,types,unittest
from unittest.mock import patch
class NativeItem(unittest.TestCase):
    def test_required_item_arguments_and_close_protection(self):
        q=types.ModuleType('qwenpaw');p=types.ModuleType('qwenpaw.plugins');t=types.ModuleType('qwenpaw.plugins.tools')
        p.PluginContext=t.ToolContext=object
        class Result:
            @staticmethod
            def text(body,is_error=False):return (body,is_error)
        t.ToolResult=Result;t.ToolSpec=lambda **kw:kw
        with patch.dict(sys.modules,{'qwenpaw':q,'qwenpaw.plugins':p,'qwenpaw.plugins.tools':t}):
            sys.modules.pop('plugin.plugin',None)
            m=importlib.import_module('plugin.plugin'); instance=m.Plugin()
            class Registry:
                tools={}
                def register_tool(self,s):self.tools[s['name']]=s
            r=Registry();instance.register(r)
            spec=r.tools['boxcheck_evidence_item']
            self.assertEqual(set(spec['input_schema']['required']),{'receipt','run','box_id'})
            class Call:
                workspace_id='w';session_id='s';identity=types.SimpleNamespace(user_id='u',channel='console')
            c=Call(); key=instance.workbenches.key(c)
            instance.workbenches.entries[key]=(types.SimpleNamespace(session=types.SimpleNamespace(receipt=('t',{}))),None)
            result=asyncio.run(instance.close_workbench(c,{}))
            self.assertTrue(result[1])
            self.assertIn(key,instance.workbenches.entries)
            sys.modules.pop('plugin.plugin',None)
