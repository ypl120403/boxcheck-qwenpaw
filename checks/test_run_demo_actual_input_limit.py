import codecs
from contextlib import redirect_stderr,redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_demo

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT/"run_demo.py"
HTML = ROOT/"html_report.py"
FIXTURE = ROOT/"examples"/"demo.json"
LIMIT = 12_000_000


def padded(raw, size):
    return raw + b" " * (size-len(raw))


def cli(entry, *args):
    return subprocess.run([sys.executable,"-B","-X","utf8",str(entry),*map(str,args)],
                          capture_output=True,encoding="utf-8",timeout=10)


class TestRunDemoActualInputLimit(unittest.TestCase):
    def test_size_at_limit_counts_utf8_bom_and_plus_one_is_rejected(self):
        base=FIXTURE.read_bytes()
        for prefix in (b"",codecs.BOM_UTF8):
            with self.subTest(bom=bool(prefix)),tempfile.TemporaryDirectory() as d:
                case=Path(d)/"case.json"
                out=Path(d)/"out"
                case.write_bytes(padded(prefix+base,LIMIT))
                self.assertEqual(case.stat().st_size,LIMIT)
                accepted=cli(DEMO,"--input",case,"--out",out)
                self.assertEqual(accepted.returncode,0,accepted.stderr)
                report=out/"report.html"
                audit=out/"audit.json"
                both={p:p.read_bytes() for p in (report,audit)}
                self.assertTrue(json.loads(both[audit])["runs"])
                with case.open("ab") as f:
                    f.write(b" ")
                rejected=cli(DEMO,"--input",case,"--out",out)
                self.assertEqual((rejected.returncode,rejected.stdout),(2,""))
                self.assertIn("input larger than 12 MB",rejected.stderr)
                for p,raw in both.items():
                    self.assertEqual(p.read_bytes(),raw)
                standalone=Path(d)/"standalone.html"
                normal=cli(HTML,case,audit,standalone)
                self.assertEqual(normal.returncode,0,normal.stderr)
                self.assertEqual(standalone.read_bytes(),both[report])

    def test_partial_bom_at_eof_keeps_existing_empty_json_diagnostic(self):
        with tempfile.TemporaryDirectory() as d:
            case,out=Path(d)/"case.json",Path(d)/"out"
            case.write_bytes(b"")
            empty=cli(DEMO,"--input",case,"--out",out)
            self.assertEqual((empty.returncode,empty.stdout),(2,""))
            self.assertIn("Expecting value",empty.stderr)
            for raw in (codecs.BOM_UTF8[:1],codecs.BOM_UTF8[:2]):
                with self.subTest(length=len(raw)):
                    case.write_bytes(raw)
                    rejected=cli(DEMO,"--input",case,"--out",out)
                    self.assertEqual((rejected.returncode,rejected.stdout,rejected.stderr),
                                     (empty.returncode,empty.stdout,empty.stderr))
                    self.assertFalse(out.exists())

    def test_actual_opened_bytes_reject_plus_one_after_a_stale_stat(self):
        base=FIXTURE.read_bytes()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            case=root/"case.json"
            out=root/"out";out.mkdir()
            actual=padded(base,LIMIT+1)
            case.write_bytes(actual)
            reports={out/"report.html":b"preserve-html",out/"audit.json":b"preserve-json"}
            for p,raw in reports.items():
                p.write_bytes(raw)
            real_stat=Path.stat
            injected=False

            class StaleMetadata:
                st_size=LIMIT
                def __init__(self, actual): self.actual=actual
                def __getattr__(self, name): return getattr(self.actual,name)

            def stat_once(p,*a,**kw):
                nonlocal injected
                actual_stat=real_stat(p,*a,**kw)
                if p==case and not injected:
                    injected=True
                    return StaleMetadata(actual_stat)
                return actual_stat

            stdout,stderr=StringIO(),StringIO()
            with (patch.object(Path,"stat",new=stat_once),
                  patch.object(sys,"argv",["run_demo.py","--input",str(case),"--out",str(out)]),
                  redirect_stdout(stdout),redirect_stderr(stderr)):
                rc=run_demo.main()
            self.assertTrue(injected)
            self.assertEqual((rc,stdout.getvalue()),(2,""))
            self.assertIn("input larger than 12 MB",stderr.getvalue())
            self.assertEqual(case.read_bytes(),actual)
            self.assertEqual(set(out.iterdir()),set(reports))
            for p,raw in reports.items():
                self.assertEqual(p.read_bytes(),raw)
