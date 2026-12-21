"""Offline BoxAudit runner. Python 3.10+, standard library only."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from yolo_audit import audit, AuditInputError
from html_report import render_report
ROOT = Path(__file__).resolve().parent

def write_atomic(path, text):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w',encoding='utf-8',newline='\n', delete=False) as f:
        tmp=f.name
        try:
            f.write(text)
        except BaseException:
            f.close(); Path(tmp).unlink(missing_ok=True); raise
    try:
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser(description="BoxAudit: deterministic offline detection diagnostics.")
    p.add_argument('--input',type=Path,default=ROOT/'examples'/'demo.json',help='Input contract JSON; default: built-in synthetic experiment')
    p.add_argument('--out',type=Path,default=ROOT/'reports',help='Output directory (report.html + audit.json)')
    args=p.parse_args()
    try:
        if args.input.stat().st_size>12_000_000: raise ValueError('input larger than 12 MB')
        with args.input.open(encoding='utf-8-sig') as f: data=json.load(f)
        result=audit(data)
        html=render_report(data,result)
        serialized=json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
        args.out.mkdir(parents=True,exist_ok=True)
        write_atomic(args.out/'audit.json',serialized); write_atomic(args.out/'report.html',html)
        print('OK: audit.json and report.html generated.')
        for run in result['runs']:
            n=run['rules']['class_first']['counts']
            print(ascii(run['name'])+': TP={tp}, FP={fp}, FN={fn}'.format(**n))
        return 0
    except (AuditInputError, ValueError, OSError, RecursionError) as e:
        print('INPUT/OUTPUT ERROR: '+ascii(str(e)), file=sys.stderr)
        return 2
if __name__=='__main__': raise SystemExit(main())
