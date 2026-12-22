"""Offline BoxAudit runner. Python 3.10+, standard library only."""
import argparse
from contextlib import ExitStack
from itertools import islice
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
from yolo_audit import audit, AuditInputError
from html_report import load_unique_json, protect_report_source, render_report
ROOT = Path(__file__).resolve().parent
INPUT_BYTE_LIMIT = 12_000_000

def _write_reports(*reports):
    # Do not replace either report until both temporaries have been written
    # and closed. The two final replacements are still separate operations.
    with ExitStack() as cleanup:
        staged = []
        for path, content in reports:
            file = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                               newline="\n", delete=False)
            temp = Path(file.name)
            cleanup.callback(temp.unlink, missing_ok=True)
            with file:
                if callable(content):
                    content(file)
                else:
                    file.write(content)
            staged.append((temp, path))
        for i, (temp, path) in enumerate(staged):
            try:
                os.replace(temp, path)
            except OSError as exc:
                if not i:
                    raise
                updated = ", ".join(previous.name for _, previous in staged[:i])
                cause = exc.strerror or (str(exc) if exc.filename is None and exc.filename2 is None
                                         else type(exc).__name__)
                raise ValueError(
                    f"partial report update: {updated} updated; {path.name} replacement failed. "
                    f"Do not use these reports together; rerun to refresh both. Cause: {cause}"
                ) from exc

def _audit_content(result):
    # Keep the original encoder fast path for ordinary reports. The count of
    # actual per-class rows identifies large audit outputs without serializing
    # the full document to decide whether it should be streamed.
    rows = sum(len(rule["per_class"]) for run in result["runs"]
               for rule in run["rules"].values())
    if rows < 4096:
        return json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    def write(stream):
        chunks = json.JSONEncoder(indent=2, ensure_ascii=False, allow_nan=False).iterencode(result)
        while block := "".join(islice(chunks, 4096)):
            stream.write(block)
        stream.write("\n")

    return write


def _check_report_targets(*targets):
    # Preview both fixed destinations before any output is replaced. This
    # checks known path types, not whether two separate writes will succeed.
    for target in targets:
        try:
            mode = target.lstat().st_mode
        except FileNotFoundError:
            continue
        # os.replace updates the destination entry, not a symlink's target.
        if not (stat.S_ISREG(mode) or stat.S_ISLNK(mode)):
            raise ValueError(f"output target {target.name} is not a regular file or symbolic link")


def main():
    p=argparse.ArgumentParser(description="BoxAudit: deterministic offline detection diagnostics.")
    p.add_argument('--input',type=Path,default=ROOT/'examples'/'demo.json',help='Input contract JSON; default: built-in synthetic experiment')
    p.add_argument('--out',type=Path,default=ROOT/'reports',help='Output directory (report.html + audit.json)')
    args=p.parse_args()
    try:
        audit_path, report_path = args.out/'audit.json', args.out/'report.html'
        input_stat = args.input.stat()
        if input_stat.st_size>INPUT_BYTE_LIMIT: raise ValueError('input larger than 12 MB')
        protect_report_source(args.input, input_stat, audit_path, report_path,
                              hint="choose a different --out directory")
        _check_report_targets(audit_path, report_path)
        data=load_unique_json(args.input, byte_limit=INPUT_BYTE_LIMIT, size_hint=input_stat.st_size)
        result=audit(data)
        html=render_report(data,result)
        serialized=_audit_content(result)
        args.out.mkdir(parents=True,exist_ok=True)
        _write_reports((audit_path, serialized), (report_path, html))
        print('OK: audit.json and report.html generated.')
        for run in result['runs']:
            n=run['rules']['class_first']['counts']
            print(ascii(run['name'])+': TP={tp}, FP={fp}, FN={fn}'.format(**n))
        return 0
    except (AuditInputError, ValueError, OSError, RecursionError) as e:
        print('INPUT/OUTPUT ERROR: '+ascii(str(e)), file=sys.stderr)
        return 2
if __name__=='__main__': raise SystemExit(main())
