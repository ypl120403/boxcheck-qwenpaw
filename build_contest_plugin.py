"""Build a deterministic standalone plugin, from explicit sources (no logs/data)."""
import argparse
from pathlib import Path
import re
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

SOURCE=Path(__file__).resolve().parent
ROOT=SOURCE/'plugin'
BASE=('LICENSE','NOTICE.txt','README.md','plugin.json','plugin.py','yolo_audit.py','workbench.py')
MODULES=('boxcheck_review_ui','boxcheck_visual_review','boxcheck_evidence','boxcheck_import_coco','boxcheck_import_yolo','payload_output')
RES=('review_ui/index.html','review_ui/app.js','examples/demo.json',
 'cases/01-blue/GT.json','cases/01-blue/A.json','cases/01-blue/B.json','cases/01-blue/scene.png',
 'cases/02-cross/images.json','cases/02-cross/GT/scene.txt','cases/02-cross/A/scene.txt','cases/02-cross/B/scene.txt','cases/02-cross/scene.png',
 'cases/03-empty/images.json','cases/03-empty/GT/tile.txt','cases/03-empty/A/tile.txt','cases/03-empty/B/tile.txt','cases/03-empty/missing-GT/not-tile.txt','cases/03-empty/scene.png','cases/03-empty/wrong-size.png')
SHIP=BASE+tuple(n+'.py' for n in MODULES)+RES

def data(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'invalid distribution member: {path.name}')
    return path.read_bytes()

def build(target):
    with ZipFile(target,'x') as archive:
        for name in SHIP:
            if name in BASE: content=data(ROOT/name)
            elif name.endswith('.py') and name[:-3] in MODULES:
                # Only normalise imports for package-relative loading; both UI
                # and audit still use exactly the same kernel implementation.
                source=data(SOURCE/name).decode('utf8')
                source=re.sub(r'(?m)^from ('+'|'.join(MODULES+('yolo_audit',))+r') import ',r'from .\1 import ',source)
                content=source.encode('utf8')
            else:content=data(SOURCE/name)
            entry=ZipInfo(name,(2026,1,1,0,0,0))
            entry.external_attr=0o100644<<16;entry.compress_type=ZIP_DEFLATED
            archive.writestr(entry,content)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('new_zip',type=Path)
    build(p.parse_args().new_zip)
