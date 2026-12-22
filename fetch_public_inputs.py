"""Download only the explicitly requested, pinned official test inputs."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from public_bridge import COCO8_SHA, WEIGHTS_SHA, ensure_hash

ASSETS = (
    ("yolo26n.pt", "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt", WEIGHTS_SHA, 64*1024*1024),
    ("coco8.zip", "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip", COCO8_SHA, 8*1024*1024),
)


def _verify_existing_asset(path, expected, maximum):
    digest=sha256()
    remaining=maximum
    # Use a real-byte sentinel, with no buffered read-ahead beyond the limit.
    with path.open("rb",buffering=0) as source:
        while chunk := source.read(min(1024*1024,remaining+1)):
            remaining-=len(chunk)
            if remaining<0:
                raise ValueError(f"{path.name}: existing file exceeds its size limit")
            digest.update(chunk)
    observed=digest.hexdigest()
    if observed!=expected:
        raise ValueError(f"unexpected SHA256 for {path.name}: {observed}")


def download(directory, asset, open_url=urlopen):
    name, url, digest, maximum = asset
    dest = directory/name
    if dest.exists():
        _verify_existing_asset(dest,digest,maximum)
        return dest
    temp = None
    try:
        with NamedTemporaryFile(dir=directory,prefix=".boxcheck-download-",delete=False) as target:
            temp=Path(target.name)
            with open_url(url,timeout=60) as source:
                remaining = maximum
                while remaining > 0:
                    chunk = source.read(min(128*1024, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise ValueError(f"{name}: download exceeds its size limit")
                    target.write(chunk)
                else:
                    if source.read(1):
                        raise ValueError(f"{name}: download exceeds its size limit")
        ensure_hash(temp,digest)
        # Do not replace an existing file, including a file created during the download.
        try:
            os.link(temp,dest)
        except FileExistsError:
            _verify_existing_asset(dest,digest,maximum)
        return dest
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for asset in ASSETS:
        print(f"SHA256 verified: {download(args.out,asset)}")


if __name__=="__main__":
    main()
