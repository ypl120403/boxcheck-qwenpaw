"""Local fixture verification uses the same actual byte ceiling as downloads."""
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fetch_public_inputs import download


def fixture(reference, cap):
    return ("fixture.bin","https://example.invalid/fixture",sha256(reference).hexdigest(),cap)


class LocalReader:
    def __init__(self, stream, seen):
        self.stream,self.seen=stream,seen

    def __enter__(self):
        self.stream.__enter__()
        return self

    def __exit__(self,*exc):
        return self.stream.__exit__(*exc)

    def read(self,n):
        chunk=self.stream.read(min(n,7))
        self.seen.append((n,len(chunk)))
        return chunk


@contextmanager
def observed_reads(path):
    real_open=Path.open
    reads,buffering=[],[]
    def opening(candidate,mode="r",*args,**kwargs):
        stream=real_open(candidate,mode,*args,**kwargs)
        if candidate==path and mode=="rb":
            buffering.append(kwargs.get("buffering"))
            return LocalReader(stream,reads)
        return stream
    with patch.object(Path,"open",new=opening):
        yield reads,buffering


class TestCachedFixtureByteBudget(unittest.TestCase):
    def test_exact_cached_and_empty_short_reads_still_verify_without_network_or_rewrite(self):
        for cap,data in ((0,b""),(31,b"x"*31),(31,b"short body")):
            with self.subTest(cap=cap,size=len(data)), TemporaryDirectory() as d:
                root=Path(d)
                asset=fixture(data,cap)
                existing=root/asset[0]
                existing.write_bytes(data)
                original=existing.stat()
                with observed_reads(existing) as (reads,buffering):
                    self.assertEqual(download(root,asset,lambda *_a,**_k: self.fail("opened URL")),existing)
                self.assertEqual(sum(length for _,length in reads),len(data))
                self.assertEqual(buffering,[0])
                after=existing.stat()
                self.assertEqual((after.st_ino,after.st_mtime_ns),(original.st_ino,original.st_mtime_ns))
                self.assertEqual(existing.read_bytes(),data)

    def test_oversized_existing_input_is_rejected_at_cap_plus_one_even_with_matching_digest(self):
        for cap in (0,31):
            with self.subTest(cap=cap), TemporaryDirectory() as d:
                root=Path(d)
                data=b"z"*(cap+211)
                asset=fixture(data,cap)
                existing=root/asset[0]
                existing.write_bytes(data)
                with observed_reads(existing) as (reads,buffering):
                    with self.assertRaisesRegex(ValueError,"size limit"):
                        download(root,asset,lambda *_a,**_k: self.fail("opened URL"))
                self.assertEqual(sum(length for _,length in reads),cap+1)
                self.assertEqual(buffering,[0])
                self.assertEqual(existing.read_bytes(),data)
                self.assertEqual(list(root.iterdir()),[existing])

    def test_late_other_filename_owner_is_read_at_most_cap_plus_one_and_not_replaced(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            cap=31
            expected=b"the good value"
            other=b"wrong existing bytes"*41
            asset=fixture(expected,cap)
            existing=root/asset[0]
            def fetch(*_a,**_k):
                existing.write_bytes(other)
                return BytesIO(expected)
            with observed_reads(existing) as (reads,buffering):
                with self.assertRaisesRegex(ValueError,"size limit"):
                    download(root,asset,fetch)
            self.assertEqual(sum(length for _,length in reads),cap+1)
            self.assertEqual(buffering,[0])
            self.assertEqual(existing.read_bytes(),other)
            self.assertEqual(list(root.iterdir()),[existing])
