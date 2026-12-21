"""No network: exercise the official-resource downloader with small byte fixtures."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fetch_public_inputs import download

DATA = b"example payload"
ASSET=("weights.bin","https://example.invalid/weights.bin",sha256(DATA).hexdigest(),32)


class DownloadContract(unittest.TestCase):
    def test_good_file_and_verified_reuse(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            self.assertEqual(download(root,ASSET,lambda *a,**kw: BytesIO(DATA)).read_bytes(),DATA)
            self.assertEqual(download(root,ASSET,lambda *a,**kw: self.fail("existing file re-downloaded")).read_bytes(),DATA)

    def test_wrong_existing_bytes_are_preserved(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            file=root/ASSET[0]
            file.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError,"SHA256"):
                download(root,ASSET,lambda *a,**kw: self.fail("bad existing file silently replaced"))
            self.assertEqual(file.read_bytes(),b"different")

    def test_failed_hash_leaves_no_output(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaisesRegex(ValueError,"SHA256"):
                download(root,ASSET,lambda *a,**kw: BytesIO(b"bad bytes"))
            self.assertEqual(list(root.iterdir()),[])

    def test_size_cap_leaves_no_output(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaisesRegex(ValueError,"size limit"):
                download(root,ASSET,lambda *a,**kw: BytesIO(bytes(33)))
            self.assertEqual(list(root.iterdir()),[])
