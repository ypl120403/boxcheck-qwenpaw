from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fetch_public_inputs import download


class ShortReader(BytesIO):
    """A conforming stream that can return less than requested without EOF."""
    def read(self, n=-1):
        return super().read(min(n, 1024) if n >= 0 else 1024)


def asset(expected, maximum):
    return ("fixture.bin", "https://example.invalid/pinned-fixture",
            sha256(expected).hexdigest(), maximum)


class TestFixtureShortReads(unittest.TestCase):
    def test_valid_content_and_exact_limit_both_survive_short_reads(self):
        cap = 262144
        for size in (0, 220000, cap):
            data = bytes(i % 251 for i in range(size))
            for stream in (BytesIO, ShortReader):
                with self.subTest(size=size, stream=stream.__name__), TemporaryDirectory() as directory:
                    root = Path(directory)
                    result = download(root, asset(data, cap), lambda *_a, **_k: stream(data))
                    self.assertEqual(result.read_bytes(), data)
                    self.assertEqual(list(root.iterdir()), [result])

    def test_size_still_rejected_even_when_exact_limit_is_followed_by_one_byte(self):
        cap = 131072
        data = b"p" * cap + b"x"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "size limit"):
                download(root, asset(data, cap), lambda *_a, **_k: ShortReader(data))
            self.assertEqual(list(root.iterdir()), [])

    def test_hash_still_checked_after_multiple_short_reads(self):
        good, received = b"z" * 12000, b"x" * 12000
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                download(root, asset(good, 32768), lambda *_a, **_k: ShortReader(received))
            self.assertEqual(list(root.iterdir()), [])

    def test_existing_file_appearing_during_download_is_not_overwritten(self):
        good = b"z" * 3000
        with TemporaryDirectory() as directory:
            root = Path(directory)
            meta = asset(good, 4000)
            dest = root / meta[0]

            def open_and_place_independent_file(*_args, **_kwargs):
                dest.write_bytes(b"unrelated file")
                return ShortReader(good)

            with self.assertRaisesRegex(ValueError, "SHA256"):
                download(root, meta, open_and_place_independent_file)
            self.assertEqual(dest.read_bytes(), b"unrelated file")
            self.assertEqual(list(root.iterdir()), [dest])
