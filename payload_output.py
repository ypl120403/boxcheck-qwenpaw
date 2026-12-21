"""Exclusive local payload output with conservative cleanup on failure."""
from contextlib import contextmanager
import os
from pathlib import Path
import stat


@contextmanager
def open_new_payload(path, *, binary=False):
    """Open a new output only; remove a failed write if it is still ours."""
    path = Path(path)
    created = None
    mode, options = ("xb", {}) if binary else ("x", {"encoding": "utf-8"})
    try:
        with path.open(mode, **options) as stream:
            created = os.fstat(stream.fileno())
            yield stream
    except BaseException:
        if created is not None and created.st_ino and stat.S_ISREG(created.st_mode):
            # Check the entry itself, not a later symlink's target. This is
            # best-effort cleanup, not an atomic compare-and-unlink operation.
            try:
                current = path.lstat()
                if stat.S_ISREG(current.st_mode) and os.path.samestat(created, current):
                    path.unlink()
            except OSError:
                pass  # Preserve the original failure, even if cleanup is denied.
        raise
