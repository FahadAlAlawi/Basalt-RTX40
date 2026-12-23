"""Windows temp cleanup retry for the converter test process.

On Windows `TemporaryDirectory.cleanup()` can hit a transient WinError 145 (`directory is not empty`) or 32
(`in use`) right after the last file is removed, when a just-closed handle or an antivirus scan has not released
the directory entry yet. Retry a few times before letting the error surface; POSIX is unaffected.
"""
import tempfile
import time

_orig_cleanup = tempfile.TemporaryDirectory.cleanup


def _cleanup(self):
    for attempt in range(10):
        try:
            return _orig_cleanup(self)
        except OSError as e:
            if getattr(e, "winerror", None) not in (32, 145) or attempt == 9:
                raise
            time.sleep(0.05 * (attempt + 1))


tempfile.TemporaryDirectory.cleanup = _cleanup
