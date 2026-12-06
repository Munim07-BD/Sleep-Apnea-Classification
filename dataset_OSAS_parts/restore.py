"""Rebuild dataset_OSAS.pickle from the gzip parts in this folder.

GitHub rejects files over 100 MB, so the 3.28 GB pickle is stored gzip-compressed and split
into 95 MiB parts. Run from anywhere:

    python dataset_OSAS_parts/restore.py

The pickle is written to the repository root (where the scripts expect it) and checked
against its SHA-256. Load it only with scripts/safe_pickle.py, never plain pickle.load.
"""
import gzip
import hashlib
import shutil
import sys
from pathlib import Path

SHA256 = "dbfac3e44ab7dcc0b05e68657b7dd90b21b8c47e8a23a8378bc10de9b81a343d"
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "dataset_OSAS.pickle"


class _Joined:
    """Read-only file object that reads the parts one after another."""

    def __init__(self, paths):
        self._paths = list(paths)
        self._f = None

    def read(self, n=-1):
        chunks = []
        while n != 0:
            if self._f is None:
                if not self._paths:
                    break
                self._f = open(self._paths.pop(0), "rb")
            data = self._f.read(n)
            if not data:
                self._f.close()
                self._f = None
                continue
            chunks.append(data)
            if n > 0:
                n -= len(data)
        return b"".join(chunks)


def main():
    parts = sorted(HERE.glob("dataset_OSAS.pickle.gz.part*"))
    if not parts:
        sys.exit("No parts found next to restore.py")
    if OUT.exists():
        sys.exit(f"{OUT} already exists; delete it first to rebuild")
    tmp = OUT.with_suffix(".pickle.tmp")
    h = hashlib.sha256()
    with gzip.GzipFile(fileobj=_Joined(parts)) as src, open(tmp, "wb") as dst:
        while chunk := src.read(16 * 1024 * 1024):
            h.update(chunk)
            dst.write(chunk)
    if h.hexdigest() != SHA256:
        tmp.unlink()
        sys.exit("SHA-256 mismatch: parts are incomplete or corrupted")
    shutil.move(tmp, OUT)
    print(f"Restored {OUT} ({OUT.stat().st_size:,} bytes), checksum OK")


if __name__ == "__main__":
    main()
