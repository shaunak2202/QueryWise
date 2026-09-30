"""Download and unpack the BIRD dev set from the official BIRD host.

Usage:
    python scripts/download_bird.py            # dev set (~346 MB zipped, ~1.4 GB unpacked)

The URL was taken from https://bird-bench.github.io/ (checked 2026-09-25). The archive's
SHA-256 is pinned so a silently changed upstream file fails loudly instead of changing results.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "dev": {
        "url": "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip",
        "sha256": "cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630",
        "dirname": "dev_20240627",
        "inner_zip": "dev_databases.zip",
    },
}

# The train archive is 8.9 GB, almost all of it train_databases.zip. Few-shot retrieval only needs
# the questions and gold SQL, so we read just those members over HTTP range requests.
TRAIN = {
    "url": "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip",
    "dirname": "train",
    # SHA-256 of each extracted member of train/ in the archive, recorded on 2026-09-29.
    "members": {
        "train.json": "abf17d3def22f56f41b3e139b94bba3fa4a986280abcbf6df2d7f30150695520",
        "train_gold.sql": "cd9f23d62f64c8a3156e918dae7649d8189d90c08121db9e1d7081bcafaab0ed",
        "train_tables.json": "85300c745b263db88a5e0cdf083e8b2427d90272e954bc8c5f92aa1dc66c836b",
    },
}


class HttpRangeFile:
    """Minimal seekable, read-only file over HTTP range requests (enough for ``zipfile``)."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.pos = 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as resp:
            self.size = int(resp.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self.pos, 2: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def download_train_questions(out_dir: Path) -> int:
    target = out_dir / TRAIN["dirname"]
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(HttpRangeFile(TRAIN["url"])) as zf:  # type: ignore[arg-type]
        for name, expected in TRAIN["members"].items():
            member = f"train/{name}"
            dest = target / name
            with zf.open(member) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
            digest = sha256_of(dest)
            if digest != expected:
                print(f"SHA-256 mismatch for {member}: {digest} != {expected}", file=sys.stderr)
                return 1
            print(f"{member} -> {dest} (SHA-256 verified)")
    return 0


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.rename(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=[*sorted(DATASETS), "train-questions"], default="dev")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "bird")
    args = parser.parse_args()

    if args.split == "train-questions":
        return download_train_questions(args.out_dir)
    spec = DATASETS[args.split]
    archive = args.raw_dir / Path(spec["url"]).name
    if not archive.exists():
        download(spec["url"], archive)

    digest = sha256_of(archive)
    if digest != spec["sha256"]:
        print(f"SHA-256 mismatch for {archive}: {digest} != {spec['sha256']}", file=sys.stderr)
        return 1

    target = args.out_dir / spec["dirname"]
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(args.out_dir)
    inner = target / spec["inner_zip"]
    if inner.exists():
        with zipfile.ZipFile(inner) as zf:
            zf.extractall(target)
        inner.unlink()
    for junk in args.out_dir.rglob("__MACOSX"):
        shutil.rmtree(junk, ignore_errors=True)

    print(f"BIRD {args.split} ready at {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
