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
    parser.add_argument("--split", choices=sorted(DATASETS), default="dev")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "bird")
    args = parser.parse_args()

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
