"""Download the released checkpoints, verify their sha256 and unpack them (see checkpoints/README.md).

    python scripts/download_checkpoints.py                        # every released checkpoint into checkpoints/<name>/
    python scripts/download_checkpoints.py --only amt_tag         # one of them (repeatable)
    python scripts/download_checkpoints.py --from-dir <folder>    # archives already on disk, same sha256 check

The archives are assets of one GitHub release of this repository, fetched over plain HTTPS. Each archive holds one
top-level folder ``<name>/``, so the files end up in ``checkpoints/<name>/``.

While the repository is private, plain HTTPS downloads are refused: fetch the archives with the GitHub CLI
(``gh release download checkpoints-v1 -R chijenpeng/controllable-drum-generation -D <dir>``) and use ``--from-dir``.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB_OWNER = "chijenpeng"
RELEASE_TAG = "checkpoints-v1"
REPOSITORY = f"{GITHUB_OWNER}/controllable-drum-generation"
BASE_URL = f"https://github.com/{REPOSITORY}/releases/download/{RELEASE_TAG}"
PRIVATE_HINT = (
    f"If the repository is private, download with `gh release download {RELEASE_TAG} -R {REPOSITORY} -D <dir>` "
    "and pass --from-dir <dir>."
)

# name -> (size in bytes, sha256) of the release asset <name>.tar.gz
CHECKPOINTS = {
    "midillm": (106276166, "ff55aa0917eae111da986b820527a160e655ea6a409c3f00db14c1bc3e932d9c"),
    "masked_diffusion": (76596809, "c4bef61d313b93f33766cd1d0542783db21f1c6cb269632ac91f4145e9276568"),
    "amt_tag": (53924736, "a872494453382db53fce4514fb9b35ce6f30c089522e7fe85c8ddb048b8c3d4b"),
    "amt_tag_earlier": (53893248, "b82e3a4d30f9f401ad7cc80e631f01b0350ae3b63a5f52d01a7cd46eda4d6fc9"),
    "amt_clamp": (77236452, "31ab80326ff847526a763dd1eaa7462e11c90c6e43c8ab1bc2d7acdeddc55855"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, path: Path) -> None:
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(url) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)
    partial.replace(path)


def extract(archive: Path, name: str, out: Path) -> None:
    """Unpack ``archive`` into ``out``; every member must be inside ``name/``."""
    with tarfile.open(archive) as tf:
        outside = [m.name for m in tf.getmembers() if m.name != name and not m.name.startswith(f"{name}/")]
        if outside:
            raise SystemExit(f"{archive}: members outside {name}/: {outside[:3]}")
        tf.extractall(out, filter="data")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--only",
        choices=list(CHECKPOINTS),
        action="append",
        help="only these checkpoints (repeatable)",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--from-dir", type=Path, help="read <name>.tar.gz from this folder instead of downloading")
    args = ap.parse_args(argv)

    failed = False
    for name in args.only or CHECKPOINTS:
        size, want = CHECKPOINTS[name]
        args.out.mkdir(parents=True, exist_ok=True)
        if args.from_dir:
            path = args.from_dir / f"{name}.tar.gz"
            if not path.is_file():
                print(f"BAD {path}: not found")
                failed = True
                continue
        else:
            path = args.out / f"{name}.tar.gz"
            if not (path.is_file() and sha256(path) == want):
                print(f"downloading {path.name} ({size / 1e6:.0f} MB)", flush=True)
                try:
                    fetch(f"{BASE_URL}/{path.name}", path)
                except urllib.error.URLError as e:
                    raise SystemExit(f"could not download {BASE_URL}/{path.name}: {e}\n{PRIVATE_HINT}") from e
        got = sha256(path)
        if got != want:
            print(f"BAD {path.name} sha256 {got}, expected {want}")
            failed = True
            continue
        extract(path, name, args.out)
        print(f"ok  {path.name} -> {args.out / name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
