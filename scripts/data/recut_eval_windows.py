"""Cut the 1,000 validation windows that the AMT-Tag run on the re-cut data evaluates on (CPU, standard library only).

The MIDI-LLM run on the re-cut data evaluates on the limit_eval 1000 windows that LazySegments.spread picks: rows
(2i+1)*n//2000 of validation_align06.jsonl, in order (n = 4,548 -> 225 songs). The AMT-Tag config takes the first
limit_eval rows instead (limit_eval_mode: head), so configs/amt/amt_tag_recut.yaml reads this pre-cut file and evaluates
the same windows. tests/amt/test_11_recut.py (b) checks the file.

Usage (from the repository root), after building data/recut_v0 as in data/README.md:
    python scripts/data/recut_eval_windows.py data/recut_v0
writes data/recut_v0/amt_tag_eval/validation_align06.jsonl
(sha256 846c41a191e9b9a9e94c831ee3c9e173726526b35f3df01640666a1ccc33f679 for the data of the report).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

N = 1000
SHA256_RELEASE = "846c41a191e9b9a9e94c831ee3c9e173726526b35f3df01640666a1ccc33f679"


def main() -> None:
    ap = argparse.ArgumentParser(description="Cut the 1,000 validation windows of the AMT-Tag run on the re-cut data.")
    ap.add_argument("recut_dir", type=Path, help="the re-cut data folder, data/recut_v0 (holds val/)")
    ap.add_argument("--out", type=Path, help="default: <recut_dir>/amt_tag_eval/validation_align06.jsonl")
    args = ap.parse_args()
    src = args.recut_dir / "val" / "validation_align06.jsonl"
    out = args.out or args.recut_dir / "amt_tag_eval" / "validation_align06.jsonl"
    lines = src.read_bytes().splitlines(keepends=True)
    total = len(lines)
    rows = [(2 * i + 1) * total // (2 * N) for i in range(N)]
    data = b"".join(lines[r] for r in rows)
    if out.exists() and out.read_bytes() != data:
        raise SystemExit(f"{out} already exists with other content; move it away first")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    songs = {json.loads(lines[r])["song_id"] for r in rows}
    digest = hashlib.sha256(data).hexdigest()
    note = (
        "same as the report's cut"
        if digest == SHA256_RELEASE
        else "differs from the report's cut (other data version?)"
    )
    print(f"{out}: {N} of {total} rows, {len(songs)} songs, sha256 {digest} ({note})")


if __name__ == "__main__":
    main()
