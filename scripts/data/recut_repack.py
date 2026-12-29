#!/usr/bin/env python
"""Repack the grid shards of ``recut_build.py`` into uncompressed ``{split}_{idx:04d}.npz`` + ``.jsonl`` shards of
~``--shard-size`` windows (memory-mappable by the masked model's loader), optionally leaving out low-alignment songs.
Reads and writes whole shards one at a time; never deletes.

    python scripts/data/recut_repack.py --src <out>/grid_centred --dst <out>/grid_centred_mmap \\
        --split train --shard-size 8000

With ``--songs-recut <out>/songs_recut.jsonl --min-align 0.6`` the windows of songs whose ``align_score`` is below the
threshold are left out (songs without a score, i.e. fewer than 50 drum hits, are kept);
``scripts/data/recut_filter_ar.py`` applies the same rule to the AR jsonl, so both models train on the same songs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from drumgen.data.recut import low_align_songs, write_shard


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--shard-size", type=int, default=8000)
    ap.add_argument("--songs-recut", default=None, help="songs_recut.jsonl (align_score per song) for --min-align")
    ap.add_argument(
        "--min-align", type=float, default=None, help="drop the windows of songs with align_score below this"
    )
    a = ap.parse_args()
    buf: list[dict] = []
    rows: list[dict] = []
    idx = n_total = n_dropped = 0
    drop = low_align_songs(a.songs_recut, a.min_align) if a.min_align is not None else set()

    def flush() -> None:
        nonlocal buf, rows, idx
        if rows:
            arrays = {k: np.concatenate([b[k] for b in buf]) for k in buf[0]}
            write_shard(Path(a.dst), a.split, idx, arrays, rows)
            idx += 1
            buf, rows = [], []

    # recut_build.py names its shards {split}_NNNN; shard_NNNNN is the naming of earlier builds
    sources = sorted(Path(a.src).glob(f"{a.split}_*.npz")) or sorted(Path(a.src).glob("shard_*.npz"))
    if not sources:
        raise SystemExit(f"no grid shards ({a.split}_*.npz) in {a.src}")
    if Path(a.src).resolve() == Path(a.dst).resolve():
        raise SystemExit("--dst must differ from --src")
    for npz in sources:
        d = np.load(npz)
        arrays = {k: d[k] for k in d.files}
        side = [json.loads(line) for line in open(npz.with_suffix(".jsonl"))]
        assert len(side) == len(arrays["hit"]), npz
        n_total += len(side)
        if drop:
            keep = np.array([r["song_id"] not in drop for r in side])
            n_dropped += int((~keep).sum())
            arrays, side = {k: v[keep] for k, v in arrays.items()}, [r for r, k in zip(side, keep) if k]
            if not side:
                continue
        buf.append(arrays)
        rows += side
        if len(rows) >= a.shard_size:
            flush()
    flush()
    print(
        f"{n_total} windows read, {n_dropped} dropped (low align, {len(drop)} songs), "
        f"{n_total - n_dropped} written -> {idx} shards in {a.dst}"
    )


if __name__ == "__main__":
    main()
