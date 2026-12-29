#!/usr/bin/env python
"""Fixed evaluation subset of the re-cut validation windows, shared by the AR and the masked evaluation.

    python scripts/data/recut_subset.py --ar-jsonl data/recut_v0/val/validation_align06.jsonl \
        --grid-dir data/recut_v0/grid_centred_mmap/val --n 1000 --seed 0 \
        --out data/recut_v0/val/eval_subset_1000.json

First checks that the AR file (``validation_align06.jsonl``) and the masked grid shards' sidecar (``*.jsonl``) list the
same windows in the same order (song_id, start, end, and drum-event count), because both evaluations address a window by
that single index. Then draws ``--n`` indices uniformly without replacement (``numpy.random.default_rng(seed)``),
sorted. With ``--song-ids FILE`` (one md5 per line) only the windows of those songs are drawn from: the strict test
subset is ``--song-ids configs/data/splits/test600_strict.txt`` on the test files. CPU only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_sidecar(grid_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(Path(grid_dir).glob("*.jsonl")):
        rows += [json.loads(line) for line in open(p) if line.strip()]
    return rows


def check_alignment(ar_rows: list[dict], side: list[dict]) -> dict:
    """Index-by-index comparison; returns a summary dict (``ok`` False with the first mismatches listed)."""
    bad = []
    if len(ar_rows) != len(side):
        return {"ok": False, "n_ar": len(ar_rows), "n_grid": len(side), "mismatches": []}
    for i, (a, s) in enumerate(zip(ar_rows, side)):
        same = (
            a["song_id"] == s["song_id"]
            and abs(a["start"] - s["start_s"]) < 1e-3
            and abs(a["end"] - s["end_s"]) < 1e-3
            and len(a["drums"]) // 3 == s["n_drum_events_ar"]
        )
        if not same:
            bad.append(
                {
                    "index": i,
                    "ar": [a["song_id"], a["start"], a["end"], len(a["drums"]) // 3],
                    "grid": [s["song_id"], s["start_s"], s["end_s"], s["n_drum_events_ar"]],
                }
            )
    return {"ok": not bad, "n_ar": len(ar_rows), "n_grid": len(side), "n_mismatch": len(bad), "mismatches": bad[:5]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ar-jsonl", required=True)
    ap.add_argument("--grid-dir", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--song-ids", default=None, help="draw only from the songs listed in this file (one md5 per line)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ar = [json.loads(line) for line in open(args.ar_jsonl) if line.strip()]
    side = read_sidecar(Path(args.grid_dir))
    chk = check_alignment(ar, side)
    print("alignment:", json.dumps(chk))
    if not chk["ok"]:
        raise SystemExit("AR jsonl and grid sidecar are not index-aligned")
    pool = list(range(len(ar)))
    if args.song_ids:
        songs = set(Path(args.song_ids).read_text(encoding="ascii").split())
        pool = [i for i in pool if ar[i]["song_id"] in songs]
    idx = sorted(
        pool[j] for j in np.random.default_rng(args.seed).choice(len(pool), size=args.n, replace=False).tolist()
    )
    windows = [
        {"index": i, "song_id": side[i]["song_id"], "bar_index": side[i]["bar_index"], "start_s": side[i]["start_s"]}
        for i in idx
    ]
    n_songs = len({w["song_id"] for w in windows})
    out = {
        "seed": args.seed,
        "n": len(idx),
        "n_total": len(ar),
        "n_songs": n_songs,
        "n_songs_total": len({s["song_id"] for s in side}),
        "ar_jsonl": str(Path(args.ar_jsonl).resolve()),
        "grid_dir": str(Path(args.grid_dir).resolve()),
        "alignment_checked": True,
        "indices": idx,
        "windows": windows,
    }
    Path(args.out).write_text(json.dumps(out) + "\n")
    print(f"wrote {args.out}: {len(idx)} windows of {len(ar)}, {n_songs} songs (of {out['n_songs_total']})")


if __name__ == "__main__":
    main()
