"""Paired comparison of two evaluated runs on the same test segments.

Rows of two ``metrics.json`` files (from ``evaluate.py``) are paired by
``(song_id, start)``; for each metric the mean difference A - B is reported
with a 95 % confidence interval from resampling songs.

Usage:
    python scripts/eval/compare_runs.py outputs/eval_a/metrics.json outputs/eval_b/metrics.json --names kit4 kit1
"""

from __future__ import annotations

import argparse
import json

from drumgen.eval.metrics import paired_song_bootstrap

METRICS = [
    "onset_f1_class",
    "onset_f1_class_macro",
    "onset_f1",
    "onset_precision",
    "onset_recall",
    "f1_kick",
    "f1_snare",
    "f1_hh_closed",
    "density_ratio",
    "class_jsd",
    "groove_sim",
    "layer_acc",
]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    args = ap.parse_args(argv)
    with open(args.a) as fa, open(args.b) as fb:
        rows_a, rows_b = json.load(fa)["rows"], json.load(fb)["rows"]
    ra = {(r["song_id"], r["start"]): r for r in rows_a}
    rb = {(r["song_id"], r["start"]): r for r in rows_b}
    keys = sorted(set(ra) & set(rb))
    print(f"{args.names[0]} - {args.names[1]}: {len(keys)} paired segments from {len({k[0] for k in keys})} songs")
    for m in METRICS:
        diffs = [
            (k[0], ra[k][m] - rb[k][m])
            for k in keys
            if m in ra[k] and m in rb[k] and ra[k][m] == ra[k][m] and rb[k][m] == rb[k][m]
        ]
        if diffs:
            mean, lo, hi = paired_song_bootstrap(diffs)
            flag = " *" if lo > 0 or hi < 0 else ""
            print(f"  {m:20s} {mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]{flag}")


if __name__ == "__main__":
    main()
