#!/usr/bin/env python
"""Song-level paired bootstrap of the F1 difference between two ``scripts/diffusion/eval.py --dump-rows`` files
evaluated
on the SAME windows (same --windows-from SPLIT:WHICH[:N], same seeds).

    python scripts/diffusion/pair_stats.py --a rowsA.npz --b rowsB.npz --data-dir <val> \\
        --windows-from SPLIT.json:holdout[:N] --out stats.json

Per window the rows of all seeds are averaged first (f1 averaged; tp, n_gen, n_ref averaged); then the songs are
resampled with replacement (10,000 x, seed 0; the same resample for A and B), reporting mean F1 and micro F1 of A, B and
B - A with 95% CIs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from drumgen.diffusion.eval_split import load_split, spread

N_BOOT = 10_000


def pooled(path: str, prefix: str) -> np.ndarray:
    z = np.load(path)
    keys = [k for k in z.files if k.startswith(prefix)]
    assert keys, (path, z.files)
    return np.mean([z[k] for k in keys], 0), len(keys)


def f1s(r: np.ndarray) -> tuple[float, float]:
    return float(r[:, 0].mean()), float(2 * r[:, 1].sum() / (r[:, 2].sum() + r[:, 3].sum()))


def song_boot(a: np.ndarray, b: np.ndarray, songs: np.ndarray) -> dict:
    uniq = np.unique(songs)
    members = [np.nonzero(songs == s)[0] for s in uniq]
    rng = np.random.default_rng(0)
    out = {k: [] for k in ("a_mean", "b_mean", "d_mean", "a_micro", "b_micro", "d_micro")}
    for _ in range(N_BOOT):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        (am, ai), (bm, bi) = f1s(a[idx]), f1s(b[idx])
        for k, v in zip(out, (am, bm, bm - am, ai, bi, bi - ai)):
            out[k].append(v)
    pt = {"a_mean": f1s(a)[0], "b_mean": f1s(b)[0], "a_micro": f1s(a)[1], "b_micro": f1s(b)[1]}
    pt["d_mean"], pt["d_micro"] = pt["b_mean"] - pt["a_mean"], pt["b_micro"] - pt["a_micro"]
    return {k: {"point": pt[k], "ci95": [float(x) for x in np.percentile(v, [2.5, 97.5])]} for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--prefix-a", default="balanced_K4")
    ap.add_argument("--prefix-b", default="balanced_K4")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--windows-from", default=None, metavar="SPLIT.json:WHICH[:N]")
    ap.add_argument(
        "--subset-file",
        default=None,
        help="eval_subset_1000.json (alternative to --windows-from; use with --split test)",
    )
    ap.add_argument("--split", default="validation", help="split name inside the shards' jsonl (default validation)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.subset_file:
        spec = json.load(open(a.subset_file))
        idx = [w["index"] for w in spec["windows"]]
    else:
        path, which, *cap = a.windows_from.split(":")
        idx = spread(load_split(path, which)["windows"], int(cap[0]) if cap else None)
    sids = []
    for p in sorted(Path(a.data_dir).glob("*.npz")):
        sids += [r["song_id"] for r in map(json.loads, open(p.with_suffix(".jsonl"))) if r["split"] == a.split]
    songs = np.array([sids[i] for i in idx])
    (ra, na), (rb, nb) = pooled(a.a, a.prefix_a), pooled(a.b, a.prefix_b)
    assert len(ra) == len(rb) == len(idx), (len(ra), len(rb), len(idx))
    res = {"n_windows": len(idx), "n_songs": len(set(songs)), "seeds_a": na, "seeds_b": nb, **song_boot(ra, rb, songs)}
    print(
        json.dumps(
            {k: (round(v["point"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in res.items() if isinstance(v, dict)}
        )
    )
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
