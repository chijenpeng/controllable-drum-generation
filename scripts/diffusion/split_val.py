#!/usr/bin/env python
"""Split the validation songs of a grid dir into `tune` / `holdout` (by song, seeded) and write the window indices.

    python scripts/diffusion/split_val.py --data-dir <val> --out val_song_split.json \\
        [--seed 0] [--subset eval_subset_1000.json]

Window indices are positions in ShardDataset(data_dir, "validation") order. All tuning (CFG gains, biases, K, arm
selection) uses `tune`; `holdout` is scored once with frozen configs. --subset: also count how many windows of an
existing comparison subset (json with "indices") fall in each side.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from drumgen.diffusion.data import ShardDataset
from drumgen.diffusion.eval_split import split_songs


def read_song_ids(data_dir: str, split: str) -> list[str]:
    out = []
    for p in sorted(Path(data_dir).glob("*.npz")):
        out += [r["song_id"] for r in map(json.loads, open(p.with_suffix(".jsonl"))) if r["split"] == split]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset", default=None)
    a = ap.parse_args()
    ids = read_song_ids(a.data_dir, a.split)
    assert len(ids) == len(ShardDataset(a.data_dir, a.split))
    sp = split_songs(ids, a.seed)
    res = {"seed": a.seed, "data_dir": a.data_dir, "n_windows": len(ids), **{k: v for k, v in sp.items()}}
    if a.subset:
        sub = json.load(open(a.subset))["indices"]
        hold = set(sp["holdout"]["windows"])
        res["eval_subset"] = {
            "path": a.subset,
            "n": len(sub),
            "n_in_holdout": sum(i in hold for i in sub),
            "n_in_tune": sum(i not in hold for i in sub),
        }
    json.dump(res, open(a.out, "w"))
    print({k: (len(v["songs"]), len(v["windows"])) for k, v in sp.items()}, res.get("eval_subset"))


if __name__ == "__main__":
    main()
