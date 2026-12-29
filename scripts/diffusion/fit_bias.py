#!/usr/bin/env python
"""Post-hoc count calibration pilot: per-articulation logit bias fitted on sampled counts (CPU).

The tune songs are split in two halves by song (seed 1): FIT and CHECK. For the chosen articulations the bias b_a (added
to the hit logit before sampling, diffusion/sample.py logit_bias) is updated n_iter times with b_a += damp * log(gold_a
/ generated_a), generated counts coming from balanced sampling on the FIT windows. Then F1 (mean over windows, micro)
and per-articulation precision / recall / counts are reported on the CHECK windows with and without the bias (same
seeds), plus the FIT windows.

    python scripts/diffusion/fit_bias.py --ckpt C --data-dir D --split-file S.json \\
        --arts tom1 tom2 tom3 tom4 --out bias.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from drumgen.data.drum_kit import ARTICULATIONS  # noqa: E402
from drumgen.diffusion import evaluation as me
from drumgen.diffusion.data import ShardDataset, to_device  # noqa: E402
from drumgen.diffusion.eval_split import load_split, split_songs, spread  # noqa: E402
from drumgen.diffusion.model import load_checkpoint  # noqa: E402
from drumgen.diffusion.sample import SampleConfig  # noqa: E402


def load(ds, idx, device):
    items = [ds[i] for i in idx]
    return to_device({k: torch.stack([it[k] for it in items]) for k in items[0]}, device)


def evaluate(model, w, sc, seeds, bs, shift):
    res = [
        me.summarize(
            me.run(model, w, SampleConfig(**{**sc, "seed": s}), bs, torch.device("cpu"), me.TOL, False, shift),
            w["acc"].shape[0],
        )
        for s in seeds
    ]
    keys = ("onset_f1_class", "onset_f1_micro", "onset_precision_class", "onset_recall_class", "hits_gen")
    out = {k: float(np.mean([r[k] for r in res])) for k in keys}
    out["per_articulation"] = {
        a: {
            k: float(np.mean([r["per_articulation"][a][k] or 0.0 for r in res]))
            for k in ("precision", "recall", "n_gen", "n_gold")
        }
        for a in res[0]["per_articulation"]
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--which", default="tune")
    ap.add_argument("--arts", nargs="+", default=["tom1", "tom2", "tom3", "tom4"])
    ap.add_argument("--n-fit", type=int, default=600)
    ap.add_argument("--n-check", type=int, default=600)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--damp", type=float, default=0.8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device("cpu")
    model, cfg = load_checkpoint(a.ckpt, dev)
    shift = cfg.get("grid_shift", 0.0)
    ds = ShardDataset(a.data_dir, "validation")
    sp = load_split(a.split_file, a.which)
    sids = []
    for p in sorted(Path(a.data_dir).glob("*.npz")):
        sids += [r["song_id"] for r in map(json.loads, open(p.with_suffix(".jsonl"))) if r["split"] == "validation"]
    tune = set(sp["windows"])
    half = split_songs([sids[i] for i in sorted(tune)], 1)  # tune windows in order -> two song halves
    order = sorted(tune)
    fit_idx = [order[i] for i in half["tune"]["windows"]]
    chk_idx = [order[i] for i in half["holdout"]["windows"]]
    fit_idx, chk_idx = spread(fit_idx, a.n_fit), spread(chk_idx, a.n_check)
    w_fit, w_chk = load(ds, fit_idx, dev), load(ds, chk_idx, dev)
    names = [x.name for x in ARTICULATIONS]
    tgt = [names.index(x) for x in a.arts]
    base = {**cfg["sample"], "sampler": "balanced", "steps": a.steps}
    gold = w_fit["hit"].sum((0, 1)).float().numpy()
    bias, hist = np.zeros(len(names)), []
    for it in range(a.iters):
        sc = {**base, "logit_bias": tuple(bias.tolist())}
        r = evaluate(model, w_fit, sc, a.seeds[:1], 32, shift)
        gen = np.array(
            [r["per_articulation"][n]["n_gen"] for n in names]
        )  # totals over the FIT windows (summarize sums counts)
        ratio = np.array([gold[j] / max(gen[j], 1.0) for j in tgt])
        hist.append(
            {
                "iter": it,
                "bias": {names[j]: float(bias[j]) for j in tgt},
                "gen_over_gold": {names[j]: float(1 / x) for j, x in zip(tgt, ratio)},
                "f1_fit": r["onset_f1_class"],
            }
        )
        print(hist[-1], flush=True)
        for j, x in zip(tgt, ratio):
            bias[j] += a.damp * float(np.log(x))
    res = {
        "arts": a.arts,
        "bias": {names[j]: float(bias[j]) for j in tgt},
        "history": hist,
        "n_fit": len(fit_idx),
        "n_check": len(chk_idx),
    }
    for tag, w in (("fit", w_fit), ("check", w_chk)):
        res[tag] = {
            "no_bias": evaluate(model, w, base, a.seeds, 32, shift),
            "bias": evaluate(model, w, {**base, "logit_bias": tuple(bias.tolist())}, a.seeds, 32, shift),
        }
        print(
            tag,
            {
                k: (
                    round(res[tag][k]["onset_f1_class"], 4),
                    round(res[tag][k]["onset_f1_micro"], 4),
                    round(res[tag][k]["hits_gen"], 1),
                )
                for k in ("no_bias", "bias")
            },
            flush=True,
        )
    json.dump(res, open(a.out, "w"), indent=1)
    json.dump({names[j]: float(bias[j]) for j in tgt}, open(str(a.out).replace(".json", "_bias.json"), "w"))


if __name__ == "__main__":
    main()
