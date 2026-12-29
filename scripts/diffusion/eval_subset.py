#!/usr/bin/env python
"""Score the masked model on the fixed subset of re-cut validation windows (scripts/data/recut_subset.py), with exactly
drumgen.diffusion.evaluation's scorer / sampler settings, so it compares with an autoregressive evaluation on identical
windows.

    python scripts/diffusion/eval_subset.py --ckpt outputs/masked_v0_real/best.pt \
        --data-dir data/recut_v0/grid_centred_mmap/val --subset data/recut_v0/val/eval_subset_1000.json \
        --samplers one_pass --ks 1 --out outputs/masked_v0_real/eval_subset

Imports score / summarize / TOL from scripts/diffusion/eval.py (not modified): the only difference to
``scripts/diffusion/eval.py`` is that the windows are ``ShardDataset`` items at the subset's indices instead of the
first ``--n``. The swap test is not run. Writes ``<out>/<sampler>_K<K>_rows.jsonl`` (one line per window, with its
index) and ``<out>/summary.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from drumgen.diffusion import evaluation as masked_eval
from drumgen.diffusion.data import ShardDataset, to_device  # noqa: E402
from drumgen.diffusion.model import load_checkpoint  # noqa: E402
from drumgen.diffusion.sample import SAMPLERS, SampleConfig, sample  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--subset", required=True, help="eval_subset_1000.json")
    ap.add_argument("--limit", type=int, default=None, help="first N subset windows only (tests)")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--samplers", nargs="+", choices=SAMPLERS, default=list(SAMPLERS))
    ap.add_argument("--hit-rule", choices=("sample", "threshold"), default=None)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model, cfg = load_checkpoint(args.ckpt, device)
    ds = ShardDataset(args.data_dir, args.split)
    spec = json.loads(Path(args.subset).read_text())
    wins = spec["windows"][: args.limit] if args.limit else spec["windows"]
    assert len(ds) == spec["n_total"], f"{len(ds)} windows in {args.data_dir} vs subset of {spec['n_total']}"
    items = [ds[w["index"]] for w in wins]
    w = to_device({k: torch.stack([it[k] for it in items]) for k in items[0]}, device)
    n = len(wins)
    shift = cfg.get("grid_shift", 0.0)
    base = {**cfg["sample"], "seed": args.seed}
    if args.hit_rule:
        base["hit_rule"] = args.hit_rule
    if args.guidance is not None:
        base["guidance_scale"] = args.guidance
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for sampler in args.samplers:
        for K in args.ks:
            if (sampler == "one_pass") != (K == 1):
                continue
            sc = SampleConfig(**{**base, "sampler": sampler, "steps": K})
            rows, secs = [], 0.0
            for lo in range(0, n, args.batch_size):
                sl = slice(lo, min(n, lo + args.batch_size))
                gold = {k: v[sl] for k, v in w.items()}
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                gen = sample(model, gold, sc)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                secs += time.time() - t0
                rows += [masked_eval.score(gen, i, gold, masked_eval.TOL, shift) for i in range(sl.stop - sl.start)]
            s = masked_eval.summarize({"rows": rows, "swap_rows": [], "time": secs}, n)
            results[f"{sampler}_K{K}"] = s
            with open(out / f"{sampler}_K{K}_rows.jsonl", "w") as f:
                for wi, r in zip(wins, rows):
                    f.write(
                        json.dumps(
                            {
                                "index": wi["index"],
                                "song_id": wi["song_id"],
                                "start_s": wi["start_s"],
                                **{k: v for k, v in r.items()},
                            },
                            default=lambda o: o.item(),
                        )
                        + "\n"
                    )
            print(
                f"{sampler:10s} K={K}  F1 {s['onset_f1_class']:.3f} (P {s['onset_precision_class']:.3f} "
                f"R {s['onset_recall_class']:.3f})  hits/window {s['hits_gen']:.1f} vs gold {s['hits_gold']:.1f}  "
                f"{s['latency_ms_per_window']:.0f} ms/window",
                flush=True,
            )
    (out / "summary.json").write_text(
        json.dumps(
            {"args": vars(args), "n": n, "n_songs": len({x["song_id"] for x in wins}), "results": results},
            indent=2,
            default=lambda o: o.item(),
        )
    )
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
