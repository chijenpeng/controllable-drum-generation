"""Evaluate the masked model on a split: 4 samplers, class-matched onset F1, per-articulation P/R, density, latency,
and the accompaniment-swap test.

    python scripts/diffusion/eval.py --ckpt outputs/masked_v0/best.pt --data-dir data/grid --split validation \
        --n 256 --ks 1 8 --out outputs/masked_v0/eval.json

one_pass is K = 1 only; random / confidence / balanced run at every K > 1 (at K = 1 they reveal everything at once, i.e.
they are one_pass). Scores use metrics.evaluate_pair on AMT kit events (class-matched onset F1, tolerance 50 ms), the
format scripts/eval/evaluate.py scores. Swap test: same tags, tempo, step times, sampler and seed, with the window's acc
replaced by another window's (index + n/2); reported as the change in F1 vs the window's own gold.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from drumgen.data.drum_kit import ARTICULATIONS
from drumgen.diffusion.data import A, ShardDataset, to_device
from drumgen.diffusion.decoded import decoded_stats
from drumgen.diffusion.decoded import pool as pool_decoded
from drumgen.diffusion.eval_split import load_split, spread
from drumgen.diffusion.export import grid_notes, grid_to_events
from drumgen.diffusion.model import load_checkpoint
from drumgen.diffusion.sample import ROUNDINGS, SAMPLERS, SampleConfig, parse_field_guidance, sample
from drumgen.eval.metrics import _match, evaluate_pair

TOL = 0.05


def art_times(hit, vel, off, step_s, shift: float) -> list[np.ndarray]:
    by = [[] for _ in range(A)]
    for t, a, _ in grid_notes(hit, vel, off, step_s, shift):
        by[a].append(t)
    return [np.array(x) for x in by]


def score(gen: dict, i: int, w: dict, tol: float, shift: float, decoded: bool = False) -> dict:
    """One window: evaluator metrics plus per-articulation (tp, n_gen, n_ref) counts (and decoded_stats sums if
    ``decoded``)."""
    g = [gen[k][i].cpu().numpy() for k in ("hit", "vel", "off")]
    r = [w[k][i].cpu().numpy() for k in ("hit", "vel", "off")]
    step_s = w["step_s"][i].cpu().numpy()
    dur = float(step_s[-1] - step_s[0])
    m = evaluate_pair(
        grid_to_events(*g, step_s, shift),
        grid_to_events(*r, step_s, shift),
        bpm=60.0 / float(w["beat_s"][i, 0]),
        time_signature="4/4",
        duration_s=dur,
        tol=tol,
        kit=True,
    )
    tg, tr = art_times(*g, step_s, shift), art_times(*r, step_s, shift)
    m["art_counts"] = [(_match(a, b, tol), len(a), len(b)) for a, b in zip(tg, tr)]
    if decoded:
        m["decoded"] = decoded_stats(*g, *r, step_s, shift, tol)
    return m


def run(
    model, w, sc: SampleConfig, bs: int, device, tol: float, acc_swap: bool, shift: float, decoded: bool = False
) -> dict:
    n = w["acc"].shape[0]
    res = {"rows": [], "swap_rows": [], "time": 0.0}
    perm = (torch.arange(n) + n // 2) % n
    for lo in range(0, n, bs):
        sl = slice(lo, min(n, lo + bs))
        gold = {k: v[sl] for k, v in w.items()}
        batch = gold
        for tag in ("own", "swap"):
            if tag == "swap":
                if not acc_swap:
                    continue
                batch = {**gold, "acc": w["acc"][perm[sl]]}
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            gen = sample(model, batch, sc)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if tag == "own":
                res["time"] += time.time() - t0
            res["rows" if tag == "own" else "swap_rows"] += [
                score(gen, i, gold, tol, shift, decoded) for i in range(sl.stop - sl.start)
            ]
    return res


def summarize(res: dict, n: int) -> dict:
    rows, key = res["rows"], "onset_f1_class"
    out = {
        "onset_f1_class": float(np.mean([r[key] for r in rows])),
        "onset_precision_class": float(np.mean([r["onset_precision_class"] for r in rows])),
        "onset_recall_class": float(np.mean([r["onset_recall_class"] for r in rows])),
        "onset_f1_class_macro": float(np.mean([r["onset_f1_class_macro"] for r in rows])),
        "hits_gen": float(np.mean([r["n_gen"] for r in rows])),
        "hits_gold": float(np.mean([r["n_ref"] for r in rows])),
        "latency_ms_per_window": 1000 * res["time"] / n,
    }
    tot = np.array(
        [[r["n_gen"], r["n_ref"], round(r["onset_precision_class"] * r["n_gen"]) if r["n_gen"] else 0] for r in rows]
    ).sum(0)
    out["onset_f1_micro"] = float(2 * tot[2] / max(1, tot[0] + tot[1]))
    c = np.array([r["art_counts"] for r in rows]).sum(0)  # [A, 3] tp, n_gen, n_ref
    out["per_articulation"] = {
        a.name: {
            "precision": float(c[i, 0] / c[i, 1]) if c[i, 1] else None,
            "recall": float(c[i, 0] / c[i, 2]) if c[i, 2] else None,
            "n_gen": int(c[i, 1]),
            "n_gold": int(c[i, 2]),
        }
        for i, a in enumerate(ARTICULATIONS)
    }
    if "decoded" in rows[0]:
        out["decoded"] = pool_decoded([r["decoded"] for r in rows])
    if res["swap_rows"]:
        d = np.array([s[key] - r[key] for s, r in zip(res["swap_rows"], rows)])
        out["swap"] = {
            "f1_own_acc": out["onset_f1_class"],
            "f1_swapped_acc": float(np.mean([s[key] for s in res["swap_rows"]])),
            "delta_f1_mean": float(d.mean()),
            "delta_f1_sem": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
        }
    return out


def window_rows(rows: list[dict]) -> np.ndarray:
    """[n, 6] per window: class-matched F1, tp, n_gen, n_ref, precision, recall (tp = precision * n_gen, exact)."""
    return np.array(
        [
            [
                r["onset_f1_class"],
                round(r["onset_precision_class"] * r["n_gen"]) if r["n_gen"] else 0,
                r["n_gen"],
                r["n_ref"],
                r["onset_precision_class"],
                r["onset_recall_class"],
            ]
            for r in rows
        ],
        dtype=np.float64,
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--n", type=int, default=256, help="first n windows of the split")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--samplers", nargs="+", choices=SAMPLERS, default=list(SAMPLERS))
    ap.add_argument("--hit-rule", choices=("sample", "threshold"), default=None)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-swap", action="store_true")
    ap.add_argument(
        "--decoded",
        action="store_true",
        help="also report decoded-output metrics (diffusion/decoded.py): "
        "velocity accuracy and mean |timing error| on F1-matched hits, same-cell velocity/offset accuracy",
    )
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--dump-rows",
        default=None,
        help="npz path: per-window [f1, tp, n_gen, n_ref, precision, recall] for every arm (key '<sampler>_K<K>'), "
        "for window-level bootstrap CIs (scripts/diffusion/pair_stats.py)",
    )
    ap.add_argument(
        "--seeds", type=int, nargs="+", default=None, help="several seeds: every arm is run per seed (overrides --seed)"
    )
    ap.add_argument(
        "--windows-from",
        default=None,
        metavar="SPLIT.json:WHICH[:N]",
        help="evaluate the windows of val_song_split.json[WHICH] (tune | holdout), "
        "at most N spread evenly (default all); --n is ignored",
    )
    ap.add_argument(
        "--subset-file",
        default=None,
        metavar="eval_subset_1000.json",
        help="evaluate exactly the windows listed in this subset file "
        "(key 'windows': [{index, song_id, ...}] or 'indices'), "
        "e.g. recut_data/v0/test/eval_subset_1000.json with --split test; --n / --windows-from are ignored",
    )
    ap.add_argument(
        "--field-guidance",
        default=None,
        help="e.g. crashes=2,fills=2 (g in l + g*(l - l_NULL), see diffusion/sample.py)",
    )
    ap.add_argument("--quota-rounding", choices=ROUNDINGS, default=None)
    ap.add_argument(
        "--remask-n",
        type=int,
        default=0,
        help="remask head: committed cells re-masked per window and round (diffusion/sample.py)",
    )
    ap.add_argument(
        "--no-self-cond", action="store_true", help="do not feed the previous prediction to a self-conditioned model"
    )
    ap.add_argument("--logit-bias", default=None, help="json file: {articulation name: bias} or a list of 22 floats")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cuda" and os.environ.get(
        "MASKED_MEM_CAP_GB"
    ):  # shared GPU: this process cannot allocate more than the cap
        torch.cuda.set_per_process_memory_fraction(
            float(os.environ["MASKED_MEM_CAP_GB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
    model, cfg = load_checkpoint(args.ckpt, device)
    ds = ShardDataset(args.data_dir, args.split)
    if args.subset_file:
        spec = json.load(open(args.subset_file))
        assert len(ds) == spec.get("n_total", len(ds)), (
            f"{len(ds)} windows in {args.data_dir} vs subset of {spec['n_total']}"
        )
        idx = [w["index"] for w in spec["windows"]] if "windows" in spec else list(spec["indices"])
    elif args.windows_from:
        path, which, *cap = args.windows_from.split(":")
        idx = spread(load_split(path, which)["windows"], int(cap[0]) if cap else None)
    else:
        idx = list(range(min(args.n, len(ds))))
    n = len(idx)
    items = [ds[i] for i in idx]
    w = to_device({k: torch.stack([it[k] for it in items]) for k in items[0]}, device)
    base = {**cfg["sample"], "seed": args.seed}
    if args.hit_rule:
        base["hit_rule"] = args.hit_rule
    if args.guidance is not None:
        base["guidance_scale"] = args.guidance
    if args.field_guidance:
        base["field_guidance"] = parse_field_guidance(args.field_guidance)
    if args.quota_rounding:
        base["quota_rounding"] = args.quota_rounding
    if args.remask_n:
        base["remask_n"] = args.remask_n
    if args.no_self_cond:
        base["self_cond"] = False
    if args.logit_bias:
        lb = json.load(open(args.logit_bias))
        base["logit_bias"] = (
            tuple(float(lb.get(a.name, 0.0)) for a in ARTICULATIONS) if isinstance(lb, dict) else tuple(lb)
        )
    results, dump = {}, {}
    seeds = args.seeds if args.seeds is not None else [args.seed]
    for sampler in args.samplers:
        for K in args.ks:
            for seed in seeds:
                if (sampler == "one_pass") != (K == 1):
                    continue
                sc = SampleConfig(**{**base, "sampler": sampler, "steps": K, "seed": seed})
                res = run(
                    model,
                    w,
                    sc,
                    args.batch_size,
                    device,
                    TOL,
                    not args.no_swap,
                    cfg.get("grid_shift", 0.0),
                    args.decoded,
                )
                s = summarize(res, n)
                name = f"{sampler}_K{K}" + (f"_s{seed}" if len(seeds) > 1 else "")
                if args.dump_rows:
                    dump[name] = window_rows(res["rows"])
                results[name] = s
                line = (
                    f"{name:14s} F1 {s['onset_f1_class']:.3f} "
                    f"(P {s['onset_precision_class']:.3f} R {s['onset_recall_class']:.3f})"
                    f"  hits/window {s['hits_gen']:.1f} vs gold {s['hits_gold']:.1f}  "
                    f"{s['latency_ms_per_window']:.0f} ms/window"
                )
                if "swap" in s:
                    line += f"  swap dF1 {s['swap']['delta_f1_mean']:+.3f}"
                line += f"  micro {s['onset_f1_micro']:.3f}"
                if "decoded" in s:
                    d = s["decoded"]
                    f = lambda x, fmt: "n/a" if x is None else format(x, fmt)
                    line += (
                        f"  | vel@match {f(d['vel_acc_matched'], '.3f')} "
                        f"|dt| {f(d['mean_abs_timing_err_ms_matched'], '.1f')} ms"
                        f"  cell vel {f(d['vel_acc_cell'], '.3f')} off {f(d['off_acc_cell'], '.3f')}"
                    )
                print(line, flush=True)
    if len(seeds) > 1:  # per arm: mean over seeds of the headline numbers
        for arm in sorted({k.rsplit("_s", 1)[0] for k in results}):
            rs = [v for k, v in results.items() if k.rsplit("_s", 1)[0] == arm]
            results[arm + "_mean"] = {
                k: float(np.mean([r[k] for r in rs]))
                for k in (
                    "onset_f1_class",
                    "onset_f1_micro",
                    "onset_precision_class",
                    "onset_recall_class",
                    "hits_gen",
                    "hits_gold",
                )
            }
            results[arm + "_mean"]["onset_f1_class_sd"] = float(np.std([r["onset_f1_class"] for r in rs], ddof=1))
            results[arm + "_mean"]["per_articulation"] = {
                a: {
                    "precision": float(
                        np.nanmean(
                            [
                                np.nan
                                if r["per_articulation"][a]["precision"] is None
                                else r["per_articulation"][a]["precision"]
                                for r in rs
                            ]
                        )
                    ),
                    "recall": float(
                        np.nanmean(
                            [
                                np.nan
                                if r["per_articulation"][a]["recall"] is None
                                else r["per_articulation"][a]["recall"]
                                for r in rs
                            ]
                        )
                    ),
                    "n_gen": float(np.mean([r["per_articulation"][a]["n_gen"] for r in rs])),
                    "n_gold": rs[0]["per_articulation"][a]["n_gold"],
                }
                for a in rs[0]["per_articulation"]
            }
            if "decoded" in rs[0]:
                results[arm + "_mean"]["decoded"] = {
                    k: float(np.nanmean([np.nan if r["decoded"][k] is None else r["decoded"][k] for r in rs]))
                    for k in ("vel_acc_matched", "mean_abs_timing_err_ms_matched", "vel_acc_cell", "off_acc_cell")
                }
            print(
                f"{arm}_mean  F1 {results[arm + '_mean']['onset_f1_class']:.4f} "
                f"(sd {results[arm + '_mean']['onset_f1_class_sd']:.4f})"
                f"  micro {results[arm + '_mean']['onset_f1_micro']:.4f}  "
                f"hits {results[arm + '_mean']['hits_gen']:.1f}",
                flush=True,
            )
    if args.dump_rows:
        np.savez(args.dump_rows, **dump)
        print("wrote", args.dump_rows)
    if args.out:
        json.dump({"args": vars(args), "n": n, "results": results}, open(args.out, "w"), indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
