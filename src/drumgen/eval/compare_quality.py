"""Reference match of MIDI-LLM and masked diffusion: class-matched onset F1 and related metrics on the 150 windows, with
full tags and without tags, plus paired song bootstraps (10,000 resamples, seed 0).

Each input is a folder holding full_tags/metrics.json and no_tags/metrics.json (scripts/eval/evaluate.py). Writes
reference_match_summary.json and reference_match_tables.txt to --out. --diffusion-window-beat adds the diffusion variant
whose beat length is (end - start) / 16 (scripts/diffusion/build_uniform_shard.py --beat-mode window).

    python scripts/eval/compare_quality.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from drumgen.paths import REPO_ROOT

INPUTS = REPO_ROOT / "results" / "per_window" / "shared_protocol"
KEYS = [
    "onset_f1_class",
    "onset_precision_class",
    "onset_recall_class",
    "onset_f1_class_macro",
    "onset_f1",
    "groove_sim",
    "class_jsd",
    "layer_acc",
    "density_ratio",
    "f1_kick",
    "f1_snare",
    "f1_hh_closed",
    "n_gen",
    "n_ref",
]
CONDITIONS = ("full_tags", "no_tags")


def compare(runs: dict) -> tuple[dict, str]:
    """``runs`` = {model: folder}; must hold "MIDI-LLM" and "diffusion". Returns (summary, table text)."""
    data = {m: {c: json.loads((p / c / "metrics.json").read_text()) for c in CONDITIONS} for m, p in runs.items()}
    rows = {m: {c: {(r["song_id"], r["start"]): r for r in data[m][c]["rows"]} for c in data[m]} for m in data}
    keys = sorted(set(rows["MIDI-LLM"]["full_tags"]) & set(rows["diffusion"]["full_tags"]))
    if not len(keys) == 150 == len(rows["MIDI-LLM"]["full_tags"]) == len(rows["diffusion"]["full_tags"]):
        raise SystemExit(f"expected the same 150 windows in both runs, {len(keys)} are shared")
    songs = np.array([k[0] for k in keys])
    unique, inverse = np.unique(songs, return_inverse=True)
    boot = np.random.default_rng(0).integers(0, len(unique), size=(10000, len(unique)))

    def vec(m, c, key):
        return np.array([rows[m][c][k].get(key, np.nan) for k in keys], dtype=float)

    def paired(d):
        ok = ~np.isnan(d)
        d = np.where(ok, d, 0.0)
        s = np.bincount(inverse, weights=d)
        n = np.bincount(inverse, weights=ok.astype(float))
        est = d.sum() / ok.sum()
        samples = s[boot].sum(1) / n[boot].sum(1)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        return float(est), float(lo), float(hi)

    res = {"n_windows": len(keys), "n_songs": len(unique), "means": {}, "paired": {}}
    for m in data:
        res["means"][m] = {
            c: {k: float(np.nanmean(vec(m, c, k))) for k in KEYS if not np.isnan(vec(m, c, k)).all()}
            for c in CONDITIONS
        }
    for m in data:
        res["paired"][f"{m}: full_tags-no_tags"] = {
            k: paired(vec(m, "full_tags", k) - vec(m, "no_tags", k)) for k in KEYS[:4]
        }
    for c in CONDITIONS:
        res["paired"][f"diffusion-MIDI-LLM ({c})"] = {
            k: paired(vec("diffusion", c, k) - vec("MIDI-LLM", c, k)) for k in KEYS[:4]
        }

    def gain(m, k):
        return vec(m, "full_tags", k) - vec(m, "no_tags", k)

    res["paired"]["(diffusion full_tags-no_tags) - (MIDI-LLM full_tags-no_tags)"] = {
        k: paired(gain("diffusion", k) - gain("MIDI-LLM", k)) for k in KEYS[:4]
    }

    lines = [
        f"Reference match (class F1): n={len(keys)} windows / {len(unique)} songs, scored by evaluate.py",
        "",
        f"{'model':24s} {'cond':9s} " + " ".join(f"{k[:14]:>14s}" for k in KEYS[:8]),
    ]
    for m in data:
        for c in CONDITIONS:
            lines.append(
                f"{m:24s} {c:9s} " + " ".join(f"{res['means'][m][c].get(k, float('nan')):14.3f}" for k in KEYS[:8])
            )
    lines += [
        "",
        "hits per window (gen / gold): "
        + "; ".join(
            f"{m} {c}: {res['means'][m][c]['n_gen']:.1f}/{res['means'][m][c]['n_ref']:.1f}"
            for m in data
            for c in CONDITIONS
        ),
    ]
    for name, d in res["paired"].items():
        lines.append(f"\n{name}")
        for k, (e, lo, hi) in d.items():
            lines.append(f"  {k:24s} {e:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}")
    return res, "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--midillm-run", type=Path, default=INPUTS / "reference_match_midillm")
    ap.add_argument("--diffusion-run", type=Path, default=INPUTS / "reference_match_diffusion")
    ap.add_argument("--diffusion-window-beat", type=Path, default=None, help="optional second diffusion run")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    runs = {"MIDI-LLM": args.midillm_run, "diffusion": args.diffusion_run}
    if args.diffusion_window_beat:
        runs["diffusion_beat-window"] = args.diffusion_window_beat
    res, text = compare(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "reference_match_summary.json").write_text(json.dumps(res, indent=1))
    (args.out / "reference_match_tables.txt").write_text(text)
    print(text)
