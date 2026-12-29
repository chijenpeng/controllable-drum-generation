"""Tag control of MIDI-LLM and masked diffusion on the same windows: hit rate and null-corrected score per tag, with a
paired window bootstrap (10,000 resamples, seed 0).

MIDI-LLM rows are read from <midillm-run>/analysis/splice/<tag>/rows.jsonl (scripts/eval/tag_control.py analyze),
diffusion rows from <diffusion-run>/requests.json and scored_g1.0.json (scripts/diffusion/control_eval.py with
--tag-control-windows), mapped to the frozen window numbers. Per window, as analyze_controls: tag_match = share of the
window's requests for a tag whose realized tag equals the request; empirical null = share of (realized, request) pairs
of the window that agree; null-corrected = (match - null) / (1 - null), NaN if null == 1. Paired differences use the
windows where both models have a finite value.

Writes tag_control_summary.json and tag_control_tables.txt to --out. With the default inputs it reproduces
results/main_comparison/midillm_diffusion/.

    python scripts/eval/compare_tag_control.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

from drumgen.paths import REPO_ROOT

INPUTS = REPO_ROOT / "results" / "per_window" / "shared_protocol"
TAGS = ["crashes", "density", "intensity", "fills", "feel", "subdivision", "timekeeper"]
TITLE = "Tag control, all 60 windows (MIDI-LLM, diffusion; uniform-frame diffusion input)"


def per_window(rows: list[dict]) -> dict:
    by = defaultdict(list)
    for r in rows:
        by[r["segment"]].append(r)
    out = {}
    for w, rs in by.items():
        m = np.mean([r["realized_tag"] == r["requested"] for r in rs])
        nl = np.mean([a.get("realized_tag") == b["requested"] for a in rs for b in rs])
        out[w] = (float(m), float((m - nl) / (1 - nl)) if nl < 1 else float("nan"))
    return out


def load_analyzed(run: Path, tag: str) -> list[dict]:
    with open(run / "analysis" / "splice" / tag / "rows.jsonl") as f:
        return [json.loads(line) for line in f]


def load_diffusion(run: Path) -> dict:
    req = json.loads((run / "requests.json").read_text())
    scored = json.loads((run / "scored_g1.0.json").read_text())
    out = {t: [] for t in TAGS}
    for r in scored:
        w = req["windows"][r["window"]]
        for g in r["gens"]:
            s = g["splice"]
            if "error" in s:
                continue
            out[g["tag"]].append(
                {"segment": w["tag_control_window"], "requested": g["value"], "realized_tag": s["labels"].get(g["tag"])}
            )
    return out


def summarize(models: dict, windows: list[int]) -> dict:
    names = list(models)
    idx = np.random.default_rng(0).integers(0, len(windows), size=(10000, len(windows)))
    res = {"n_windows": len(windows), "windows": list(map(int, windows)), "models": {}, "paired": {}}
    values = {
        m: {
            k: np.stack([np.array([models[m][t].get(w, (np.nan, np.nan))[k] for w in windows]) for t in TAGS])
            for k in (0, 1)
        }
        for m in names
    }  # [tag, window]

    def mean_tags(x):  # per tag nanmean, and the mean over tags
        per_tag = np.nanmean(x, axis=1)
        return per_tag, per_tag.mean()

    def boot(x):  # [tag, window] -> [10000, 8]
        out = np.empty((10000, 8))
        for b in range(10000):
            per_tag = np.nanmean(x[:, idx[b]], axis=1)
            out[b, :7] = per_tag
            out[b, 7] = per_tag.mean()
        return out

    def entry(x, key):
        per_tag, mean7 = mean_tags(x)
        lo, hi = np.nanquantile(boot(x), [0.025, 0.975], axis=0)
        e = {t: {key: float(per_tag[i]), "ci95": [float(lo[i]), float(hi[i])]} for i, t in enumerate(TAGS)}
        e["mean7"] = {key: float(mean7), "ci95": [float(lo[7]), float(hi[7])]}
        return e

    kinds = ((0, "hit_rate"), (1, "null_corrected"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in names:
            res["models"][m] = {name: entry(values[m][k], "mean") for k, name in kinds}
        a, b = "diffusion", "MIDI-LLM"
        res["paired"][f"{a}-{b}"] = {}
        for k, name in kinds:
            x, y = values[a][k].copy(), values[b][k].copy()
            bad = np.isnan(x) | np.isnan(y)
            x[bad] = np.nan
            y[bad] = np.nan
            res["paired"][f"{a}-{b}"][name] = entry(x - y, "diff")
    return res


def table(res: dict, title: str) -> str:
    names = list(res["models"])
    lines = [f"{title}: n_windows={res['n_windows']}", "tag          " + "  ".join(f"{m:>22s}" for m in names)]
    for kind in ("hit_rate", "null_corrected"):
        lines.append(f"-- {kind}")
        for t in [*TAGS, "mean7"]:
            cells = []
            for m in names:
                e = res["models"][m][kind][t]
                cells.append(f"{e['mean']:+.3f} [{e['ci95'][0]:+.3f},{e['ci95'][1]:+.3f}]")
            lines.append(f"{t:12s} " + "  ".join(f"{c:>22s}" for c in cells))
    for pair, value in res["paired"].items():
        for kind in ("hit_rate", "null_corrected"):
            lines.append(f"-- paired {pair} {kind}")
            for t in [*TAGS, "mean7"]:
                e = value[kind][t]
                star = " *" if e["ci95"][0] > 0 or e["ci95"][1] < 0 else ""
                lines.append(f"{t:12s} {e['diff']:+.3f} [{e['ci95'][0]:+.3f},{e['ci95'][1]:+.3f}]{star}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--midillm-run", type=Path, default=INPUTS / "tag_control_midillm", help="analysed tag-control run of MIDI-LLM"
    )
    ap.add_argument(
        "--diffusion-run",
        type=Path,
        default=INPUTS / "tag_control_diffusion",
        help="scored control_eval run of the masked model",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    diffusion = load_diffusion(args.diffusion_run)
    models = {
        "MIDI-LLM": {t: per_window(load_analyzed(args.midillm_run, t)) for t in TAGS},
        "diffusion": {t: per_window(diffusion[t]) for t in TAGS},
    }
    windows = list(range(60))
    mapped = sorted({w for t in TAGS for w in models["diffusion"][t]})
    if mapped != windows:
        raise SystemExit(f"the diffusion run does not cover the 60 frozen windows: {mapped}")
    res = summarize(models, windows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tag_control_summary.json").write_text(json.dumps({"full60": res}, indent=1))
    text = table(res, TITLE)
    (args.out / "tag_control_tables.txt").write_text(text)
    print(text)
