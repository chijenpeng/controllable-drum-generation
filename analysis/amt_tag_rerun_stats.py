"""95% CIs and paired differences for the AMT-Tag rerun; conventions of analysis/paired_stats.py (percentile bootstrap
over
windows, 10,000 resamples, default_rng(0), the same resample indices for paired differences)."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
D = REPO / "results" / "per_window" / "shared_protocol"  # MIDI-LLM and diffusion per-window outputs
RUN = REPO / "results" / "per_window" / "amt_tag_rerun"  # AMT-Tag re-run per-window outputs
TAGS = ["timekeeper", "subdivision", "feel", "intensity", "density", "fills", "crashes"]
load = lambda p: json.load(open(p))
jl = lambda p: [json.loads(l) for l in open(p)]
win = {w["window"]: w for w in load(D / "tag_control_windows.json")}
mine = {w["window"]: w for w in load(REPO / "eval_sets" / "tag_control" / "windows.json")}
assert sorted(win) == list(range(60)) and all(
    win[i]["song_id"] == mine[i]["song_id"] and win[i]["start"] == mine[i]["start"] for i in win
)
rows = {
    "AMT-Tag": {t: jl(RUN / f"tag_control_splice/{t}/rows.jsonl") for t in TAGS},
    "MIDI-LLM": {t: jl(D / f"tag_control_midillm/analysis/splice/{t}/rows.jsonl") for t in TAGS},
}
req, sc = load(D / "tag_control_diffusion/requests.json"), load(D / "tag_control_diffusion/scored_g1.0.json")
diff = {t: [] for t in TAGS}
for r in sc:
    for g in r["gens"]:
        s = g["splice"]
        if "error" not in s:
            diff[g["tag"]].append(
                {
                    "segment": req["windows"][r["window"]]["tag_control_window"],
                    "requested": g["value"],
                    "realized_tag": s["labels"].get(g["tag"]),
                }
            )
rows["diffusion"] = diff


def matrix(rr):
    out = np.empty((7, 60))
    pairs = []
    hits = 0
    for i, t in enumerate(TAGS):
        by = defaultdict(list)
        for r in rr[t]:
            by[r["segment"]].append(r)
        assert sorted(by) == list(range(60))
        for w in range(60):
            ok = [r["realized_tag"] == r["requested"] for r in by[w]]
            out[i, w] = np.mean(ok)
            hits += sum(ok)
            pairs += [(w, t, r["requested"]) for r in by[w]]
    return out, sorted(pairs, key=str), hits


M, P, H = {}, {}, {}
for n, rr in rows.items():
    M[n], P[n], H[n] = matrix(rr)
assert P["AMT-Tag"] == P["MIDI-LLM"] == P["diffusion"] and len(P["AMT-Tag"]) == 1560
print("tag control: identical 60 windows and 1,560 (window,attribute,value) requests across the three systems")
idx = np.random.default_rng(0).integers(0, 60, size=(10000, 60))


def show(label, x, ix):
    lo, hi = np.quantile(x[ix].mean(1), [0.025, 0.975])
    print(f"{label:40s} {x.mean():+.4f} [{lo:+.4f},{hi:+.4f}]")


for n in M:
    show(f"mean7 {n}", M[n].mean(0), idx)
    print(f"   pooled {H[n]}/1560 = {H[n] / 1560:.4f}")
for n in ("MIDI-LLM", "diffusion"):
    show(f"mean7 AMT-Tag - {n}", M["AMT-Tag"].mean(0) - M[n].mean(0), idx)
for i, t in enumerate(TAGS):
    for n in M:
        show(f"{t} {n}", M[n][i], idx)
    for n in ("MIDI-LLM", "diffusion"):
        show(f"{t} AMT-Tag - {n}", M["AMT-Tag"][i] - M[n][i], idx)
keys = [(w["song_id"], w["start"]) for w in load(D / "reference_match_windows.json")["windows"]]
assert len(set(k[0] for k in keys)) == 150
F, R = {}, {}
for n, p in (
    ("AMT-Tag", RUN / "reference_match"),
    ("MIDI-LLM", D / "reference_match_midillm"),
    ("diffusion", D / "reference_match_diffusion"),
):
    for c in ("full_tags", "no_tags"):
        m = {(r["song_id"], r["start"]): r for r in load(p / c / "metrics.json")["rows"]}
        assert set(m) == set(keys) and len(m) == 150
        F[n, c] = np.array([m[k]["onset_f1_class"] for k in sorted(keys)])
        R[n, c] = np.array([m[k]["n_ref"] for k in sorted(keys)])
for k in R:
    assert (R[k] == R["AMT-Tag", "full_tags"]).all()
print("reference match: identical 150 window ids and reference hit counts across the three systems")
i3 = np.random.default_rng(0).integers(0, 150, size=(10000, 150))
for n in ("AMT-Tag", "MIDI-LLM", "diffusion"):
    show(f"F1 full {n}", F[n, "full_tags"], i3)
    show(f"F1 no-tag {n}", F[n, "no_tags"], i3)
    show(f"F1 gain {n}", F[n, "full_tags"] - F[n, "no_tags"], i3)
a = "AMT-Tag"
for b in ("MIDI-LLM", "diffusion"):
    show(f"F1 full AMT-Tag - {b}", F[a, "full_tags"] - F[b, "full_tags"], i3)
    show(f"F1 no-tag AMT-Tag - {b}", F[a, "no_tags"] - F[b, "no_tags"], i3)
    show(f"F1 gain AMT-Tag - {b}", (F[a, "full_tags"] - F[a, "no_tags"]) - (F[b, "full_tags"] - F[b, "no_tags"]), i3)
