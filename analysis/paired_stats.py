import json
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[1] / "results" / "per_window" / "shared_protocol"
TAGS = ["timekeeper", "subdivision", "feel", "intensity", "density", "fills", "crashes"]
load = lambda p: json.load(open(D / p))
jl = lambda p: [json.loads(l) for l in open(D / p)]
win = {w["window"]: w for w in load("tag_control_windows.json")}
assert sorted(win) == list(range(60))

# --- tag-control rows: {model: {tag: [rows]}}
midillm = {t: jl(f"tag_control_midillm/analysis/splice/{t}/rows.jsonl") for t in TAGS}
for t in TAGS:
    for r in midillm[t]:
        assert r["song_id"] == win[r["segment"]]["song_id"]
req, sc = load("tag_control_diffusion/requests.json"), load("tag_control_diffusion/scored_g1.0.json")
for w in req["windows"]:
    e = win[w["tag_control_window"]]
    assert w["song_id"] == e["song_id"] and abs(w["start_s"] - e["start"]) < 1e-3 and abs(w["end_s"] - e["end"]) < 1e-3
diff = {t: [] for t in TAGS}
errors = 0
for r in sc:
    for g in r["gens"]:
        s = g["splice"]
        if "error" in s:
            errors += 1
            continue
        diff[g["tag"]].append(
            {
                "segment": req["windows"][r["window"]]["tag_control_window"],
                "requested": g["value"],
                "realized_tag": s["labels"].get(g["tag"]),
            }
        )


def matrix(rows):
    out = np.empty((7, 60))
    pairs = []
    for i, t in enumerate(TAGS):
        by = defaultdict(list)
        for r in rows[t]:
            by[r["segment"]].append(r)
        assert sorted(by) == list(range(60))
        for w in range(60):
            out[i, w] = np.mean([r["realized_tag"] == r["requested"] for r in by[w]])
            pairs += [(w, t, r["requested"]) for r in by[w]]
    return out, sorted(pairs, key=str)


M = {}
P = {}
for n, rows in (("MIDI-LLM", midillm), ("diffusion", diff)):
    M[n], P[n] = matrix(rows)
assert P["MIDI-LLM"] == P["diffusion"] and len(P["diffusion"]) == 1560
print("diffusion label errors", errors, "| identical 1,560 (window,tag,value) sets: True")
idx = np.random.default_rng(0).integers(0, 60, size=(10000, 60))
ci = lambda a: np.quantile(a, [0.025, 0.975])


def show(label, x, ix):
    lo, hi = ci(x[ix].mean(1))
    print(f"{label:34s} {x.mean():+.4f} [{lo:+.4f},{hi:+.4f}]")


print("== Tag control, mean of 7")
for n in M:
    show(n, M[n].mean(0), idx)
    hits = sum(
        (M[n][i] * np.bincount([w for w, t, v in P[n] if t == tag], minlength=60)).sum() for i, tag in enumerate(TAGS)
    )
    print(f"   pooled hits {hits:.0f}/1560 = {hits / 1560:.4f}")
show("MIDI-LLM - diffusion", M["MIDI-LLM"].mean(0) - M["diffusion"].mean(0), idx)
print("== Tag control, per tag")
for i, t in enumerate(TAGS):
    for n in M:
        show(f"{t} {n}", M[n][i], idx)
    show(f"{t} MIDI-LLM-diffusion", M["MIDI-LLM"][i] - M["diffusion"][i], idx)

# --- reference match
keys = [(w["song_id"], w["start"]) for w in load("reference_match_windows.json")["windows"]]
assert len(set(k[0] for k in keys)) == 150
F = {}
R = {}
for n, p in (("MIDI-LLM", "reference_match_midillm"), ("diffusion", "reference_match_diffusion")):
    for c in ("full_tags", "no_tags"):
        rows = {(r["song_id"], r["start"]): r for r in load(f"{p}/{c}/metrics.json")["rows"]}
        assert set(rows) == set(keys) and len(rows) == 150
        F[n, c] = np.array([rows[k]["onset_f1_class"] for k in sorted(keys)])
        R[n, c] = np.array([rows[k]["n_ref"] for k in sorted(keys)])
for c in ("full_tags", "no_tags"):
    assert (R["MIDI-LLM", c] == R["diffusion", c]).all()
i3 = np.random.default_rng(0).integers(0, 150, size=(10000, 150))
print("== Reference match, class F1; window ids and reference hit counts identical: True")
for n in ("MIDI-LLM", "diffusion"):
    show(f"{n} full", F[n, "full_tags"], i3)
    show(f"{n} no-tags", F[n, "no_tags"], i3)
    show(f"{n} gain", F[n, "full_tags"] - F[n, "no_tags"], i3)
a, b = "MIDI-LLM", "diffusion"
show("MIDI-LLM - diffusion full", F[a, "full_tags"] - F[b, "full_tags"], i3)
show("MIDI-LLM - diffusion no-tags", F[a, "no_tags"] - F[b, "no_tags"], i3)
show("MIDI-LLM - diffusion gain", (F[a, "full_tags"] - F[a, "no_tags"]) - (F[b, "full_tags"] - F[b, "no_tags"]), i3)

# --- AMT-Tag, first run: only rounded per-tag CIs are available; rough width reference (not a CI used in the report)
first_run = {
    "timekeeper": (0.592, 0.528, 0.658),
    "subdivision": (0.467, 0.378, 0.556),
    "feel": (0.342, 0.275, 0.417),
    "intensity": (0.630, 0.577, 0.680),
    "density": (0.423, 0.370, 0.477),
    "fills": (0.642, 0.566, 0.717),
    "crashes": (0.706, 0.639, 0.767),
}
hw = np.array([(first_run[t][2] - first_run[t][1]) / 2 for t in TAGS])
print(
    "== AMT-Tag (first run) mean7 from rounded per-tag",
    np.mean([first_run[t][0] for t in TAGS]),
    "halfwidth if tags independent",
    np.sqrt((hw**2).sum()) / 7,
    "if fully correlated",
    hw.mean(),
)
for n in M:
    h = np.array([np.diff(ci(M[n][i][idx].mean(1)))[0] / 2 for i in range(7)])
    print(
        f"   calibration {n}: actual {np.diff(ci(M[n].mean(0)[idx].mean(1)))[0] / 2:.4f} "
        f"indep {np.sqrt((h**2).sum()) / 7:.4f}"
    )
