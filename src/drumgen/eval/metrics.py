"""Symbolic evaluation of generated drum parts against a reference.

All functions take AMT event lists (``(time, dur, note)`` triplets, 10 ms
ticks) restricted to the drum instrument.  Metrics:

* **onset F1** with a timing tolerance, overall and per drum class
  (kick / snare / closed hi-hat / open hi-hat / tom / cymbal / other),
* **density ratio** = generated hits per second / reference hits per second,
* **class-histogram JSD** between the drum-class distributions,
* **groove similarity**: cosine similarity of per-bar 16th-note onset
  patterns (kick, snare, hi-hat lanes), averaged over bars.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.distance import jensenshannon

from drumgen.ar.vocab import TIME_OFFSET, TIME_RESOLUTION, note_pitch
from drumgen.data import drum_kit

DRUM_CLASSES = {
    "kick": {35, 36},
    "snare": {37, 38, 39, 40},
    "hh_closed": {42, 44},
    "hh_open": {46},
    "tom": {41, 43, 45, 47, 48, 50},
    "cymbal": {49, 51, 52, 53, 55, 57, 59},
}
CLASS_NAMES = list(DRUM_CLASSES) + ["other"]
GROOVE_LANES = ["kick", "snare", "hh_closed", "hh_open"]


def drum_class(pitch: int) -> str:
    for name, pitches in DRUM_CLASSES.items():
        if pitch in pitches:
            return name
    return "other"


@dataclass
class Hits:
    """Onsets (seconds) grouped by drum class."""

    by_class: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def from_events(cls, events: list[int]) -> Hits:
        groups: dict[str, list[float]] = {c: [] for c in CLASS_NAMES}
        for t, n in zip(events[0::3], events[2::3]):
            groups[drum_class(note_pitch(n))].append((t - TIME_OFFSET) / TIME_RESOLUTION)
        return cls({c: np.sort(np.array(v)) for c, v in groups.items()})

    @property
    def n(self) -> int:
        return sum(len(v) for v in self.by_class.values())

    def all_onsets(self) -> np.ndarray:
        return np.sort(np.concatenate(list(self.by_class.values()))) if self.n else np.array([])


def _match(a: np.ndarray, b: np.ndarray, tol: float) -> int:
    """Greedy one-to-one matching of two sorted onset arrays within ``tol`` seconds."""
    i = j = m = 0
    while i < len(a) and j < len(b):
        d = a[i] - b[j]
        if abs(d) <= tol:
            m += 1
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return m


def onset_f1(gen: np.ndarray, ref: np.ndarray, tol: float) -> tuple[float, float, float]:
    if len(gen) == 0 and len(ref) == 0:
        return 1.0, 1.0, 1.0
    if len(gen) == 0 or len(ref) == 0:
        return 0.0, 0.0, 0.0
    m = _match(gen, ref, tol)
    p, r = m / len(gen), m / len(ref)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def class_onset_f1(gen: Hits, ref: Hits, tol: float) -> tuple[float, float, float, float]:
    """Onset F1 that counts a hit only when its drum class also matches.

    Returns micro precision, recall and F1 (matches pooled over classes), plus
    the macro F1 averaged over the classes present in either part.  Unlike
    :func:`onset_f1` on all onsets, swapping instruments at the right times
    (kick <-> snare) scores zero.
    """
    n_gen, n_ref = gen.n, ref.n
    if n_gen == 0 and n_ref == 0:
        return 1.0, 1.0, 1.0, 1.0
    tp = sum(_match(gen.by_class[c], ref.by_class[c], tol) for c in CLASS_NAMES)
    p = tp / n_gen if n_gen else 0.0
    r = tp / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    present = [c for c in CLASS_NAMES if len(gen.by_class[c]) or len(ref.by_class[c])]
    macro = float(np.mean([onset_f1(gen.by_class[c], ref.by_class[c], tol)[2] for c in present]))
    return p, r, f, macro


def class_histogram_jsd(gen: Hits, ref: Hits) -> float:
    g = np.array([len(gen.by_class[c]) for c in CLASS_NAMES], dtype=float)
    r = np.array([len(ref.by_class[c]) for c in CLASS_NAMES], dtype=float)
    if g.sum() == 0 or r.sum() == 0:
        return 1.0
    return float(jensenshannon(g / g.sum(), r / r.sum(), base=2))


def groove_matrix(
    hits: Hits, bpm: float, time_signature: str, duration_s: float, steps_per_beat: int = 4
) -> np.ndarray:
    """``(n_bars, lanes, steps)`` binary onset grid at 16th-note resolution."""
    num, den = (int(x) for x in time_signature.split("/"))
    beat_s = 60.0 / bpm * 4 / den
    bar_s = beat_s * num
    steps = num * steps_per_beat
    n_bars = max(1, int(np.ceil(duration_s / bar_s)))
    grid = np.zeros((n_bars, len(GROOVE_LANES), steps))
    for li, lane in enumerate(GROOVE_LANES):
        for t in hits.by_class.get(lane, []):
            bar = int(t // bar_s)
            step = int(np.rint((t - bar * bar_s) / (beat_s / steps_per_beat))) % steps
            if bar < n_bars:
                grid[bar, li, step] = 1
    return grid


def groove_similarity(gen: Hits, ref: Hits, bpm: float, time_signature: str, duration_s: float) -> float:
    g = groove_matrix(gen, bpm, time_signature, duration_s)
    r = groove_matrix(ref, bpm, time_signature, duration_s)
    sims = []
    for b in range(min(len(g), len(r))):
        gv, rv = g[b].ravel(), r[b].ravel()
        if gv.sum() == 0 and rv.sum() == 0:
            continue
        if gv.sum() == 0 or rv.sum() == 0:
            sims.append(0.0)
            continue
        sims.append(float(gv @ rv / (np.linalg.norm(gv) * np.linalg.norm(rv))))
    return float(np.mean(sims)) if sims else 1.0


def layer_accuracy(gen_events: list[int], ref_events: list[int], tol: float) -> tuple[float, float]:
    """Velocity-layer agreement on matched hits of the same GM pitch.

    Returns ``(exact accuracy, within-one-layer accuracy)``; NaN when nothing matches.
    """

    def by_pitch(ev):
        gm, layers = drum_kit.kit_events_to_gm(ev)
        d: dict[int, list[tuple[float, int]]] = {}
        for t, n, lay in zip(gm[0::3], gm[2::3], layers):
            d.setdefault(note_pitch(n), []).append(((t - TIME_OFFSET) / TIME_RESOLUTION, lay))
        return {k: sorted(v) for k, v in d.items()}

    g, r = by_pitch(gen_events), by_pitch(ref_events)
    exact = close = total = 0
    for pitch, rl in r.items():
        gl = g.get(pitch, [])
        i = j = 0
        while i < len(gl) and j < len(rl):
            d = gl[i][0] - rl[j][0]
            if abs(d) <= tol:
                total += 1
                exact += gl[i][1] == rl[j][1]
                close += abs(gl[i][1] - rl[j][1]) <= 1
                i += 1
                j += 1
            elif d < 0:
                i += 1
            else:
                j += 1
    if total == 0:
        return float("nan"), float("nan")
    return exact / total, close / total


def layer_histogram(events: list[int]) -> list[float]:
    _, layers = drum_kit.kit_events_to_gm(events)
    counts = np.bincount([lay for lay in layers if lay >= 0], minlength=drum_kit.N_LAYERS)[: drum_kit.N_LAYERS]
    return (counts / counts.sum()).tolist() if counts.sum() else [float("nan")] * drum_kit.N_LAYERS


def evaluate_pair(
    gen_events: list[int],
    ref_events: list[int],
    *,
    bpm: float,
    time_signature: str,
    duration_s: float,
    tol: float = 0.05,
    kit: bool = False,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if kit:
        out["layer_acc"], out["layer_acc_within1"] = layer_accuracy(gen_events, ref_events, tol)
        hg, hr = layer_histogram(gen_events), layer_histogram(ref_events)
        for i, (a, b) in enumerate(zip(hg, hr)):
            out[f"layer{i}_share_gen"], out[f"layer{i}_share_ref"] = a, b
        gen_events, _ = drum_kit.kit_events_to_gm(gen_events)
        ref_events, _ = drum_kit.kit_events_to_gm(ref_events)
    gen, ref = Hits.from_events(gen_events), Hits.from_events(ref_events)
    p, r, f = onset_f1(gen.all_onsets(), ref.all_onsets(), tol)  # timing only: ignores the drum class
    out.update(onset_precision=p, onset_recall=r, onset_f1=f)
    p, r, f, macro = class_onset_f1(gen, ref, tol)
    out.update(onset_precision_class=p, onset_recall_class=r, onset_f1_class=f, onset_f1_class_macro=macro)
    for c in CLASS_NAMES:
        out[f"f1_{c}"] = onset_f1(gen.by_class[c], ref.by_class[c], tol)[2]
    out["density_gen"] = gen.n / duration_s if duration_s else 0.0
    out["density_ref"] = ref.n / duration_s if duration_s else 0.0
    out["density_ratio"] = (gen.n / ref.n) if ref.n else float("nan")
    out["class_jsd"] = class_histogram_jsd(gen, ref)
    out["groove_sim"] = groove_similarity(gen, ref, bpm, time_signature, duration_s)
    out["n_gen"] = gen.n
    out["n_ref"] = ref.n
    return out


def aggregate(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Mean / std over a list of per-example metric dicts (NaNs ignored)."""
    keys = Counter(k for r in rows for k in r)
    agg = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r], dtype=float)
        v = v[~np.isnan(v)]
        agg[k] = {
            "mean": float(v.mean()) if len(v) else float("nan"),
            "std": float(v.std()) if len(v) else float("nan"),
            "n": len(v),
        }
    return agg


def flam_stats(events: list[int], max_gap_s: float = 0.06, min_gap_s: float = 0.008) -> tuple[int, int, int]:
    """Count snare hits, flam-like snare pairs (two snare hits ``min_gap..max_gap`` apart)
    and pairs whose first hit is softer (kit ids only; GM data returns softer = 0)."""
    hits = []
    for t, n in zip(events[0::3], events[2::3]):
        p = note_pitch(n)
        if drum_kit.is_kit_slot(p) and drum_kit.decode_slot(p)[0] == "snare":
            hits.append(((t - TIME_OFFSET) / TIME_RESOLUTION, drum_kit.decode_slot(p)[1]))
    hits.sort()
    pairs = softer = 0
    for (t1, l1), (t2, l2) in itertools.pairwise(hits):
        if min_gap_s <= t2 - t1 <= max_gap_s:
            pairs += 1
            softer += l1 < l2
    return len(hits), pairs, softer


def song_bootstrap(
    rows: list[dict],
    key: str,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Mean of ``key`` over rows with a ``level`` CI (default 95 %) from resampling *songs* (``row["song_id"]``).

    Segments of one song are not independent, so songs are the resampling unit.
    Rows without the key (or NaN) are ignored.
    """
    by_song: dict[str, list[float]] = {}
    for r in rows:
        v = r.get(key)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        by_song.setdefault(r.get("song_id", "?"), []).append(float(v))
    if not by_song:
        return float("nan"), float("nan"), float("nan")
    songs = list(by_song)
    sums = np.array([sum(by_song[s]) for s in songs])
    counts = np.array([len(by_song[s]) for s in songs])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(songs), len(songs))
        boots.append(sums[idx].sum() / counts[idx].sum())
    pct = 100 * level  # 95.0 exactly, so the default keeps the [2.5, 97.5] percentiles bit for bit
    lo, hi = np.percentile(boots, [(100 - pct) / 2, (100 + pct) / 2])
    return float(sums.sum() / counts.sum()), float(lo), float(hi)


def paired_song_bootstrap(
    diffs: list[tuple[str, float]],
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Mean paired difference with a song-level CI; ``diffs`` = [(song_id, a - b), ...]."""
    return song_bootstrap([{"song_id": s, "d": d} for s, d in diffs], "d", n_boot, seed, level)


def accompaniment_alignment(drums: list[int], controls: list[int], tol: float = 0.05) -> float:
    """Share of drum hits that coincide (within ``tol`` s) with an onset of the accompaniment."""
    acc = np.unique(np.array([(t - TIME_OFFSET) / TIME_RESOLUTION for t in controls[0::3]]))
    if len(acc) == 0:
        return float("nan")
    d = np.array([(t - TIME_OFFSET) / TIME_RESOLUTION for t in drums[0::3]])
    if len(d) == 0:
        return float("nan")
    pos = np.searchsorted(acc, d)
    left = np.abs(d - acc[np.clip(pos - 1, 0, len(acc) - 1)])
    right = np.abs(d - acc[np.clip(pos, 0, len(acc) - 1)])
    return float(np.mean(np.minimum(left, right) <= tol))
