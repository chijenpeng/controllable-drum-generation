"""Rule-based control tags that predate drum_labels, kept for the dataset options that still use them.

``drum_features`` / ``control_tags`` read a window's drum events with a constant bpm / meter. Used by
``scripts/data/build_dataset.py`` with ``--source slakh-stems --controls``.

The tags of the released systems (training data, generation, evaluation) come from ``data/drum_labels.py``, and
generated drums are scored with ``data/label_eval.py``. ``CONTROL_KEYS`` lives in ``drum_labels``.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from drumgen.ar.vocab import TIME_OFFSET, TIME_RESOLUTION, note_pitch
from drumgen.data import drum_kit

TK_CLOSED = {"hh_closed_bow", "hh_closed_edge", "hh_pedal"}
TK_OPEN = {"hh_open_bow", "hh_open_edge"}
TK_RIDE = {"ride_bow", "ride_edge", "ride_bell"}
TOMS = {"tom1", "tom2", "tom3", "tom4"}
CRASHES = {"crash1_bow", "crash1_edge", "crash2_bow", "crash2_edge", "china", "splash"}

DENSITY_CUTS = (2.3, 3.15, 3.6, 4.4)  # hits per beat -> 1..5
INTENSITY_CUTS = (1.76, 2.06, 2.34, 2.66)  # mean layer (0..3) -> 1..5
FILL_CUTS = (0.0, 0.15)  # share of bars with a fill -> 1..3
CRASH_CUTS = (0.0, 0.2)  # crashes per bar -> 1..3


def _level(x: float, cuts: tuple[float, ...]) -> int:
    return 1 + sum(x > c for c in cuts)


def beat_seconds(bpm: float, time_signature: str) -> tuple[float, int]:
    num, den = (int(v) for v in time_signature.split("/"))
    return 60.0 / bpm * 4 / den, num


def drum_features(
    drums: list[int], *, bpm: float, time_signature: str, duration_s: float, kit: bool = True
) -> dict[str, float]:
    """Raw per-window features of a drum part (times relative to a bar-aligned window start)."""
    beat, num = beat_seconds(bpm, time_signature)
    bar = beat * num
    n_beats = max(duration_s / beat, 1e-6)
    n_bars = max(1, math.ceil(duration_s / bar - 1e-6))
    ts = [(t - TIME_OFFSET) / TIME_RESOLUTION for t in drums[0::3]]
    if kit:
        arts = [drum_kit.decode_slot(note_pitch(n)) for n in drums[2::3]]
    else:
        arts = [("other", 0)] * len(ts)
    per_bar: dict[int, Counter] = defaultdict(Counter)
    tk = Counter()
    layers = []
    snare_pos = Counter()
    for t, (a, layer) in zip(ts, arts):
        per_bar[int(t // bar)][a] += 1
        layers.append(layer)
        if a in TK_CLOSED:
            tk["hihat"] += 1
        elif a in TK_OPEN:
            tk["open_hh"] += 1
        elif a in TK_RIDE:
            tk["ride"] += 1
        if a == "snare":
            snare_pos[round(((t % bar) / beat) * 2) / 2 % num] += 1
    n = len(ts)
    fill_bars = sum(1 for c in per_bar.values() if sum(c[x] for x in TOMS) >= 3 or c["snare"] >= 6)
    crashes = sum(1 for a, _ in arts if a in CRASHES)
    n_sn = max(1, sum(snare_pos.values()))
    return {
        "density": n / n_beats,
        "intensity": (sum(layers) / n) if n else 0.0,
        "fill_frac": fill_bars / n_bars,
        "crash_per_bar": crashes / n_bars,
        "tk_hihat": tk["hihat"],
        "tk_open_hh": tk["open_hh"],
        "tk_ride": tk["ride"],
        "tk_per_beat": sum(tk.values()) / n_beats,
        "backbeat24": (snare_pos[1.0] + snare_pos[3.0]) / n_sn,
        "backbeat3": snare_pos[2.0] / n_sn,
        "n_hits": n,
    }


def control_tags(
    drums: list[int], *, bpm: float, time_signature: str, duration_s: float, kit: bool = True
) -> dict[str, int | str]:
    """Discrete control tags for a window (see module docstring)."""
    f = drum_features(drums, bpm=bpm, time_signature=time_signature, duration_s=duration_s, kit=kit)
    tags: dict[str, int | str] = {
        "density": _level(f["density"], DENSITY_CUTS),
        "fills": _level(f["fill_frac"], FILL_CUTS),
        "crashes": _level(f["crash_per_bar"], CRASH_CUTS),
    }
    if kit:
        tags["intensity"] = _level(f["intensity"], INTENSITY_CUTS)
        tkc = {k: f[f"tk_{k}"] for k in ("hihat", "open_hh", "ride")}
        if f["tk_per_beat"] < 0.5:
            tags["timekeeper"] = "none"
        else:
            tags["timekeeper"] = max(tkc, key=tkc.get)
            tags["subdivision"] = "quarter" if f["tk_per_beat"] < 1.5 else "8th" if f["tk_per_beat"] < 3 else "16th"
        if f["backbeat3"] >= 0.3 and f["backbeat3"] > f["backbeat24"]:
            tags["feel"] = "half-time"
        elif f["backbeat24"] >= 0.3:
            tags["feel"] = "normal"
    return tags
