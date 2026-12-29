"""True bar lines of a MIDI file, from its own tick grid, tempo map and time signatures.

The older builder (``segment.segment_events``) assumes ONE tempo and ONE meter for the whole song and cuts windows at
``k * 4 * bar_s`` seconds, which drifts away from the real bar lines after the first tempo or meter change
(docs/data_card.md).  Here the bars are counted in *ticks*, anchored at tick 0:

* the clock is mido's merged-track timeline, i.e. the same seconds as ``anticipation.midi_to_compound`` (so the seconds
  agree with the AMT events the models are trained on);
* tempo events are read from every track; the tempo in force at tick 0 is applied from the start, and without any
  tempo event the MIDI default (120 bpm) holds until the first one;
* a time-signature event restarts the bar count at its tick (pretty_midi's convention); an event that repeats the
  meter already in force is ignored; without any event the meter is 4/4;
* two tempo events on the same tick with different values make the song ambiguous: ``TickMap.tempo_conflict`` is set
  and the caller quarantines the song (same for conflicting time signatures, ``ts_conflict``).

The logic was validated against pretty_midi's downbeats on 200 songs.  Only numpy and mido are needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mido
import numpy as np

STEPS_PER_QUARTER = 12  # the 48-steps-per-bar grid of docs/grid_format.md


class UnsupportedMidi(ValueError):
    """The file cannot be put on a tick grid (type-2 file, zero resolution, ...)."""


@dataclass(frozen=True)
class BarWindow:
    """``n_bars`` consecutive true bars of one meter."""

    bar_index: int  # 0-based true bar (downbeat number) of the first bar
    start_tick: float
    end_tick: float
    start_s: float
    end_s: float
    bar_ticks: float
    meter: tuple[int, int]


class TickMap:
    """Tempo map and meter map of one MIDI file."""

    def __init__(self, mid: mido.MidiFile):
        if mid.type == 2:
            raise UnsupportedMidi("type-2 file")
        self.tpb = int(mid.ticks_per_beat)
        if self.tpb <= 0:
            raise UnsupportedMidi("non-positive ticks_per_beat")
        tick, sec, tempo = 0, 0.0, 500000
        tempo_at: dict[int, list[int]] = {}
        ts_at: dict[int, list[tuple[int, int]]] = {}
        bp = {0: (0.0, 500000)}  # tick -> (sec, tempo in force from this tick); the last write at a tick wins
        self.bad_tempo = False
        for msg in mido.merge_tracks(mid.tracks):
            if msg.time:
                tick += msg.time
                sec += mido.tick2second(msg.time, self.tpb, tempo)
            if msg.type == "set_tempo":
                if msg.tempo <= 0:
                    self.bad_tempo = True
                    continue
                tempo = msg.tempo
                bp[tick] = (sec, tempo)
                tempo_at.setdefault(tick, []).append(msg.tempo)
            elif msg.type == "time_signature" and msg.numerator > 0 and msg.denominator > 0:
                ts_at.setdefault(tick, []).append((msg.numerator, msg.denominator))
        self.end_tick, self.end_sec = tick, sec
        self.tempo_conflict = sum(1 for v in tempo_at.values() if len(set(v)) > 1)
        self.ts_conflict = sum(1 for v in ts_at.values() if len(set(v)) > 1)
        ticks = sorted(bp)
        self.bp_tick = np.array(ticks, dtype=np.float64)
        self.bp_sec = np.array([bp[t][0] for t in ticks])
        self.bp_tempo = np.array([bp[t][1] for t in ticks], dtype=np.float64)
        self.n_tempo_events = sum(len(v) for v in tempo_at.values())
        meters = [(0, 4, 4)]
        for t in sorted(ts_at):
            n, d = ts_at[t][-1]
            if t == 0:
                meters[0] = (0, n, d)
            elif (n, d) != meters[-1][1:]:
                meters.append((t, n, d))
        # events at or beyond the last message cannot start a bar of the song
        self.meters = [m for m in meters if m[0] < self.end_tick or m[0] == 0]

    # -- conversions ---------------------------------------------------------------------------------------
    def tick2sec(self, t):
        t = np.asarray(t, dtype=np.float64)
        i = np.maximum(np.searchsorted(self.bp_tick, t, side="right") - 1, 0)
        return self.bp_sec[i] + (t - self.bp_tick[i]) * self.bp_tempo[i] * 1e-6 / self.tpb

    def sec2tick(self, s):
        s = np.asarray(s, dtype=np.float64)
        i = np.maximum(np.searchsorted(self.bp_sec, s, side="right") - 1, 0)
        return self.bp_tick[i] + (s - self.bp_sec[i]) * self.tpb * 1e6 / self.bp_tempo[i]

    def bpm_at(self, t):
        """Local tempo (quarter notes per minute) in force at tick ``t``."""
        t = np.asarray(t, dtype=np.float64)
        i = np.maximum(np.searchsorted(self.bp_tick, t, side="right") - 1, 0)
        return 6e7 / self.bp_tempo[i]

    # -- tempo / meter summaries ---------------------------------------------------------------------------
    def bpm_segments(self) -> list[tuple[float, float]]:
        """[(sec, bpm)] with consecutive equal tempi merged; the first entry is the tempo in force at t = 0."""
        segs: list[tuple[float, float]] = []
        for s, b in zip(self.bp_sec, 6e7 / self.bp_tempo):
            if not segs or abs(b - segs[-1][1]) > 1e-9 * max(b, 1.0):
                segs.append((float(s), float(b)))
        return segs

    def n_tempo_values(self) -> int:
        """Distinct consecutive tempo regimes that are in force while the file plays (1 = constant tempo)."""
        segs = [s for s in self.bpm_segments() if s[0] < self.end_sec]
        return max(len(segs), 1)

    def n_tempo_in(self, t0: float, t1: float) -> int:
        """Number of tempo regimes touched by the tick interval [t0, t1)."""
        i0 = max(np.searchsorted(self.bp_tick, t0, side="right") - 1, 0)
        i1 = max(np.searchsorted(self.bp_tick, t1, side="left"), i0 + 1)
        tempi = self.bp_tempo[i0:i1]
        return 1 + int(np.sum(np.abs(np.diff(tempi)) > 0)) if len(tempi) else 1

    def meter_segments(self) -> list[tuple[float, float, int, int]]:
        """[(start_tick, end_tick, num, den)]: each segment restarts the bar count at its start."""
        out = []
        for j, (t0, n, d) in enumerate(self.meters):
            t1 = self.meters[j + 1][0] if j + 1 < len(self.meters) else self.end_tick
            if t1 > t0:
                out.append((float(t0), float(t1), n, d))
        return out or [(0.0, float(self.end_tick), 4, 4)]

    def bar_ticks(self, num: int, den: int) -> float:
        return self.tpb * 4.0 / den * num

    def downbeats(self, horizon_s: float) -> np.ndarray:
        """True downbeat times (s) up to ``horizon_s`` (the audit's reference implementation)."""
        h_tick = float(self.sec2tick(horizon_s))
        parts = []
        for j, (t0, n, d) in enumerate(self.meters):
            t1 = self.meters[j + 1][0] if j + 1 < len(self.meters) else h_tick
            if t1 <= t0:
                continue
            bt = self.bar_ticks(n, d)
            cnt = int(math.ceil((t1 - t0) / bt - 1e-9))
            if cnt > 3_000_000:
                raise ValueError("too many bars")
            parts.append(t0 + np.arange(cnt, dtype=np.float64) * bt)
        return self.tick2sec(np.concatenate(parts))


def bar_windows(
    tm: TickMap,
    total_s: float,
    n_bars: int = 4,
    meter: tuple[int, int] = (4, 4),
) -> tuple[list[BarWindow], dict]:
    """Back-to-back windows of ``n_bars`` true bars, all in ``meter`` (4/4), none containing a meter change.

    Windows tile every constant-meter segment from the segment's own first bar (a meter change restarts the bar
    count, so the music restarts there too); a window must end no later than ``total_s`` (the last onset of the
    song, as in the old builder), so the incomplete tail is not a window.  Tempo may change inside a window.

    Returns ``(windows, accounting)``; accounting counts, per song,
    ``bars_by_meter`` (bars incl. a cut last bar, "N/D" -> int),
    ``cand_other_meter`` (n_bars-bar windows that would fit in segments of another meter),
    ``cand_meter_cut_bars`` (whole bars left over before a meter change in a ``meter`` segment: bars, not windows),
    ``cand`` (windows returned) and ``incomplete_tail`` (1 if the last segment is a ``meter`` one: its remainder is
    too short for a window, as in the old builder's audit).
    """
    acc = {"bars_by_meter": {}, "cand_other_meter": 0, "cand_meter_cut_bars": 0, "cand": 0, "incomplete_tail": 0}
    out: list[BarWindow] = []
    segs = tm.meter_segments()
    bars_before = 0
    for si, (t0, t1, n, d) in enumerate(segs):
        bt = tm.bar_ticks(n, d)
        total_bars = int(math.ceil((t1 - t0) / bt - 1e-9))
        key = f"{n}/{d}"
        acc["bars_by_meter"][key] = acc["bars_by_meter"].get(key, 0) + total_bars
        last = si == len(segs) - 1
        whole = int(math.floor((t1 - t0) / bt + 1e-9))
        if (n, d) != meter:
            acc["cand_other_meter"] += whole // n_bars
            bars_before += total_bars
            continue
        j = 0
        while j + n_bars <= whole:
            a, b = t0 + j * bt, t0 + (j + n_bars) * bt
            s_end = float(tm.tick2sec(b))
            if s_end > total_s + 1e-6:
                break
            out.append(BarWindow(bars_before + j, a, b, float(tm.tick2sec(a)), s_end, bt, meter))
            j += n_bars
        if last:
            acc["incomplete_tail"] = 1
        else:
            acc["cand_meter_cut_bars"] += whole - j
        bars_before += total_bars
    acc["cand"] = len(out)
    return out, acc


def grid_alignment(tm: TickMap, hit_ticks: np.ndarray, tol: float = 0.25) -> tuple[int, int]:
    """(n aligned, n hits): drum onsets within ``tol`` of a step of the 12-steps-per-quarter grid, in musical time.

    The grid points are ``t0 + k * tpb / 12`` ticks, ``t0`` = the first tick of the hit's meter segment (its bar
    line), and a hit is aligned when it is within ``tol`` of a step from the nearest grid point (= the step centre,
    see ``grid.py``).  Distances are measured in ticks, so tempo changes do not matter.
    """
    hit_ticks = np.asarray(hit_ticks, dtype=np.float64)
    if hit_ticks.size == 0:
        return 0, 0
    starts = np.array([m[0] for m in tm.meters], dtype=np.float64)
    t0 = starts[np.maximum(np.searchsorted(starts, hit_ticks, side="right") - 1, 0)]
    x = (hit_ticks - t0) / (tm.tpb / STEPS_PER_QUARTER)
    d = np.abs(x - np.rint(x))
    return int(np.sum(d <= tol + 1e-9)), int(hit_ticks.size)
