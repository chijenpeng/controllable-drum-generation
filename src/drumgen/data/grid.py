"""Window <-> drum grid (docs/grid_format.md): 48 steps per 4/4 bar, 4 bars = 192 steps per window.

One window = 22 articulations x 192 steps of ``hit`` / ``vel`` (layer 0..3) / ``off`` (micro-timing bin 0..7) plus the
accompaniment features ``acc`` (56 per step) and the absolute step times ``step_s`` (193) / ``beat_s`` (4).

Step quantization is done in *ticks* (musical time): a hit at tick ``t`` of a window starting on tick ``t0`` is at the
fractional step ``x = (t - t0) / step_ticks``, ``step_ticks = ticks_per_beat / 12``, so a tempo change inside the
window moves the step times but not the step a note belongs to.

**Step convention (``shift``).**  ``docs/grid_format.md`` puts ``step_s[0]`` at the window start and the step *centre*
half a step later (``SHIFT_DOC = 0.0``, the default here).  That puts every metrical position (beats, 8ths, 16ths,
triplets: all whole steps from the bar line) on a step BOUNDARY: a hit that is a hair early sits in ``(k-1, bin 7)``
and one that is exactly on the grid in ``(k, bin 0)``, and ``step`` is not the metrical position of the hit.  With
``shift = SHIFT_CENTRED = 0.5`` the metrical position ``k`` is the *centre* of step ``k``: the boundaries are moved half
a step earlier, ``step_s[k] = time(grid point k - 0.5)``, so ``step_s[192]`` is half a step before the window end,
step ``k`` of a bar is exactly position ``k`` of 48 and a quantized hit lands in bin 4.  All formulas of the doc (bin,
export) are unchanged; only the anchor of ``step_s`` differs.  ``scripts/data/recut_build.py`` writes both
(``grid/`` = doc, ``grid_centred/``).
"""

from __future__ import annotations

from dataclasses import dataclass

import mido
import numpy as np

from drumgen.data import drum_kit
from drumgen.data.barlines import STEPS_PER_QUARTER, BarWindow, TickMap

N_ART = len(drum_kit.ARTICULATIONS)  # 22
STEPS_PER_BAR = 48
N_BARS = 4
T = STEPS_PER_BAR * N_BARS  # 192
N_BINS = 8
N_ACC = 56
SHIFT_DOC = 0.0
SHIFT_CENTRED = 0.5
SHIFT = SHIFT_DOC
_EPS = 1e-6  # breaks float ties on a bin edge the same way for every hit (quantized hits -> bin 0 / bin 4)
MAX_DUR_S = 9.99  # AMT caps a duration at MAX_DUR - 1 ticks of 10 ms
UNKNOWN_DUR_S = 0.25  # AMT's duration for a note without note-off

GRID_KEYS = ("hit", "vel", "off", "acc", "step_s", "beat_s")


# --------------------------------------------------------------------------------------------------------------
# notes of a file, on the same clock and with the same instrument rules as anticipation.midi_to_compound
# --------------------------------------------------------------------------------------------------------------
@dataclass
class NoteTable:
    on_tick: np.ndarray  # float64
    off_tick: np.ndarray  # float64 (note-off tick, or the tick 0.25 s after the onset when there is none)
    instr: np.ndarray  # int16: 0-127 GM program, 128 = drums (channel 10)
    pitch: np.ndarray  # int16
    vel: np.ndarray  # int16

    def __len__(self) -> int:
        return len(self.on_tick)


def parse_notes(mid: mido.MidiFile, tm: TickMap) -> NoteTable:
    """Every note of the file with exact ticks; instruments as ``midi_to_compound`` (program_change per channel)."""
    on_t, off_t, ins, pit, vel = [], [], [], [], []
    open_notes: dict[tuple[int, int, int], list[int]] = {}
    programs: dict[int, int] = {}
    tick = 0
    for msg in mido.merge_tracks(mid.tracks):
        tick += msg.time
        mt = msg.type
        if mt == "program_change":
            programs[msg.channel] = msg.program
        elif mt in ("note_on", "note_off"):
            instr = 128 if msg.channel == 9 else programs.get(msg.channel, 0)
            key = (instr, msg.note, msg.channel)
            if mt == "note_on" and msg.velocity > 0:
                open_notes.setdefault(key, []).append(len(on_t))
                on_t.append(tick)
                off_t.append(-1)
                ins.append(instr)
                pit.append(msg.note)
                vel.append(msg.velocity)
            else:
                q = open_notes.get(key)
                if q:
                    off_t[q.pop(0)] = tick
    on = np.asarray(on_t, dtype=np.float64)
    off = np.asarray(off_t, dtype=np.float64)
    on_s = tm.tick2sec(on)
    known = off >= 0
    off_s = np.where(known, tm.tick2sec(np.maximum(off, 0)), on_s + UNKNOWN_DUR_S)  # AMT: no note-off -> 0.25 s
    cap = on_s + MAX_DUR_S  # AMT: duration < 10 s
    off = np.where(known & (off_s <= cap), off, tm.sec2tick(np.minimum(off_s, cap)))
    return NoteTable(
        on,
        np.maximum(off, on),
        np.asarray(ins, dtype=np.int16),
        np.asarray(pit, dtype=np.int16),
        np.asarray(vel, dtype=np.int16),
    )


@dataclass
class HitTable:
    tick: np.ndarray  # float64
    art: np.ndarray  # int16, index into drum_kit.ARTICULATIONS
    layer: np.ndarray  # int16, 0..3
    vel: np.ndarray  # int16, raw velocity (the louder hit wins a collision)


def kit_hits(notes: NoteTable, table: dict[int, str] = drum_kit.SOURCE_TO_ART) -> HitTable:
    """Drum notes mapped onto the kit exactly as ``drum_kit.compound_to_kit`` does (other pitches are dropped)."""
    keep, art, layer = [], [], []
    for i in np.flatnonzero(notes.instr == 128):
        s = drum_kit.encode_hit(int(notes.pitch[i]), int(notes.vel[i]), table)
        if s is None:
            continue
        keep.append(i)
        art.append(s // drum_kit.N_LAYERS)
        layer.append(s % drum_kit.N_LAYERS)
    keep = np.asarray(keep, dtype=np.int64)
    return HitTable(
        notes.on_tick[keep], np.asarray(art, dtype=np.int16), np.asarray(layer, dtype=np.int16), notes.vel[keep]
    )


# --------------------------------------------------------------------------------------------------------------
# window -> grid
# --------------------------------------------------------------------------------------------------------------
def step_ticks_of(tm: TickMap) -> float:
    return tm.tpb / STEPS_PER_QUARTER


def step_times(tm: TickMap, win: BarWindow, shift: float = SHIFT) -> np.ndarray:
    """``step_s`` [193]: absolute time of every step boundary; step k is centred on grid point ``k - shift + 0.5``."""
    st = step_ticks_of(tm)
    return tm.tick2sec(win.start_tick + (np.arange(T + 1) - shift) * st)


def beat_times(tm: TickMap, win: BarWindow) -> np.ndarray:
    """``beat_s`` [4]: local quarter-note length (s) at the start of each bar."""
    b0 = win.start_tick + np.arange(N_BARS) * win.bar_ticks
    return tm.tick2sec(b0 + tm.tpb) - tm.tick2sec(b0)


def quantize(tick: np.ndarray, win: BarWindow, tm: TickMap, shift: float = SHIFT):
    """(step, bin, inside) of hits at ``tick``: step = floor(x + shift), bin = floor(frac * 8); inside = step in [0,
    T)."""
    u = (np.asarray(tick, dtype=np.float64) - win.start_tick) / step_ticks_of(tm) + shift + _EPS
    k = np.floor(u).astype(np.int64)
    b = np.clip(np.floor((u - k) * N_BINS), 0, N_BINS - 1).astype(np.int64)
    return k, b, (k >= 0) & (k < T)


def encode_window(hits: HitTable, notes: NoteTable, tm: TickMap, win: BarWindow, shift: float = SHIFT) -> dict:
    """The six arrays of one window plus ``n_hits`` / ``n_collisions`` (hits of the window, hits lost to a
    collision)."""
    hit = np.zeros((T, N_ART), dtype=np.uint8)
    vel = np.zeros((T, N_ART), dtype=np.uint8)
    off = np.zeros((T, N_ART), dtype=np.int8)
    best = np.full((T, N_ART), -1, dtype=np.int16)
    k, b, inside = quantize(hits.tick, win, tm, shift)
    n_hits = n_coll = 0
    for i in np.flatnonzero(inside):
        s, a = int(k[i]), int(hits.art[i])
        n_hits += 1
        if hit[s, a]:
            n_coll += 1
            if hits.vel[i] <= best[s, a]:
                continue  # keep the louder one (the first wins a tie)
        hit[s, a] = 1
        vel[s, a] = hits.layer[i]
        off[s, a] = b[i]
        best[s, a] = hits.vel[i]
    return {
        "hit": hit,
        "vel": vel,
        "off": off,
        "acc": acc_features(notes, tm, win, shift),
        "step_s": step_times(tm, win, shift).astype(np.float32),
        "beat_s": beat_times(tm, win).astype(np.float32),
        "n_hits": n_hits,
        "n_collisions": n_coll,
    }


def acc_features(notes: NoteTable, tm: TickMap, win: BarWindow, shift: float = SHIFT) -> np.ndarray:
    """[T, 56] accompaniment features of all non-drum notes (onset counts / sustain per GM family, pitch classes)."""
    out = np.zeros((T, N_ACC), dtype=np.uint8)
    sel = notes.instr != 128
    if not sel.any():
        return out
    st = step_ticks_of(tm)
    on_x = (notes.on_tick[sel] - win.start_tick) / st + shift
    off_x = (notes.off_tick[sel] - win.start_tick) / st + shift
    fam = (notes.instr[sel] // 8).astype(np.int64)
    pc = (notes.pitch[sel] % 12).astype(np.int64)
    near = (off_x > 0) & (on_x < T)
    on_x, off_x, fam, pc = on_x[near], off_x[near], fam[near], pc[near]
    if not len(on_x):
        return out
    k_on = np.floor(on_x + _EPS).astype(np.int64)
    k_lo = np.clip(k_on, 0, T - 1)
    k_hi = np.clip(np.maximum(np.ceil(off_x - _EPS).astype(np.int64) - 1, k_on), 0, T - 1)
    # onset counts per family (clipped to 3) and pitch-class onsets
    onset = (k_on >= 0) & (k_on < T)
    cnt = np.zeros((T, 16), dtype=np.int64)
    np.add.at(cnt, (k_on[onset], fam[onset]), 1)
    out[:, 0:16] = np.minimum(cnt, 3)
    out[k_on[onset], 32 + pc[onset]] = 1
    # sustain: difference arrays over the steps the note covers
    for col0, idx, width in ((16, fam, 16), (44, pc, 12)):
        diff = np.zeros((T + 1, width), dtype=np.int64)
        np.add.at(diff, (k_lo, idx), 1)
        np.add.at(diff, (k_hi + 1, idx), -1)
        out[:, col0 : col0 + width] = (np.cumsum(diff[:T], axis=0) > 0).astype(np.uint8)
    return out


# --------------------------------------------------------------------------------------------------------------
# grid -> hits (export)
# --------------------------------------------------------------------------------------------------------------
def decode_window(hit: np.ndarray, vel: np.ndarray, off: np.ndarray, step_s: np.ndarray, with_offsets: bool = True):
    """Export formula of the doc: ``time = step_s[k] + (off + 0.5) / 8 * (step_s[k+1] - step_s[k])``.

    Without offsets the hit is placed on the step centre ``step_s[k] + 0.5 * step``.  Returns (times, art, layer).
    """
    ks, arts = np.nonzero(hit)
    step_s = np.asarray(step_s, dtype=np.float64)
    width = step_s[ks + 1] - step_s[ks]
    frac = (off[ks, arts].astype(np.float64) + 0.5) / N_BINS if with_offsets else 0.5
    return step_s[ks] + frac * width, arts, vel[ks, arts].astype(np.int64)


def hits_to_events(times_rel_s: np.ndarray, arts: np.ndarray, layers: np.ndarray) -> list[int]:
    """AMT drum events (kit ids, duration 1 tick) from hit times relative to the window start, sorted by time."""
    from drumgen.ar.vocab import (
        DRUM_INSTR,
        DUR_OFFSET,
        MAX_PITCH,
        NOTE_OFFSET,
        TIME_OFFSET,
        TIME_RESOLUTION,
    )

    ticks = np.rint(np.asarray(times_rel_s) * TIME_RESOLUTION).astype(np.int64)
    order = np.argsort(ticks, kind="stable")
    ev: list[int] = []
    for i in order:
        if ticks[i] < 0:
            continue
        ev += [
            TIME_OFFSET + int(ticks[i]),
            DUR_OFFSET + 1,
            NOTE_OFFSET + DRUM_INSTR * MAX_PITCH + int(arts[i]) * drum_kit.N_LAYERS + int(layers[i]),
        ]
    return ev
