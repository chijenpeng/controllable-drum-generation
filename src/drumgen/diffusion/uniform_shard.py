"""Grid shard that lets the masked model run on evaluation windows of the earlier data cut, which may not be 4/4.

A window [start, end] of a validation.jsonl row is read as 4 bars of 4/4, i.e. 192 equal steps over [start, end]
(centred convention, shift 0.5: step k centred on grid point k, step_s[k] = start + (k - 0.5) * dt). Accompaniment
features come from the raw MIDI notes inside the window (grid.acc_features), the reference drum grid from the raw MIDI
drum hits (grid.encode_window), tags from the row. beat_s: --beat-mode bpm (60 / row bpm for all 4 bars, used for the
reported numbers) or window ((end - start) / 16, sensitivity check).

    python scripts/diffusion/build_uniform_shard.py --segments <validation.jsonl> --out <dir> \\
        --reference-windows eval_sets/reference_match_val150.json
    python scripts/diffusion/build_uniform_shard.py --segments <validation.jsonl> --out <dir> \\
        --tag-control-windows eval_sets/tag_control/windows.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import mido
import numpy as np

from drumgen.data.barlines import TickMap
from drumgen.data.grid import STEPS_PER_QUARTER, NoteTable, T, encode_window, kit_hits, parse_notes
from drumgen.paths import DATA_DIR

SHIFT = 0.5


class UniformTickMap:
    """A grid in which seconds are the 'ticks' and one step lasts ``dt``."""

    def __init__(self, dt: float):
        self.tpb = dt * STEPS_PER_QUARTER

    def tick2sec(self, t):
        return np.asarray(t, dtype=np.float64)


def song_notes(path: str) -> NoteTable:
    mid = mido.MidiFile(path)
    tm = TickMap(mid)
    n = parse_notes(mid, tm)
    return NoteTable(tm.tick2sec(n.on_tick), tm.tick2sec(n.off_tick), n.instr, n.pitch, n.vel)


def build_window(notes, hits, start: float, end: float, bpm: float, beat_mode: str) -> dict:
    dt = (end - start) / T
    win = SimpleNamespace(start_tick=start, bar_ticks=(end - start) / 4)
    g = encode_window(hits, notes, UniformTickMap(dt), win, SHIFT)
    if beat_mode == "bpm":
        g["beat_s"] = np.full(4, 60.0 / bpm, dtype=np.float32)
    return g


def select_rows(rows: list[dict], reference: str | None, tag_control: str | None) -> list[tuple[int, int | None]]:
    """[(row index, tag-control window number or None)] of the frozen windows."""
    if reference:
        return [(w["index"], None) for w in json.loads(Path(reference).read_text())["windows"]]
    by_song: dict = {}
    for i, r in enumerate(rows):
        by_song.setdefault(r["song_id"], []).append(i)
    out = []
    for w in json.loads(Path(tag_control).read_text()):
        found = [
            i
            for i in by_song[w["song_id"]]
            if abs(rows[i]["start"] - w["start"]) < 1e-3 and abs(rows[i]["end"] - w["end"]) < 1e-3
        ]
        if len(found) != 1:
            raise SystemExit(f"window not found exactly once in the segments: {w}")
        out.append((found[0], w["window"]))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", required=True, help="validation.jsonl of the earlier cut")
    ap.add_argument("--midi-root", default=str(DATA_DIR / "raw" / "gigamidi" / "val300"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--beat-mode", choices=("bpm", "window"), default="bpm")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--reference-windows", help="reference_match_val150.json")
    g.add_argument("--tag-control-windows", help="tag_control/windows.json")
    a = ap.parse_args(argv)
    with open(a.segments) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    selected = select_rows(rows, a.reference_windows, a.tag_control_windows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache: dict = {}
    grids, side = [], []
    for idx, window in selected:
        r = rows[idx]
        sid = r["song_id"]
        if sid not in cache:
            notes = song_notes(str(Path(a.midi_root) / f"{sid}.mid"))
            cache = {sid: (notes, kit_hits(notes))}
        notes, hits = cache[sid]
        grid = build_window(notes, hits, r["start"], r["end"], r["bpm"], a.beat_mode)
        grids.append(grid)
        side.append(
            {
                "song_id": sid,
                "split": "validation",
                "bar_index": 0,
                "start_s": r["start"],
                "end_s": r["end"],
                "bpm_window": r["bpm"],
                "tags": r["tags"],
                "shift": SHIFT,
                "ar_line": idx,
                "time_signature": r["time_signature"],
                "tag_control_window": window,
                "n_hits_grid": grid["n_hits"],
                "n_drum_events_ar": len(r["drums"]) // 3,
            }
        )
    np.savez(
        out / "uniform_0000.npz",
        **{k: np.stack([g[k] for g in grids]) for k in ("hit", "vel", "off", "acc", "step_s", "beat_s")},
    )
    with open(out / "uniform_0000.jsonl", "w") as f:
        f.writelines(json.dumps(s) + "\n" for s in side)
    print(
        f"{len(grids)} windows -> {out} (beat_mode {a.beat_mode}); non-4/4 rows: "
        f"{sum(s['time_signature'] != '4/4' for s in side)}"
    )
