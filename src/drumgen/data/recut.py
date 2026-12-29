"""Re-cut one song on its TRUE 4/4 bar lines: AR training windows + drum grids from the same window list.

``process_song`` is the per-song worker of ``scripts/data/recut_build.py``; it reuses the old builder's content filters
(drum presence, ``max_events``, accompaniment reduction, ``min_*_events``), the tokenizer and the drum_labels tags, but
the windows come from ``barlines.bar_windows`` instead of ``k * 4 * bar_s`` of the first tempo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mido
import numpy as np

from drumgen.ar.vocab import (
    DRUM_INSTR,
    DUR_OFFSET,
    MAX_PITCH,
    NOTE_OFFSET,
    TIME_OFFSET,
    TIME_RESOLUTION,
)
from drumgen.data import drum_kit
from drumgen.data import drum_labels as dl
from drumgen.data.barlines import TickMap, bar_windows, grid_alignment
from drumgen.data.generic import load_song_from_midi
from drumgen.data.grid import (
    GRID_KEYS,
    N_BARS,
    SHIFT_CENTRED,
    SHIFT_DOC,
    encode_window,
    kit_hits,
    parse_notes,
)
from drumgen.data.segment import Segment, _group_by_instrument, reduce_accompaniment


@dataclass
class RecutConfig:
    max_events: int = 320
    min_drum_events: int = 8
    min_control_events: int = 8
    window_bars: int = N_BARS
    shifts: tuple[float, ...] = (SHIFT_DOC, SHIFT_CENTRED)  # grid conventions to encode; see data/grid.py
    tags: bool = True  # drum_labels tags on every kept window (needs pretty_midi, slow)
    grid: bool = True
    closed_end: bool = False  # keep onsets AT the window end like ops.clip (old filters; only for the cross-check)


def _cut_window(
    ev: np.ndarray, inst: np.ndarray, t_ticks: np.ndarray, s_tick: int, e_tick: int, closed_end: bool = False
):
    """ops.clip(..., clip_duration=True) + ops.translate(-s_tick) on a [N, 3] event array (order is kept).

    One deliberate difference: the window is half-open, ``s_tick <= t < e_tick``.  ``ops.clip`` also keeps an onset AT
    ``end``; on true bar lines quantized music puts the next bar's downbeat (kick, hi-hat, ...) exactly there, so
    nearly every window would end with the next window's first hits.
    """
    m = (t_ticks >= s_tick) & ((t_ticks <= e_tick) if closed_end else (t_ticks < e_tick))
    w = ev[m].copy()
    t = t_ticks[m]
    over = t + (w[:, 1] - DUR_OFFSET) - e_tick
    w[:, 1] -= np.maximum(over, 0)
    w[:, 0] -= s_tick
    drum = inst[m] == DRUM_INSTR
    return w[drum].reshape(-1).tolist(), w[~drum].reshape(-1).tolist()


def process_song(path: str, split: str, cfg: RecutConfig, genre: str | None = None) -> dict:
    """One MIDI file -> status, per-song audit row, AR segments, sidecar rows and stacked grid arrays."""
    song = load_song_from_midi(path, split, drum_duration_ticks=1, kit_table=drum_kit.SOURCE_TO_ART)
    if song is None:
        return {"track": path, "split": split, "status": "no_drums"}
    mid = mido.MidiFile(path)
    tm = TickMap(mid)
    row: dict = {
        "song_id": song.id,
        "split": split,
        "bpm_first": song.bpm,
        "ts_first": song.time_signature,
        "n_tempo_events": tm.n_tempo_events,
        "n_tempo_values": tm.n_tempo_values(),
        "meters": [f"{n}/{d}" for _, n, d in tm.meters],
        "end_s": round(tm.end_sec, 3),
    }
    row["tempo_changed"] = int(row["n_tempo_values"] > 1)
    row["meter_changed"] = int(len(tm.meters) > 1)
    for flag, reason in (
        (tm.tempo_conflict, "tempo_conflict"),
        (tm.ts_conflict, "ts_conflict"),
        (tm.bad_tempo, "bad_tempo"),
    ):
        if flag:
            row["quarantine"] = reason
            return {"track": path, "split": split, "status": f"quarantine:{reason}", "song": song.summary(), "row": row}
    notes = parse_notes(mid, tm)
    hits = kit_hits(notes)
    ev = np.asarray(song.events, dtype=np.int64).reshape(-1, 3)
    t_ticks = ev[:, 0] - TIME_OFFSET
    inst = (ev[:, 2] - NOTE_OFFSET) // MAX_PITCH
    total = float(t_ticks.max()) / TIME_RESOLUTION if len(ev) else 0.0
    # parity with the AMT tokens: same drum hits, same 10 ms ticks
    drum_t = t_ticks[inst == DRUM_INSTR]
    mine = np.rint(tm.tick2sec(hits.tick) * TIME_RESOLUTION)
    row["parity_n_ok"] = int(len(drum_t) == len(mine))
    row["parity_max_dt"] = int(np.abs(drum_t - mine).max()) if len(drum_t) == len(mine) and len(mine) else -1
    n_al, n_h = grid_alignment(tm, hits.tick)
    row.update(align_n=n_al, align_hits=n_h, align_score=(n_al / n_h) if n_h else None)

    windows, acc = bar_windows(tm, total, cfg.window_bars)
    audit = {
        "candidate": len(windows),
        "overflow_reduced": 0,
        "overflow_discarded": 0,
        "content_filtered": 0,
        "kept": 0,
    }
    segs: list[Segment] = []
    kept_wins = []
    for win in windows:
        s_tick, e_tick = round(win.start_s * TIME_RESOLUTION), round(win.end_s * TIME_RESOLUTION)
        drums, others = _cut_window(ev, inst, t_ticks, s_tick, e_tick, cfg.closed_end)
        if len(drums) // 3 > cfg.max_events:
            audit["overflow_discarded"] += 1
            continue
        if (len(drums) + len(others)) // 3 > cfg.max_events:
            others = reduce_accompaniment(others, song.instr_classes, cfg.max_events - len(drums) // 3)
            audit["overflow_reduced"] += 1
        if len(drums) // 3 >= cfg.min_drum_events and len(others) // 3 >= cfg.min_control_events:
            dur = win.end_s - win.start_s
            segs.append(
                Segment(
                    song_id=song.id,
                    split=split,
                    start=round(win.start_s, 3),
                    end=round(win.end_s, 3),
                    bpm=round(cfg.window_bars * 4 * 60.0 / dur, 1),
                    time_signature="4/4",
                    drums=drums,
                    controls=_group_by_instrument(others),
                    instr_classes=dict(song.instr_classes),
                    tags={},
                )
            )
            kept_wins.append(win)
            audit["kept"] += 1
        else:
            audit["content_filtered"] += 1
    sidecars: dict[float, list[dict]] = {}
    stacked: dict[float, dict] = {}
    if segs:
        if cfg.tags:
            sl = dl.song_labels(dl.load_song(path))
            for seg, win in zip(segs, kept_wins):
                tags = dl.window_labels_at(sl, win.start_s, win.end_s)
                seg.tags.update({k: (v.item() if hasattr(v, "item") else v) for k, v in tags.items() if v is not None})
        if genre:
            for seg in segs:
                seg.tags["genre"] = genre
        for shift in cfg.shifts if cfg.grid else ():
            side, grids = [], []
            for seg, win in zip(segs, kept_wins):
                g = encode_window(hits, notes, tm, win, shift)
                beat0 = float(tm.tick2sec(win.start_tick + tm.tpb) - tm.tick2sec(win.start_tick))
                side.append(
                    {
                        "song_id": song.id,
                        "split": split,
                        "bar_index": win.bar_index,
                        "start_s": float(win.start_s),
                        "end_s": float(win.end_s),
                        "bpm_local": 60.0 / beat0,
                        "bpm_window": seg.bpm,
                        "n_tempo_in_window": tm.n_tempo_in(win.start_tick, win.end_tick),
                        "tags": seg.tags,
                        "start_tick": win.start_tick,
                        "ticks_per_beat": tm.tpb,
                        "shift": shift,
                        "n_drum_events_ar": seg.n_drum_events,
                        "n_hits_grid": g["n_hits"],
                        "n_collisions": g["n_collisions"],
                    }
                )
                grids.append(g)
            sidecars[shift] = side
            stacked[shift] = {k: np.stack([g[k] for g in grids]) for k in GRID_KEYS}
    row.update(
        bars_by_meter=acc["bars_by_meter"],
        cand_other_meter=acc["cand_other_meter"],
        cand_meter_cut_bars=acc["cand_meter_cut_bars"],
        n_windows_kept=len(segs),
        **{f"w_{k}": v for k, v in audit.items()},
    )
    return {
        "track": path,
        "split": split,
        "status": "ok",
        "song": song.summary(),
        "row": row,
        "segments": segs,
        "sidecars": sidecars,
        "grids": stacked,
        "audit": audit,
        "accounting": acc,
    }


def write_shard(directory: Path, split: str, idx: int, arrays: dict, rows: list[dict]) -> None:
    """``{split}_{idx:04d}.npz`` (UNCOMPRESSED, so the masked-model loader can memory-map it) + ``.jsonl`` sidecar.

    Sidecar tags hold drum_labels values only (or are absent = NULL); the source genre moves to ``genre``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"{split}_{idx:04d}"
    np.savez(f"{stem}.npz", **arrays)
    with open(f"{stem}.jsonl", "w") as f:
        for r in rows:
            r = dict(r)
            tags = dict(r["tags"])
            r["genre"] = tags.pop("genre", r.get("genre"))  # kept when a shard is repacked
            r["tags"] = tags
            f.write(json.dumps(r, separators=(",", ":")) + "\n")


def low_align_songs(songs_recut: str | Path, min_align: float) -> set[str]:
    """song_ids with a known ``align_score`` below ``min_align`` (a missing / null score is kept)."""
    drop = set()
    with open(songs_recut) as f:
        for line in f:
            r = json.loads(line)
            if r.get("align_score") is not None and r["align_score"] < min_align:
                drop.add(r["song_id"])
    return drop
