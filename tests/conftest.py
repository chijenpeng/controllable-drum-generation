"""Shared fixtures: a tiny synthetic Slakh-like track written with mido."""

from __future__ import annotations

from pathlib import Path

import mido
import pytest
import yaml


def _write_stem(path: Path, channel: int, program: int, notes: list[tuple[float, float, int]], bpm: float = 120.0):
    """notes: (onset_s, duration_s, pitch).  Writes a single-track type-0 file."""
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr.append(mido.Message("program_change", channel=channel, program=program, time=0))
    spb = 60.0 / bpm
    evs = []
    for on, dur, pitch in notes:
        evs.append((on, "note_on", pitch))
        evs.append((on + dur, "note_off", pitch))
    evs.sort(key=lambda e: (e[0], e[1] == "note_on"))
    t_prev = 0.0
    for t, kind, pitch in evs:
        dt = round((t - t_prev) / spb * 480)
        tr.append(mido.Message(kind, channel=channel, note=pitch, velocity=90 if kind == "note_on" else 0, time=dt))
        t_prev = t
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(str(path))


@pytest.fixture
def synthetic_slakh(tmp_path: Path) -> Path:
    """30 s song: drums (kick/snare/hh), bass, piano."""
    root = tmp_path / "slakh"
    track = root / "train" / "Track00001"
    (track / "MIDI").mkdir(parents=True)
    drums = []
    for bar in range(15):  # 2 s per bar at 120 bpm
        t0 = bar * 2.0
        drums += [(t0, 0.1, 36), (t0 + 1.0, 0.1, 38), (t0 + 0.5, 0.5, 36)]
        drums += [(t0 + i * 0.25, 0.05, 42) for i in range(8)]
    bass = [(bar * 2.0, 1.8, 40 + (bar % 4)) for bar in range(15)]
    piano = [(bar * 2.0 + 0.5 * k, 0.4, 60 + 2 * k) for bar in range(15) for k in range(4)]
    _write_stem(track / "MIDI" / "S00.mid", 9, 0, drums)
    _write_stem(track / "MIDI" / "S01.mid", 0, 33, bass)
    _write_stem(track / "MIDI" / "S02.mid", 1, 0, piano)
    _write_stem(track / "all_src.mid", 0, 0, bass)  # only used for tempo / meter
    meta = {
        "UUID": "deadbeef",
        "stems": {
            "S00": {"inst_class": "Drums", "program_num": 128, "is_drum": True, "midi_saved": True},
            "S01": {"inst_class": "Bass", "program_num": 33, "is_drum": False, "midi_saved": True},
            "S02": {"inst_class": "Piano", "program_num": 0, "is_drum": False, "midi_saved": True},
        },
    }
    (track / "metadata.yaml").write_text(yaml.safe_dump(meta))
    return root
