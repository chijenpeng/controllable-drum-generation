"""Load songs from a plain directory of multitrack MIDI files.

Used for the Slakh2100 *original MIDI* release (``original_midis/TrackXXXXX.mid``)
and, later, for Lakh / GigaMIDI subsets.  Instruments come from the
``program_change`` messages in the file (drums = channel 10), and the prompt's
instrument classes are the General MIDI family names, which is exactly how
Slakh's ``inst_class`` labels are defined.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path

from drumgen.ar.vocab import DRUM_INSTR, note_instrument
from drumgen.data.drum_map import canonicalize
from drumgen.data.midi_io import (
    midi_to_events,
    normalize_drum_durations,
    read_midi_meta,
    split_drums,
)
from drumgen.data.slakh import Song, Stem

GM_FAMILIES = [
    "Piano",
    "Chromatic Percussion",
    "Organ",
    "Guitar",
    "Bass",
    "Strings",
    "Ensemble",
    "Brass",
    "Reed",
    "Pipe",
    "Synth Lead",
    "Synth Pad",
    "Synth Effects",
    "Ethnic",
    "Percussive",
    "Sound Effects",
]


def gm_family(program: int) -> str:
    """General MIDI family name for a program number (128 = Drums)."""
    if program == DRUM_INSTR:
        return "Drums"
    return GM_FAMILIES[min(max(program, 0), 127) // 8]


def slakh_split_from_name(name: str) -> str:
    """Original Slakh2100 split by track number (1–1500 train, 1501–1875 val, 1876–2100 test)."""
    m = re.search(r"(\d+)", name)
    if not m:
        return "train"
    n = int(m.group(1))
    if n <= 1500:
        return "train"
    if n <= 1875:
        return "validation"
    return "test"


def hash_split(name: str, val_frac: float = 0.05, test_frac: float = 0.05) -> str:
    """Deterministic split by filename hash (for datasets without official splits)."""
    import hashlib

    h = int(hashlib.md5(name.encode()).hexdigest(), 16) % 10_000 / 10_000
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "validation"
    return "train"


SPLIT_RULES: dict[str, Callable[[str], str]] = {
    "slakh": slakh_split_from_name,
    "hash": hash_split,
    "train": lambda _name: "train",  # whole directory -> one split
    "validation": lambda _name: "validation",
    "test": lambda _name: "test",
}


def iter_midi_files(root: str | Path, patterns: Iterable[str] = ("*.mid", "*.midi")) -> list[Path]:
    root = Path(root)
    files: list[Path] = []
    for pat in patterns:
        files.extend(root.rglob(pat))
    return sorted(set(files))


def load_song_from_midi(
    path: str | Path,
    split: str,
    drum_duration_ticks: int | None = None,
    drum_map: dict[int, int] | None = None,
    kit_table: dict[int, str] | None = None,
    kit_fixed_velocity: int | None = None,
) -> Song | None:
    """Tokenize a multitrack MIDI file into a :class:`Song`; ``None`` without drums or other tracks."""
    path = Path(path)
    events = midi_to_events(path, kit_table=kit_table, kit_fixed_velocity=kit_fixed_velocity)
    if drum_map:
        events = canonicalize(events, drum_map)
    if drum_duration_ticks is not None:
        events = normalize_drum_durations(events, drum_duration_ticks)
    drums, others = split_drums(events)
    if not drums or not others:
        return None
    counts: dict[int, int] = {}
    for n in others[2::3]:
        counts[note_instrument(n)] = counts.get(note_instrument(n), 0) + 1
    stems = [Stem(name="drums", inst_class="Drums", program=DRUM_INSTR, is_drum=True, n_notes=len(drums) // 3)]
    stems += [
        Stem(name=f"p{p}", inst_class=gm_family(p), program=p, is_drum=False, n_notes=c)
        for p, c in sorted(counts.items())
    ]
    meta = read_midi_meta(path)
    return Song(
        id=path.stem,
        split=split,
        uuid="",
        bpm=meta.bpm,
        time_signature=meta.time_signature,
        n_tempo_changes=meta.n_tempo_changes,
        length_seconds=meta.length_seconds,
        stems=stems,
        events=events,
        instr_classes={p: gm_family(p) for p in counts},
    )
