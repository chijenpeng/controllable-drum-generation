"""Slakh2100 (MIDI-only redux) reader.

Expected layout (as in the Zenodo release and its HF MIDI-only mirrors)::

    <root>/{train,validation,test,omitted}/TrackXXXXX/
        metadata.yaml          # stems: S00: {inst_class, program_num, is_drum, ...}
        all_src.mid            # original Lakh file (tempo map, time signature)
        MIDI/S00.mid ...       # one file per stem

Each stem is tokenized separately and assigned the instrument from
``metadata.yaml`` (``program_num``, or 128 for drums), then all stems are merged
into one AMT event stream.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from drumgen.ar.vocab import DRUM_INSTR
from drumgen.data.drum_map import canonicalize
from drumgen.data.midi_io import (
    MidiMeta,
    merge_events,
    midi_to_events,
    normalize_drum_durations,
    read_midi_meta,
)

log = logging.getLogger(__name__)

SPLITS = ("train", "validation", "test")


@dataclass
class Stem:
    name: str
    inst_class: str
    program: int  # AMT instrument index: GM program or 128 for drums
    is_drum: bool
    n_notes: int


@dataclass
class Song:
    id: str
    split: str
    uuid: str
    bpm: float
    time_signature: str
    n_tempo_changes: int
    length_seconds: float
    stems: list[Stem]
    events: list[int]  # merged, sorted AMT events (all instruments)
    instr_classes: dict[int, str] = field(default_factory=dict)  # program -> inst_class

    @property
    def has_drums(self) -> bool:
        return any(s.is_drum for s in self.stems)

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("events")
        d["n_events"] = len(self.events) // 3
        return d


def iter_track_dirs(root: str | Path, splits=SPLITS, include_omitted: bool = False):
    """Yield ``(split, track_dir)`` for every track directory under ``root``."""
    root = Path(root)
    wanted = list(splits) + (["omitted"] if include_omitted else [])
    for split in wanted:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for track_dir in sorted(split_dir.iterdir()):
            if (track_dir / "metadata.yaml").is_file():
                yield split, track_dir


def load_song(
    track_dir: str | Path,
    split: str,
    drum_duration_ticks: int | None = None,
    drum_map: dict[int, int] | None = None,
    kit_table: dict[int, str] | None = None,
    kit_fixed_velocity: int | None = None,
) -> Song | None:
    """Load one Slakh track; returns ``None`` if it has no usable drum stem."""
    track_dir = Path(track_dir)
    meta = yaml.safe_load((track_dir / "metadata.yaml").read_text())
    stems_meta = meta.get("stems", {})

    stems: list[Stem] = []
    parts: list[list[int]] = []
    instr_classes: dict[int, str] = {}
    for name, sm in sorted(stems_meta.items()):
        midi_path = track_dir / "MIDI" / f"{name}.mid"
        if not sm.get("midi_saved", True) or not midi_path.is_file():
            continue
        is_drum = bool(sm.get("is_drum", False))
        program = DRUM_INSTR if is_drum else int(sm.get("program_num", 0))
        try:
            events = midi_to_events(
                midi_path, instrument=program, kit_table=kit_table, kit_fixed_velocity=kit_fixed_velocity
            )
        except Exception as e:  # noqa: BLE001  corrupt stem: skip but keep the song
            log.warning("skipping stem %s/%s: %s", track_dir.name, name, e)
            continue
        if not events:
            continue
        stems.append(Stem(name, str(sm.get("inst_class", "Unknown")), program, is_drum, len(events) // 3))
        instr_classes.setdefault(program, str(sm.get("inst_class", "Unknown")))
        parts.append(events)

    if not any(s.is_drum for s in stems) or len(stems) < 2:
        return None

    events = merge_events(parts)
    if drum_map:
        events = canonicalize(events, drum_map)
    if drum_duration_ticks is not None:
        events = normalize_drum_durations(events, drum_duration_ticks)

    src = track_dir / "all_src.mid"
    mm: MidiMeta = read_midi_meta(src if src.is_file() else track_dir / "MIDI" / f"{stems[0].name}.mid")
    return Song(
        id=track_dir.name,
        split=split,
        uuid=str(meta.get("UUID", "")),
        bpm=mm.bpm,
        time_signature=mm.time_signature,
        n_tempo_changes=mm.n_tempo_changes,
        length_seconds=mm.length_seconds,
        stems=stems,
        events=events,
        instr_classes=instr_classes,
    )
