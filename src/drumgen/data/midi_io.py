"""MIDI loading helpers built on the ``anticipation`` tokenizer.

The AMT representation encodes every note as ``(onset, duration, instrument×pitch)``
at 10 ms resolution.  Two things are added here on top of the library:

* an instrument override, so a stem file can be assigned the instrument listed in
  dataset metadata instead of whatever ``program_change`` it happens to carry;
* optional **drum-duration normalisation**: percussion hits are transients, so
  their note-off time carries almost no musical information.  Fixing all drum
  durations to one value removes a nuisance variable the model would otherwise
  have to learn (see ``docs/data_format.md``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import mido
from anticipation import ops
from anticipation.convert import (
    compound_to_events,
    compound_to_midi,
    events_to_compound,
    midi_to_compound,
)

from drumgen.ar.vocab import (
    DRUM_INSTR,
    DUR_OFFSET,
    MAX_DUR,
    NOTE_OFFSET,
    note_instrument,
)
from drumgen.data import drum_kit

COMPOUND_SIZE = 5  # (time, duration, pitch, instrument, velocity)
DEFAULT_DRUM_VELOCITY = 120
DEFAULT_OTHER_VELOCITY = 90


@dataclass
class MidiMeta:
    """Tempo / meter information read from a MIDI file."""

    bpm: float
    time_signature: str
    n_tempo_changes: int
    length_seconds: float


def read_midi_meta(path: str | Path) -> MidiMeta:
    """Return the first tempo and time signature of a MIDI file (defaults 120 bpm, 4/4)."""
    mid = mido.MidiFile(str(path))
    bpm, ts, n_tempo = None, None, 0
    for track in mid.tracks:
        for msg in track:
            if msg.type == "set_tempo":
                n_tempo += 1
                if bpm is None:
                    bpm = mido.tempo2bpm(msg.tempo)
            elif msg.type == "time_signature" and ts is None:
                ts = f"{msg.numerator}/{msg.denominator}"
    return MidiMeta(
        bpm=round(bpm if bpm is not None else 120.0, 1),
        time_signature=ts or "4/4",
        n_tempo_changes=n_tempo,
        length_seconds=mid.length,
    )


def midi_to_events(
    path: str | Path,
    instrument: int | None = None,
    kit_table: dict[int, str] | None = None,
    kit_fixed_velocity: int | None = None,
) -> list[int]:
    """Tokenize one MIDI file into AMT events, optionally forcing the instrument.

    ``instrument`` is an AMT instrument index (0–127 GM program, 128 = drums).
    When given, every note in the file is assigned to it regardless of the
    ``program_change`` messages or channel in the file.

    ``kit_table`` (e.g. ``drum_kit.SOURCE_TO_ART``) re-encodes drum notes as
    kit articulation × velocity-layer ids *before* velocity is discarded, and
    drops drum pitches that are not part of the kit.
    """
    compound = midi_to_compound(str(path))
    if instrument is not None:
        compound[3::COMPOUND_SIZE] = [instrument] * (len(compound) // COMPOUND_SIZE)
    if kit_table is not None:
        compound = drum_kit.compound_to_kit(compound, kit_table, fixed_velocity=kit_fixed_velocity)
    if not compound:
        return []
    return compound_to_events(compound)


def normalize_drum_durations(events: list[int], duration_ticks: int) -> list[int]:
    """Set the duration of every drum event to ``duration_ticks`` (10 ms units)."""
    if not 0 <= duration_ticks < MAX_DUR:
        raise ValueError(f"duration_ticks must be in [0, {MAX_DUR}), got {duration_ticks}")
    out = list(events)
    for i in range(2, len(out), 3):
        if out[i] >= NOTE_OFFSET and note_instrument(out[i]) == DRUM_INSTR:
            out[i - 1] = DUR_OFFSET + duration_ticks
    return out


def merge_events(parts: Iterable[list[int]]) -> list[int]:
    """Concatenate event lists from several stems and sort them by onset."""
    merged: list[int] = []
    for p in parts:
        merged.extend(p)
    return ops.sort(merged)


def split_drums(events: list[int]) -> tuple[list[int], list[int]]:
    """Split a sorted event list into ``(drum_events, other_events)``."""
    drums, others = [], []
    for t, d, n in zip(events[0::3], events[1::3], events[2::3]):
        (drums if note_instrument(n) == DRUM_INSTR else others).extend([t, d, n])
    return drums, others


def events_to_midi(
    events: list[int],
    drum_velocity: int = DEFAULT_DRUM_VELOCITY,
    other_velocity: int = DEFAULT_OTHER_VELOCITY,
    kit: bool = False,
    kit_layer_velocities: tuple[int, int, int, int] | None = None,
) -> mido.MidiFile:
    """Render AMT events to MIDI.

    AMT tokens carry no velocity, so plain drum notes get ``drum_velocity``
    (default 120) and other instruments ``other_velocity``.  With ``kit=True``
    drum notes are kit ids (see :mod:`drum_kit`) and are decoded to their
    General MIDI pitch and layer velocity.  ``kit_layer_velocities`` can
    override the four rendered layer values without changing model tokens.
    """
    if not events:
        return mido.MidiFile()
    compound = events_to_compound(events)
    for i in range(0, len(compound), COMPOUND_SIZE):
        if compound[i + 3] == DRUM_INSTR:
            if kit and drum_kit.is_kit_slot(compound[i + 2]):
                slot = compound[i + 2]
                compound[i + 2], compound[i + 4] = drum_kit.decode_hit(slot)
                if kit_layer_velocities is not None:
                    compound[i + 4] = kit_layer_velocities[drum_kit.decode_slot(slot)[1]]
            else:
                compound[i + 4] = drum_velocity
        else:
            compound[i + 4] = other_velocity
    return compound_to_midi(compound)
