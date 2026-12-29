"""Canonical drum-pitch mapping shared by every dataset.

Datasets do not agree on drum note numbers: Slakh/Lakh files use General MIDI
but freely mix *Acoustic Bass Drum* (35) with *Bass Drum 1* (36) and
*Electric Snare* (40) with *Acoustic Snare* (38); the Groove MIDI Dataset was
recorded on a Roland TD-11 and uses non-GM numbers for edge/rim articulations
(22 = closed hi-hat edge, 26 = open hi-hat edge, 58 = floor-tom rim, ...).

``canonicalize`` folds these onto one GM kit so that the same token always
means the same drum regardless of the source.  Articulations that GM itself
distinguishes (side stick 37, pedal hi-hat 44, ride bell 53, tom rims) and
auxiliary percussion (tambourine 54, shakers, ...) are kept unchanged.
"""

from __future__ import annotations

from drumgen.ar.vocab import DRUM_INSTR, MAX_PITCH, NOTE_OFFSET, note_instrument, note_pitch

#: Source pitch -> canonical GM pitch.  Anything not listed maps to itself.
CANONICAL_DRUM_MAP: dict[int, int] = {
    35: 36,  # Acoustic Bass Drum -> Bass Drum 1
    40: 38,  # Electric Snare -> Acoustic Snare
    22: 42,  # GMD closed hi-hat (edge) -> Closed Hi-Hat
    26: 46,  # GMD open hi-hat (edge) -> Open Hi-Hat
    58: 43,  # GMD floor-tom rim -> High Floor Tom
    55: 49,  # Splash / crash edge -> Crash Cymbal 1
    52: 57,  # China / crash-2 edge -> Crash Cymbal 2
    59: 51,  # Ride edge -> Ride Cymbal 1
}

#: Groove MIDI Dataset (Roland TD-11) pitch -> description, for reference.
GMD_PITCHES: dict[int, str] = {
    36: "kick",
    38: "snare head",
    40: "snare rim",
    37: "snare x-stick",
    48: "tom 1",
    50: "tom 1 rim",
    45: "tom 2",
    47: "tom 2 rim",
    43: "tom 3 head",
    58: "tom 3 rim",
    46: "hh open bow",
    26: "hh open edge",
    42: "hh closed bow",
    22: "hh closed edge",
    44: "hh pedal",
    49: "crash 1 bow",
    55: "crash 1 edge",
    57: "crash 2 bow",
    52: "crash 2 edge",
    51: "ride bow",
    59: "ride edge",
    53: "ride bell",
}

DRUM_MAPS: dict[str, dict[int, int]] = {"canonical": CANONICAL_DRUM_MAP, "none": {}}


def map_pitch(pitch: int, table: dict[int, int] = CANONICAL_DRUM_MAP) -> int:
    return table.get(pitch, pitch)


def canonicalize(events: list[int], table: dict[int, int] = CANONICAL_DRUM_MAP) -> list[int]:
    """Apply the pitch map to every drum note token of an AMT event list."""
    if not table:
        return list(events)
    out = list(events)
    for i in range(2, len(out), 3):
        n = out[i]
        if n >= NOTE_OFFSET and note_instrument(n) == DRUM_INSTR:
            p = note_pitch(n)
            q = table.get(p, p)
            if q != p:
                out[i] = NOTE_OFFSET + DRUM_INSTR * MAX_PITCH + q
    return out
