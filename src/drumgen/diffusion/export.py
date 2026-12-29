"""Grid -> MIDI / AMT kit events.

Hit time (docs/grid_format.md): ``step_s[k] + (off + 0.5) / 8 * (step_s[k+1] - step_s[k])``, so micro-timing keeps its
meaning under tempo changes. Velocity layer -> ``drum_kit.LAYER_VELOCITY``; articulation -> its GM pitch.

``scripts/eval/evaluate.py`` / ``metrics.py`` score AMT *event lists* (10 ms ticks, kit ids = articulation * 4 + layer),
not MIDI files: ``grid_to_events`` is the scoreable output; ``grid_to_midi`` is for listening (and rounds to 0.5 ms).
Times are relative to the window start, as the manifest rows of scripts/midillm/generate.py. With the docs convention
(``shift = 0``) the window start is ``step_s[0]``; with the centred grid (``shift = 0.5``, grid format v0.1)
``step_s[0]`` is half a step EARLIER than the window start, so the start is ``step_s[0] + shift * (step_s[1] -
step_s[0])``. Pass the shard's ``shift`` (``grid_shift`` of the masked config) or every time is half a step (~21 ms at
120 bpm) late. A hit up to half a step before the window start (centred grid) is placed at time 0.
"""

from __future__ import annotations

import mido
import numpy as np

from drumgen.ar.vocab import DRUM_INSTR, DUR_OFFSET, MAX_PITCH, NOTE_OFFSET, TIME_OFFSET, TIME_RESOLUTION
from drumgen.data import drum_kit

TICKS_PER_BEAT = 960  # with 120 bpm: 1920 ticks / s
NOTE_LEN_S = 0.01


def window_start(step_s, shift: float = 0.0) -> float:
    """Time of grid point 0 (the window start): ``step_s[0] + shift * step 0`` (grid format v0.1)."""
    step_s = np.asarray(step_s, dtype=np.float64)
    return float(step_s[0] + shift * (step_s[1] - step_s[0]))


def grid_notes(hit, vel, off, step_s, shift: float = 0.0) -> list[tuple[float, int, int]]:
    """(time in s relative to the window start, articulation index, velocity layer), sorted by time."""
    hit, vel, off, step_s = (np.asarray(x) for x in (hit, vel, off, step_s))
    k, a = np.nonzero(hit)
    t = step_s[k] + (off[k, a] + 0.5) / 8 * (step_s[k + 1] - step_s[k]) - window_start(step_s, shift)
    t = np.maximum(t, 0.0)
    order = np.lexsort((a, t))
    return [(float(t[i]), int(a[i]), int(vel[k[i], a[i]])) for i in order]


def grid_to_events(hit, vel, off, step_s, shift: float = 0.0) -> list[int]:
    """AMT kit events (time, duration, note) triplets, as ``metrics.Hits.from_events`` reads them."""
    ev: list[int] = []
    for t, a, layer in grid_notes(hit, vel, off, step_s, shift):
        ev += [
            TIME_OFFSET + round(t * TIME_RESOLUTION),
            DUR_OFFSET + 1,
            NOTE_OFFSET + DRUM_INSTR * MAX_PITCH + drum_kit.slot(drum_kit.ARTICULATIONS[a].name, layer),
        ]
    return ev


def grid_to_midi(hit, vel, off, step_s, shift: float = 0.0) -> mido.MidiFile:
    """Drum track (channel 10) at a fixed 120 bpm, so that ticks are seconds; absolute times follow step_s."""
    mid = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr += [mido.MetaMessage("set_tempo", tempo=500_000), mido.MetaMessage("time_signature", numerator=4, denominator=4)]
    per_s = 2 * TICKS_PER_BEAT
    msgs = []
    for t, a, layer in grid_notes(hit, vel, off, step_s, shift):
        pitch, velocity = drum_kit.ARTICULATIONS[a].gm_pitch, drum_kit.LAYER_VELOCITY[layer]
        on = round(t * per_s)
        msgs += [(on, 1, "note_on", pitch, velocity), (on + max(1, round(NOTE_LEN_S * per_s)), 0, "note_off", pitch, 0)]
    msgs.sort(key=lambda m: m[:2])
    last = 0
    for tick, _, kind, pitch, velocity in msgs:
        tr.append(mido.Message(kind, channel=9, note=pitch, velocity=velocity, time=tick - last))
        last = tick
    return mid
