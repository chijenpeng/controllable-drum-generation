from drumgen.ar.vocab import DRUM_INSTR, DUR_OFFSET, TIME_OFFSET, make_note, note_pitch
from drumgen.data.drum_map import CANONICAL_DRUM_MAP, canonicalize
from drumgen.data.midi_io import events_to_midi


def test_canonicalize_only_touches_drums():
    ev = [
        TIME_OFFSET,
        DUR_OFFSET + 1,
        make_note(DRUM_INSTR, 35),
        TIME_OFFSET,
        DUR_OFFSET + 1,
        make_note(DRUM_INSTR, 22),
        TIME_OFFSET,
        DUR_OFFSET + 50,
        make_note(33, 35),
    ]
    out = canonicalize(ev)
    assert [note_pitch(n) for n in out[2::3]] == [36, 42, 35]
    assert canonicalize(ev, {}) == ev
    assert all(v not in CANONICAL_DRUM_MAP for v in CANONICAL_DRUM_MAP.values())  # map is idempotent


def test_events_to_midi_velocity():
    ev = [TIME_OFFSET, DUR_OFFSET + 1, make_note(DRUM_INSTR, 36), TIME_OFFSET + 50, DUR_OFFSET + 40, make_note(33, 40)]
    mid = events_to_midi(ev, drum_velocity=120, other_velocity=90)
    vel = {}
    for tr in mid.tracks:
        for m in tr:
            if m.type == "note_on" and m.velocity > 0:
                vel[m.channel] = m.velocity
    assert vel[9] == 120 and [v for c, v in vel.items() if c != 9] == [90]
