from drumgen.ar.vocab import DRUM_INSTR, DUR_OFFSET, TIME_OFFSET, make_note
from drumgen.data import drum_kit as dk
from drumgen.data.controls import control_tags, drum_features
from drumgen.data.prompt import format_prompt


def _hit(t, art, layer=2):
    return [TIME_OFFSET + round(t * 100), DUR_OFFSET + 1, make_note(DRUM_INSTR, dk.slot(art, layer))]


def _rock_bar(t0, beat=0.5, hh="hh_closed_edge", sub=2):
    ev = []
    for b in range(4):
        for k in range(sub):
            ev += _hit(t0 + b * beat + k * beat / sub, hh, 1)
    ev += _hit(t0, "kick", 3) + _hit(t0 + 2 * beat, "kick", 3)
    ev += _hit(t0 + beat, "snare", 3) + _hit(t0 + 3 * beat, "snare", 3)
    return ev


def test_control_tags_rock_groove():
    ev = []
    for bar in range(8):
        ev += _rock_bar(bar * 2.0)
    tags = control_tags(ev, bpm=120, time_signature="4/4", duration_s=16)
    assert tags["timekeeper"] == "hihat" and tags["subdivision"] == "8th" and tags["feel"] == "normal"
    assert tags["fills"] == 1 and tags["crashes"] == 1
    f = drum_features(ev, bpm=120, time_signature="4/4", duration_s=16)
    assert abs(f["density"] - 12 / 4) < 1e-6  # 12 hits per bar / 4 beats


def test_control_tags_half_time_ride_fill():
    ev = []
    for bar in range(8):
        t0 = bar * 2.0
        for k in range(4):
            ev += _hit(t0 + k * 0.5, "ride_bow", 2)
        ev += _hit(t0, "kick", 3) + _hit(t0 + 1.0, "snare", 3)  # backbeat on 3
        if bar == 7:
            ev += (
                _hit(t0 + 1.5, "tom1", 3)
                + _hit(t0 + 1.625, "tom2", 3)
                + _hit(t0 + 1.75, "tom3", 3)
                + _hit(t0 + 1.875, "crash1_edge", 3)
            )
    tags = control_tags(ev, bpm=120, time_signature="4/4", duration_s=16)
    assert tags["timekeeper"] == "ride" and tags["feel"] == "half-time" and tags["fills"] == 2 and tags["crashes"] == 2
    p = format_prompt(tempo=120, tags=tags)
    assert '"feel": "half-time"' in p and '"density": ' in p
