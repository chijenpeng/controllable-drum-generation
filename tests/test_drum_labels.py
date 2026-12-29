"""Hand-made checks of drum_labels.py. No data needed: python test_drum_labels.py (or pytest)."""

import os
import tempfile

import mido
import numpy as np

from drumgen.data import drum_labels as dl

HH = [("hh_closed_edge", k) for k in range(0, 16, 2)]
A = [("kick", 0), ("kick", 8), ("snare", 4), ("snare", 12)] + HH  # rock beat
F = (
    [("kick", 0), ("snare", 4)]
    + HH[:4]
    + [("tom1", 8), ("tom1", 9), ("tom2", 10), ("tom2", 11), ("snare", 12), ("snare", 13), ("snare", 14), ("snare", 15)]
)  # fill, beats 3-4
C = [
    ("kick", 0),
    ("kick", 8),
    ("kick", 11),
    ("snare", 4),
    ("snare", 10),
    ("snare", 12),
    ("snare", 13),
    ("snare", 14),
] + HH  # another groove


def song_of(bars, bpm=120.0, num=4, den=4, pushed=(), end=None):
    """bars: per bar a list of (articulation, 16th position[, velocity]); positions may be fractions (triplets).
    pushed: (bar, articulation) hits 20 ms before that bar."""
    bar_s = 60.0 / bpm * 4 / den * num
    n_slots = round(num * 16 / den)
    hits = [
        dl.Hit(
            i * bar_s + x[1] * bar_s / n_slots,
            x[0],
            dl.role(x[0]),
            x[2] if len(x) > 2 else 110 if x[0] == "snare" else 100,
        )
        for i, bar in enumerate(bars)
        for x in bar
    ]
    hits += [dl.Hit(i * bar_s - 0.02, art, dl.role(art), 100) for i, art in pushed]
    hits.sort(key=lambda h: h.t)
    beat_s = 60.0 / bpm * 4 / den
    beats = np.arange(round(len(bars) * bar_s / beat_s)) * beat_s
    return dl.Song(
        "hand-made",
        hits,
        np.arange(len(bars)) * bar_s,
        beats,
        [(0.0, num, den)],
        end if end is not None else len(bars) * bar_s,
    )


def fill_labels(bars):
    return [r["label"] for r in dl.fill_analysis(dl.bars_of(song_of(bars)))]


def tags_of(bars, **kw):
    return dl.window_labels(dl.song_labels(song_of(bars, **kw)), 0, len(bars))


def test_reader_like_repo():
    """Tempo on track 1 (not track 0) and zero-length drum notes, as some files write them: read like the repo."""

    def write(path, with_bass):
        mid = mido.MidiFile(type=1, ticks_per_beat=480)
        meta, tempo, drums = mido.MidiTrack(), mido.MidiTrack(), mido.MidiTrack()
        meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        tempo.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(100), time=0))
        for k in range(32):  # 4 bars of 8th-note hi-hats, every note-off on the note-on's tick
            drums.append(mido.Message("note_on", channel=9, note=42, velocity=90, time=0 if k == 0 else 240))
            drums.append(mido.Message("note_off", channel=9, note=42, velocity=0, time=0))
        mid.tracks += [meta, tempo, drums]
        if with_bass:  # a bass note to 9.525 s, past the last hi-hat (9.3 s)
            bass = mido.MidiTrack()
            bass.append(mido.Message("note_on", channel=0, note=40, velocity=80, time=0))
            bass.append(mido.Message("note_off", channel=0, note=40, velocity=0, time=480 * 16 - 120))
            mid.tracks.append(bass)
        mid.save(path)

    with tempfile.TemporaryDirectory() as d:
        for with_bass in (True, False):
            path = os.path.join(d, f"t{with_bass}.mid")
            write(path, with_bass)
            song = dl.load_song(path)
            assert len(song.hits) == 32  # pretty_midi alone keeps none of these notes
            assert abs(song.hits[2].t - 0.6) < 1e-6  # 100 bpm from track 1: 3rd 8th note at 0.6 s, not 0.5
            assert abs(song.downbeats[1] - 2.4) < 1e-6
            bars = dl.bars_of(song)  # without bass the beat grid still reaches the last hit
            assert [b.n_hits for b in bars] == [8, 8, 8, 8]


def test_fill_rules():
    assert fill_labels([A] * 4 + [F] + [A] * 4)[4] == "fill"
    assert fill_labels([A] * 4 + [F] * 2 + [A] * 4)[4:6] == ["fill", "fill"]  # two fills: both start on beat 3
    assert fill_labels([A] * 4 + [C] * 3 + [A] * 4)[4:7] == ["none"] * 3  # a short new groove
    small = A + [("snare", 11), ("snare", 15), ("tom1", 15)]  # a small fill on top of the groove
    assert fill_labels([A] * 4 + [small] + [A] * 3)[4] == "fill"
    assert fill_labels([F] + [A] * 6)[0] == "none"  # the drums come in


def test_fill_exceptions():
    kick = A + [("kick", 11), ("kick", 14), ("kick", 15)]  # only the kick changes
    res = dl.fill_analysis(dl.bars_of(song_of([A] * 4 + [kick] + [A] * 3)))[4]
    assert (res["label"], res["why"]) == ("none", "kick variation")
    b1 = A + [("snare", 13), ("snare", 14), ("tom1", 14), ("tom2", 15)]  # A with a small fill
    b2 = b1 + [("kick", 2)]  # nearly the same bar again
    res = dl.fill_analysis(dl.bars_of(song_of([A, A, b1, A, b2, A, b2, A, A, A])))
    assert res[4]["label"] == "fill" and (res[6]["label"], res[6]["why"]) == ("none", "A B A B groove")


def test_windows_in_seconds():
    sl = dl.song_labels(song_of([A] * 8 + [F] + [A] * 3, bpm=100))  # bars of 2.4 s, fill in bar 9 (19.2-21.6 s)
    assert dl.window_labels_at(sl, 0, 20.5)["fills"] == 1  # bar 9 is cut: its fill is outside the window
    assert dl.window_labels_at(sl, 0, 21.6)["fills"] == 2  # 1 fill in 9 bars
    assert [i1 - i0 for i0, i1 in dl.bar_windows(sl["bars"])] == [8, 8]
    sl = dl.song_labels(song_of([A] * 3 + [F] * 2 + [A] * 7))  # bars of 2 s, fills in bars 4 and 5 (6-10 s)
    assert dl.window_labels_at(sl, 6.002, 26.002)["fills"] == 3  # 2 ms late: still starts with bar 4; 2 of 9 bars
    assert dl.window_labels_at(sl, 6.3, 26.3)["fills"] == 3  # off the bar line: the fill still counts
    assert dl.window_labels_at(sl, 7.6, 27.6)["fills"] == 2  # starts after bar 4's last beat: only bar 5


def test_bars():
    bars = dl.bars_of(song_of([A] * 4 + [[("kick", 0), ("snare", 4)] + HH[:4]], end=8.85))  # ends after beat 2
    assert round(bars[-1].end - bars[-1].start, 3) == 2.0 and bars[-1].slots["snare"] == {4}
    bars = dl.bars_of(song_of([A] * 6, pushed=[(3, "crash1_edge")]))  # crash 20 ms early
    assert bars[2].counts["crash"] == 0 and bars[3].counts["crash"] == 1


def test_timekeeper():
    two = dl.bars_of(song_of([[("kick", 0), ("snare", 8), ("tom1", 0), ("tom1", 8)]] * 4, num=2, den=2))
    assert dl.timekeeper_of_bar(two[1]) == "none"  # 2/2 has 4 beats: 2 tom hits are not enough
    twelve = dl.bars_of(
        song_of([[("kick", 0), ("snare", 12)] + [("crash1_edge", k) for k in (0, 6, 12, 18)]] * 4, num=12, den=8)
    )
    assert dl.timekeeper_of_bar(twelve[1]) == "crash"  # a crash on every dotted quarter
    both = dl.bars_of(
        song_of(
            [
                [("kick", 0), ("snare", 4), ("snare", 12)]
                + [(a, k) for a in ("crash1_edge", "crash2_edge") for k in (0, 8)]
            ]
            * 4
        )
    )
    assert dl.timekeeper_of_bar(both[1]) == "none"  # 4 crash hits on only 2 positions
    assert dl.majority(["none"] * 4 + ["hihat"] * 4, 0, 8, dl.TK_VALUES) == "hihat"
    toms = A[:4] + [("tom3", k) for k in range(0, 16, 2)]  # floor tom on 8th notes, no hi-hat
    tags = tags_of([toms] * 8)
    assert tags["timekeeper"] == "tom" and tags["subdivision"] == "8th" and tags["fills"] == 1


def test_crashes():
    def level(n):  # n accent crashes in 8 bars, on beat 1 of bars 1, 3, 5
        return tags_of([A + ([("crash1_edge", 0)] if i < 2 * n and i % 2 == 0 else []) for i in range(8)])["crashes"]

    assert [level(0), level(1), level(2), level(3)] == [1, 2, 2, 3]  # none / up to 1 per 4 bars / more
    riding = A[:4] + [("crash1_edge", k) for k in range(0, 16, 2)]  # the crash keeps time
    tags = tags_of([riding] * 8)
    assert tags["timekeeper"] == "crash" and tags["crashes"] == 1 and tags["subdivision"] == "8th"


def test_grooves():
    late = 8 / 3  # the last triplet 8th of a beat, in 16th positions
    shuffle = A[:4] + [("hh_closed_edge", 4 * b + x) for b in range(4) for x in (0, late)]
    assert dl.song_labels(song_of([shuffle] * 8))["groove"] == "shuffle"
    swing = (
        [("kick", 0), ("snare", 4), ("snare", 12), ("hh_pedal", 4), ("hh_pedal", 12)]
        + [("ride_bow", 4 * b) for b in range(4)]
        + [("ride_bow", 4 * b + late) for b in (1, 3)]
    )  # jazz ride
    assert dl.song_labels(song_of([swing] * 8))["groove"] == "swing"
    compound = [("kick", 0), ("snare", 12)] + [("hh_closed_edge", k) for k in range(0, 24, 2)]  # 12/8
    tags = tags_of([compound] * 8, num=12, den=8)
    assert tags["groove"] == "triplet" and tags["subdivision"] is None


def test_feel():
    half = [("kick", 0), ("snare", 8, 110), ("snare", 3, 40), ("snare", 14, 40)] + HH  # backbeat on 3 + ghosts
    assert tags_of([half] * 8)["feel"] == "half-time"  # the ghost notes do not count
    assert tags_of([A] * 8)["feel"] == "normal"


def test_window_tags():
    tags = tags_of([A] * 8)
    assert tags["groove"] == "straight" and tags["fills"] == 1 and tags["density"] == 2
    assert tags["timekeeper"] == "hihat" and tags["subdivision"] == "8th" and tags["feel"] == "normal"
    assert tags["crashes"] == 1
    rng = np.random.default_rng(0)  # no bar repeats another: fills cannot be judged
    rand = [
        [(a, int(k)) for a in ("kick", "snare", "tom1") for k in rng.choice(16, 5, replace=False)] + HH
        for _ in range(8)
    ]
    assert tags_of(rand)["fills"] is None


def test_json_serializable_with_numpy_end():
    import json

    song = song_of([A, A, A, A, A, A, A, F])
    song.end = np.float64(song.end)
    song.ts_changes = [(0.0, 4, 4), (float(song.downbeats[-1]), 2, 4)]
    sl = dl.song_labels(song)
    tags = dl.window_labels_at(sl, 0.0, float(song.end))
    assert json.dumps(tags)
    for v in tags.values():
        assert not isinstance(v, np.generic)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
