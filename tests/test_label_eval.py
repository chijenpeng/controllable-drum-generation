"""Labelling generated drums with the drum_labels rules on the real beat grid (data/label_eval.py). No data needed."""

import logging

import mido
import numpy as np

from drumgen.ar.vocab import DRUM_INSTR, DUR_OFFSET, TIME_OFFSET, make_note
from drumgen.data import drum_kit
from drumgen.data import drum_labels as dl
from drumgen.data.label_eval import (
    WindowLabeler,
    constant_grid,
    events_to_hits,
    label_events,
    score_window,
    window_grid,
)

HH = [("hh_closed_edge", k) for k in range(0, 16, 2)]
A = [("kick", 0), ("kick", 8), ("snare", 4), ("snare", 12)] + HH  # rock beat
F = (
    [("kick", 0), ("snare", 4)]
    + HH[:4]
    + [("tom1", 8), ("tom1", 9), ("tom2", 10), ("tom2", 11), ("snare", 12), ("snare", 13), ("snare", 14), ("snare", 15)]
)  # fill, beats 3-4
GM = {"kick": 36, "snare": 38, "hh_closed_edge": 42, "tom1": 48, "tom2": 45, "crash1_edge": 49}
BAR_S = 2.0  # 4/4 at 120 bpm


def write_song(path, bars, meters=None):
    """A one-track file at 120 bpm; bars: lists of (articulation, 16th position). meters: beats per bar for each bar
    (x/4, default 4 everywhere); a time signature event is written where it changes."""
    mid = mido.MidiFile(type=0, ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    meters = meters or [4] * len(bars)
    evs, start = [], 0
    for i, (bar, num) in enumerate(zip(bars, meters)):
        if i == 0 or num != meters[i - 1]:
            evs.append((start, mido.MetaMessage("time_signature", numerator=num, denominator=4)))
        for art, k in bar:
            pitch = GM[art]
            evs += [
                (start + k * 120, mido.Message("note_on", channel=9, note=pitch, velocity=110 if pitch == 38 else 100)),
                (start + k * 120 + 10, mido.Message("note_off", channel=9, note=pitch, velocity=0)),
            ]
        start += num * 480
    last = 0
    for tick, msg in sorted(evs, key=lambda e: e[0]):
        tr.append(msg.copy(time=tick - last))
        last = tick
    mid.save(path)


def events_of(song, t0, t1):
    """Kit AMT events of the song's drum hits in [t0, t1), times relative to t0 (as a segment's drums)."""
    ev = []
    for h in song.hits:
        if t0 <= h.t < t1:
            ev += [
                TIME_OFFSET + round((h.t - t0) * 100),
                DUR_OFFSET + 1,
                make_note(DRUM_INSTR, drum_kit.slot(h.art, drum_kit.velocity_layer(h.vel))),
            ]
    return ev


SONG = [A] * 7 + [F] + [A] * 6 + [F] + [A] * 5  # 20 bars (40 s), a fill at bars 7 and 14


def test_events_become_hits_with_the_layer_back():
    ev = [
        TIME_OFFSET + 150,
        DUR_OFFSET + 1,
        make_note(DRUM_INSTR, drum_kit.slot("snare", 2)),
        TIME_OFFSET + 50,
        DUR_OFFSET + 1,
        make_note(DRUM_INSTR, drum_kit.slot("hh_open_bow", 0)),
        TIME_OFFSET + 60,
        DUR_OFFSET + 1,
        make_note(DRUM_INSTR, 120),  # not a kit id
        TIME_OFFSET + 70,
        DUR_OFFSET + 1,
        make_note(33, 40),
    ]  # not a drum
    hits = events_to_hits(ev)
    assert [(h.art, h.role, dl.layer(h.vel)) for h in hits] == [("hh_open_bow", "ohh", 0), ("snare", "snare", 2)]
    assert [h.t for h in hits] == [0.5, 1.5]


def test_window_grid_shifts_and_keeps_the_meter_in_force():
    song = dl.Song("x", [], np.arange(0, 20, 2.0), np.arange(0, 20, 0.5), [(0.0, 4, 4), (8.0, 3, 4)], 20.0)
    g = window_grid(song, 5.0, 12.0)  # bars 4..12 overlap; the bar that holds 5.0 starts at 4.0
    assert g["downbeats"].tolist() == [-1.0, 1.0, 3.0, 5.0, 7.0]  # 4, 6, 8, 10, 12 shifted by 5
    assert g["ts_changes"] == [(-5.0, 4, 4), (3.0, 3, 4)]
    assert g["beats"][0] == -1.0 and g["beats"][-1] == 7.0
    g = window_grid(song, 4.0, 8.0)  # on the bar lines: no bar before the window, the end bar is the one after
    assert g["downbeats"].tolist() == [0.0, 2.0, 4.0]
    g = window_grid(song, 16.0, 30.0)  # past the end of the file: the grid just stops
    assert (
        g["downbeats"].tolist() == [0.0, 2.0]
        and window_grid(dl.Song("x", [], np.zeros(0), np.zeros(0), [], 0.0), 0, 5)["kind"] == "midi"
    )
    c = constant_grid(7.0, 120, "3/4")
    assert (
        c["downbeats"][:3].tolist() == [0.0, 1.5, 3.0] and c["ts_changes"] == [(0.0, 3, 4)] and c["kind"] == "constant"
    )


def test_reference_drums_get_their_in_song_tags(tmp_path):
    write_song(str(tmp_path / "abc.mid"), SONG)
    song = dl.load_song(str(tmp_path / "abc.mid"))
    sl = dl.song_labels(song)
    labeler = WindowLabeler(tmp_path)
    for t0, t1 in [(0.0, 20.0), (10.0, 30.0), (20.0, 40.0), (11.0, 31.0)]:  # the last one is half a bar off the lines
        got = labeler.label(
            events_of(song, t0, t1), song_id="abc", start=t0, duration_s=t1 - t0, bpm=120, time_signature="4/4"
        )
        assert got == dl.window_labels_at(sl, t0, t1), (t0, t1)
        assert labeler.last_grid == "midi"
    first = labeler.label(
        events_of(song, 0, 20), song_id="abc", start=0.0, duration_s=20.0, bpm=120, time_signature="4/4"
    )
    assert first == {
        "groove": "straight",
        "fills": 2,
        "density": 2,
        "intensity": 5,
        "crashes": 1,  # 1 fill in 10 bars
        "timekeeper": "hihat",
        "subdivision": "8th",
        "feel": "normal",
    }


def test_a_window_starting_mid_song_counts_only_its_own_bars(tmp_path):
    write_song(str(tmp_path / "abc.mid"), SONG)
    song = dl.load_song(str(tmp_path / "abc.mid"))
    labeler = WindowLabeler(tmp_path)
    kw = {"song_id": "abc", "bpm": 120, "time_signature": "4/4"}
    # bars 10..19 hold the fill of bar 14 only (1 of 10 bars: up to 15% -> 2); bars 0..4 hold none (-> 1)
    assert labeler.label(events_of(song, 20, 40), start=20.0, duration_s=20.0, **kw)["fills"] == 2
    assert labeler.label(events_of(song, 0, 10), start=0.0, duration_s=10.0, **kw)["fills"] == 1
    # a 5-bar window cannot show the song's groove (it needs 8 classified bars): the ceiling effect, not an error
    short = labeler.label(events_of(song, 0, 10), start=0.0, duration_s=10.0, **kw)
    in_song = dl.window_labels_at(dl.song_labels(song), 0.0, 10.0)
    assert in_song["groove"] == "straight" and short["groove"] is None
    assert {k: v for k, v in short.items() if k != "groove"} == {k: v for k, v in in_song.items() if k != "groove"}


def test_no_midi_root_or_missing_file_falls_back_to_a_constant_grid_with_a_warning(tmp_path, caplog):
    write_song(str(tmp_path / "abc.mid"), SONG)
    song = dl.load_song(str(tmp_path / "abc.mid"))
    ev = events_of(song, 0, 20)
    kw = {"start": 0.0, "duration_s": 20.0, "bpm": 120, "time_signature": "4/4"}
    with caplog.at_level(logging.WARNING, logger="label_eval"):
        none_root = WindowLabeler(None)
        assert "constant grid" in caplog.text
        constant = none_root.label(ev, song_id="abc", **kw)
        assert none_root.last_grid == "constant"
        caplog.clear()
        missing = WindowLabeler(tmp_path)
        assert missing.label(ev, song_id="nope", **kw) == constant and missing.last_grid == "constant"
        assert "nope" in caplog.text
        n = len(caplog.records)
        missing.label(ev, song_id="nope", **kw)
        assert len(caplog.records) == n  # once per song
    # a song that really is constant 120 bpm 4/4 gets the same tags on either grid
    assert constant == WindowLabeler(tmp_path).label(ev, song_id="abc", **kw)


def test_scores_count_a_realized_none_as_a_miss_and_report_the_ceiling(tmp_path):
    write_song(str(tmp_path / "abc.mid"), SONG)
    song = dl.load_song(str(tmp_path / "abc.mid"))
    ref = events_of(song, 0, 20)
    labeler = WindowLabeler(tmp_path)
    kw = {"song_id": "abc", "start": 0.0, "duration_s": 20.0, "bpm": 120, "time_signature": "4/4"}
    realized = labeler.label(ref, **kw)
    requested = {"density": 4, "crashes": 1, "groove": "straight", "timekeeper": "ride", "genre": "rock"}
    s = score_window(requested, ref, ref, labeler, **kw)
    assert s["match_groove"] == s["ceiling_groove"] == 1.0  # the reference is its own best case
    assert s["match_timekeeper"] == s["ceiling_timekeeper"] == 0.0
    assert s["absdiff_density"] == s["ceiling_absdiff_density"] == abs(realized["density"] - 4)
    assert "absdiff_groove" not in s and "match_genre" not in s  # strings have no distance; not a control
    # silent drums: no value for density / groove / timekeeper (a miss), but crashes counts a bar without crash as 1
    empty = score_window(requested, [], ref, labeler, **kw)
    assert empty["match_density"] == empty["match_groove"] == empty["match_timekeeper"] == 0.0
    assert empty["match_crashes"] == 1.0 and "absdiff_density" not in empty and empty["ceiling_groove"] == 1.0
    assert label_events([], window_grid(song, 0.0, 20.0), 20.0)["density"] is None
    assert score_window({"genre": "rock"}, ref, ref, labeler, **kw) == {}  # nothing requested that is a control
    assert "ceiling_groove" not in score_window(requested, ref, None, labeler, **kw)  # no reference drums


def test_windows_across_a_meter_change_follow_the_real_bars(tmp_path):
    waltz = [("kick", 0), ("snare", 4), ("snare", 8)] + [
        ("hh_closed_edge", k) for k in range(0, 12, 2)
    ]  # 3/4: 12 slots
    bars = [A] * 6 + [waltz] * 8
    write_song(str(tmp_path / "w.mid"), bars, meters=[4] * 6 + [3] * 8)
    song = dl.load_song(str(tmp_path / "w.mid"))
    assert song.ts_changes[-1][1:] == (3, 4) and len(song.downbeats) == 14
    labeler = WindowLabeler(tmp_path)
    t0 = float(song.downbeats[4])  # two 4/4 bars, then 3/4
    t1 = float(song.downbeats[13])
    kw = {"song_id": "w", "bpm": 120, "time_signature": "4/4"}
    g = window_grid(song, t0, t1)
    assert [c[1:] for c in g["ts_changes"]] == [(4, 4), (3, 4)] and g["ts_changes"][0][0] == -t0
    got = labeler.label(events_of(song, t0, t1), start=t0, duration_s=t1 - t0, **kw)
    assert got == dl.window_labels_at(dl.song_labels(song), t0, t1)
    # a constant 4/4 grid would cut the 3/4 bars wrongly; the real grid reads the waltz as 8th-note hi-hats
    # on a 3/4 grid
    assert labeler.last_grid == "midi" and got["subdivision"] == "8th" and got["density"] is not None
