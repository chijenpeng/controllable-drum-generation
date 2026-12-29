"""True bar lines, window cutting and the drum grid on synthetic MIDI (no data needed)."""

from __future__ import annotations

import json
from pathlib import Path

import mido
import numpy as np
import pytest

from drumgen.data import drum_kit
from drumgen.data.barlines import TickMap, bar_windows, grid_alignment
from drumgen.data.grid import (
    SHIFT_CENTRED,
    SHIFT_DOC,
    T,
    decode_window,
    encode_window,
    hits_to_events,
    kit_hits,
    parse_notes,
    step_times,
)
from drumgen.data.recut import RecutConfig, process_song

TPB = 480
BAR = 4 * TPB
KICK, SNARE, HH = 36, 38, 42


def write_midi(path: Path, tempos=(), sigs=(), drums=(), piano=(), tpb=TPB, extra_tracks=()):
    """tempos: (tick, bpm); sigs: (tick, num, den); drums / piano: (tick, pitch[, velocity]) note-ons."""
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    meta = mido.MidiTrack()
    ev = [(t, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(b))) for t, b in tempos]
    ev += [(t, 1, mido.MetaMessage("time_signature", numerator=n, denominator=d)) for t, n, d in sigs]
    _append(meta, ev)
    mid.tracks.append(meta)
    for ch, notes, prog in ((9, drums, None), (0, piano, 0)):
        tr = mido.MidiTrack()
        ev = []
        if prog is not None:
            ev.append((0, -1, mido.Message("program_change", channel=ch, program=prog)))
        for n in notes:
            t, p = n[0], n[1]
            v = n[2] if len(n) > 2 else 100
            ev.append((t, 1, mido.Message("note_on", channel=ch, note=p, velocity=v)))
            ev.append((t + 60, 0, mido.Message("note_off", channel=ch, note=p, velocity=0)))
        _append(tr, ev)
        mid.tracks.append(tr)
    for tr_ev in extra_tracks:
        tr = mido.MidiTrack()
        _append(tr, tr_ev)
        mid.tracks.append(tr)
    mid.save(str(path))
    return mid


def _append(track, events):
    prev = 0
    for t, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
        track.append(msg.copy(time=t - prev))
        prev = t


def groove(n_bars, start_bar=0):
    """Kick on 1 and 3, snare on 2 and 4, 8th hi-hat; for the bars start_bar .. start_bar + n_bars - 1."""
    out = []
    for b in range(start_bar, start_bar + n_bars):
        for q in range(4):
            t = b * BAR + q * TPB
            out.append((t, KICK if q % 2 == 0 else SNARE))
        out += [(b * BAR + k * TPB // 2, HH) for k in range(8)]
    return out


def piano(n_bars, start_bar=0):
    return [(b * BAR + q * TPB, 60 + q) for b in range(start_bar, start_bar + n_bars) for q in range(4)]


# --------------------------------------------------------------------------------------------------------------
def test_tempo_change_mid_song(tmp_path):
    """4/4 at 120 bpm for 5 bars, then 90 bpm: bars at 0,2,..,10 then every 2.667 s; windows follow the real bars."""
    p = tmp_path / "a.mid"
    write_midi(p, tempos=[(0, 120), (5 * BAR, 90)], drums=groove(17), piano=piano(17))
    tm = TickMap(mido.MidiFile(str(p)))
    d = tm.downbeats(30)
    assert np.allclose(d[:8], [0, 2, 4, 6, 8, 10, 10 + 8 / 3, 10 + 16 / 3], atol=1e-9)
    wins, acc = bar_windows(tm, total_s=40.0)
    assert [w.bar_index for w in wins] == [0, 4, 8, 12]
    assert wins[0].start_s == 0 and wins[0].end_s == pytest.approx(8.0)
    assert wins[1].start_s == pytest.approx(8.0) and wins[1].end_s == pytest.approx(10 + 8 / 3 * 3)  # bar 8 starts at 8
    # every window starts exactly on a true downbeat and ends 4 true bars later
    allb = tm.downbeats(100)
    for w in wins:
        k = int(np.argmin(np.abs(allb - w.start_s)))
        assert abs(allb[k] - w.start_s) < 1e-9 and abs(allb[k + 4] - w.end_s) < 1e-9


def test_tempo_change_mid_window(tmp_path):
    """Tempo 120 -> 60 half-way through bar 2: that window is kept, step times follow the tempo map."""
    p = tmp_path / "b.mid"
    write_midi(p, tempos=[(0, 120), (2 * BAR + BAR // 2, 60)], drums=groove(8), piano=piano(8))
    tm = TickMap(mido.MidiFile(str(p)))
    assert np.allclose(tm.downbeats(40)[:5], [0, 2, 4, 7, 11])
    wins, _ = bar_windows(tm, total_s=100.0)
    w = wins[0]
    assert w.start_s == 0 and w.end_s == pytest.approx(11.0)  # bars 0..3 end at the 5th downbeat (t = 11 s)
    assert tm.n_tempo_in(w.start_tick, w.end_tick) == 2
    ss = step_times(tm, w, shift=0.0)
    assert ss[0] == pytest.approx(0) and ss[T] == pytest.approx(11.0)
    # first half of the window is at 120 bpm (bar = 2 s = 48 steps of 41.67 ms)
    assert ss[48] == pytest.approx(2.0)
    assert np.all(np.diff(ss) > 0)
    assert ss[96 + 24] == pytest.approx(5.0)  # the tempo change, half-way through bar 2
    assert (ss[120 + 1] - ss[120]) == pytest.approx(4 / 48)  # a step at 60 bpm lasts 83.3 ms
    # the same window through process_song: local bpm at the start is 120, the window's mean tempo is 16 beats / 11 s
    r = process_song(str(p), "train", RecutConfig(tags=False))
    assert r["status"] == "ok"
    assert r["sidecars"][SHIFT_DOC][0]["bpm_local"] == pytest.approx(120.0)
    assert r["sidecars"][SHIFT_DOC][0]["n_tempo_in_window"] == 2
    assert r["segments"][0].bpm == pytest.approx(round(16 * 60 / 11, 1))


def test_meter_44_34_44(tmp_path):
    """8 bars of 4/4, 4 bars of 3/4, 8 bars of 4/4: no window touches the 3/4 bars, and the bar count restarts."""
    p = tmp_path / "c.mid"
    tick34 = 8 * BAR
    n34 = 4 * 3 * TPB
    drums = groove(8) + [(tick34 + b * 3 * TPB + q * TPB, KICK) for b in range(4) for q in range(3)]
    drums += [(tick34 + n34 + t, p_) for t, p_ in groove(9)]
    pn = (
        piano(8) + [(tick34 + q * TPB, 60) for q in range(12)] + [(tick34 + n34 + t, 60 + p_ % 5) for t, p_ in piano(9)]
    )
    write_midi(p, sigs=[(0, 4, 4), (tick34, 3, 4), (tick34 + n34, 4, 4)], drums=drums, piano=pn)
    tm = TickMap(mido.MidiFile(str(p)))
    wins, acc = bar_windows(tm, total_s=60.0)
    assert [w.bar_index for w in wins] == [0, 4, 12, 16]
    assert acc["bars_by_meter"] == {"4/4": 17, "3/4": 4}
    assert acc["cand_other_meter"] == 1
    for w in wins:
        assert w.meter == (4, 4) and w.end_tick - w.start_tick == 4 * BAR
    # the old assumption (4/4 from time 0, k * 8 s) puts bar 12 (t = 8*2 + 4*1.5 = 22 s) off the grid; ours is exact
    assert wins[2].start_s == pytest.approx(22.0)
    assert wins[2].start_tick == tick34 + n34


def test_no_tick0_tempo(tmp_path):
    """No tempo event at tick 0 (MIDI default 120 bpm until the first event, here 60 bpm after 2 bars)."""
    p = tmp_path / "d.mid"
    write_midi(p, tempos=[(2 * BAR, 60)], drums=groove(8), piano=piano(8))
    tm = TickMap(mido.MidiFile(str(p)))
    assert tm.bpm_at(0) == pytest.approx(120.0)
    assert np.allclose(tm.downbeats(30)[:5], [0, 2, 4, 8, 12])
    assert tm.n_tempo_values() == 2


def test_same_tick_conflicting_tempo_quarantines(tmp_path):
    p = tmp_path / "e.mid"
    write_midi(p, tempos=[(0, 120), (BAR, 100), (BAR, 140)], drums=groove(8), piano=piano(8))
    tm = TickMap(mido.MidiFile(str(p)))
    assert tm.tempo_conflict == 1
    r = process_song(str(p), "train", RecutConfig(tags=False))
    assert r["status"] == "quarantine:tempo_conflict"
    # the same value twice on one tick is NOT a conflict
    write_midi(p, tempos=[(0, 120), (BAR, 100), (BAR, 100)], drums=groove(8), piano=piano(8))
    assert TickMap(mido.MidiFile(str(p))).tempo_conflict == 0


def test_duplicate_time_signature_and_default(tmp_path):
    """A repeated 4/4 event does not restart the bars; a tempo track other than track 0 is read."""
    p = tmp_path / "f.mid"
    write_midi(
        p,
        sigs=[(0, 4, 4), (2 * BAR, 4, 4)],
        drums=groove(8),
        piano=piano(8),
        extra_tracks=[[(0, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(60)))]],
    )
    tm = TickMap(mido.MidiFile(str(p)))
    assert tm.meters == [(0, 4, 4)]
    assert tm.bpm_at(0) == pytest.approx(60.0)


# --------------------------------------------------------------------------------------------------------------
def make_window(tmp_path, tempos=((0, 120),), n_bars=9, **kw):
    p = tmp_path / "g.mid"
    drums = kw.pop("drums", groove(n_bars))
    write_midi(p, tempos=list(tempos), drums=drums, piano=piano(n_bars), **kw)
    mid = mido.MidiFile(str(p))
    tm = TickMap(mid)
    notes = parse_notes(mid, tm)
    wins, _ = bar_windows(tm, total_s=1e3)
    return tm, notes, kit_hits(notes), wins


def test_grid_roundtrip_quantized(tmp_path):
    tm, notes, hits, wins = make_window(tmp_path)
    win = wins[0]
    g = encode_window(hits, notes, tm, win, SHIFT_CENTRED)
    assert g["hit"].shape == (T, 22) and g["acc"].shape == (T, 56) and g["step_s"].shape == (T + 1,)
    assert g["n_collisions"] == 0
    # every quantized hit sits on a step centre: bin 4 (offset +0..1/8 step), beat k of bar b is step 12 * (4b + k)
    ks, arts = np.nonzero(g["hit"])
    assert set(g["off"][ks, arts].tolist()) == {4}
    kick = drum_kit.ART_INDEX["kick"]
    assert np.flatnonzero(g["hit"][:, kick]).tolist() == [24 * j for j in range(8)]
    t, a, lay = decode_window(g["hit"], g["vel"], g["off"], g["step_s"])
    in_win = (hits.tick >= win.start_tick - 20) & (hits.tick < win.end_tick - 20)  # step 40 ticks, grid point = centre
    assert len(t) == int(in_win.sum()) == g["n_hits"]
    # export error is the half bin (1/16 step = 2.6 ms) plus float32 step times
    orig = np.sort(tm.tick2sec(hits.tick[in_win]))
    assert np.max(np.abs(np.sort(t) - orig)) < (1 / 16 + 1e-3) / 24
    t0, *_ = decode_window(g["hit"], g["vel"], g["off"], g["step_s"], with_offsets=False)
    assert np.max(np.abs(np.sort(t0) - orig)) < 1e-4  # without offsets: the step centre IS the grid point


def test_grid_triplets_offsets_and_window_edges(tmp_path):
    """8th-note triplets are 4 steps apart; micro-timing keeps its offset bin; windows partition the hits."""
    step = TPB // 12  # 40 ticks
    drums = [(0, KICK)]
    drums += [(BAR + q * 4 * step, SNARE) for q in range(3)]  # triplet at the start of bar 1: steps 48, 52, 56
    drums += [(2 * BAR + 3 * step + step // 2, HH)]  # x = 99.5 -> u = 100.0: step 100, bin 0
    drums += [(4 * BAR - 28, KICK)]  # x = 191.3 of window 0: step 191, bin 6
    drums += [(4 * BAR - 12, SNARE)]  # x = 191.7: grid point 192 = step 0 of window 1
    drums += groove(5, 4)
    tm, notes, hits, wins = make_window(tmp_path, drums=drums)
    w0, w1 = wins[0], wins[1]
    g0, g1 = (encode_window(hits, notes, tm, w0, SHIFT_CENTRED), encode_window(hits, notes, tm, w1, SHIFT_CENTRED))
    snare, kick = drum_kit.ART_INDEX["snare"], drum_kit.ART_INDEX["kick"]
    hh = drum_kit.ART_INDEX["hh_closed_edge"]
    assert np.flatnonzero(g0["hit"][:, snare])[:3].tolist() == [48, 52, 56]  # bar 1 starts at step 48
    assert g0["hit"][100, hh] == 1 and g0["off"][100, hh] == 0
    assert g0["hit"][191, kick] == 1 and g0["off"][191, kick] == 6
    # the snare 0.3 step before the next downbeat is NOT in window 0 (step 192 does not exist) but in window 1, step 0
    assert g0["hit"][191, snare] == 0
    assert g1["hit"][0, snare] == 1 and g1["off"][0, snare] == 1  # x = -0.3 -> u = 0.2 -> bin 1
    # window 0 + window 1 + ... partition the hits: every hit is in exactly one window (no overlap, no loss)
    total = sum(encode_window(hits, notes, tm, w, SHIFT_CENTRED)["n_hits"] for w in wins)
    inside = (hits.tick >= wins[0].start_tick - 20) & (hits.tick < wins[-1].end_tick - 20)
    assert total == int(inside.sum())
    # micro-timing survives the round trip within half a bin, also in a window with a tempo change
    t, a, lay = decode_window(g0["hit"], g0["vel"], g0["off"], g0["step_s"])
    i = np.flatnonzero((a == kick) & (np.abs(t - tm.tick2sec(4 * BAR - 28)) < 0.05))
    assert len(i) == 1 and abs(t[i[0]] - float(tm.tick2sec(4 * BAR - 28))) < (1 / 16 + 1e-3) / 24


def test_roundtrip_with_tempo_change_in_window(tmp_path):
    step = TPB // 12
    drums = [(BAR * 2 + q * step * 3 + 10, KICK) for q in range(16)] + groove(9, 4)  # 16ths with a 0.25-step push
    tm, notes, hits, wins = make_window(tmp_path, tempos=[(0, 120), (2 * BAR + 5 * step, 75)], drums=drums)
    w = wins[0]
    assert tm.n_tempo_in(w.start_tick, w.end_tick) == 2
    g = encode_window(hits, notes, tm, w, SHIFT_CENTRED)
    t, a, lay = decode_window(g["hit"], g["vel"], g["off"], g["step_s"])
    sel = (hits.tick >= w.start_tick - step // 2) & (hits.tick < w.end_tick - step // 2)
    orig = np.sort(tm.tick2sec(hits.tick[sel]))
    # the error is at most a bin in musical time: half a bin = 1/16 step; at 75 bpm a step is 66.7 ms
    assert len(t) == int(sel.sum()) - g["n_collisions"]
    err = np.abs(np.sort(t) - orig[: len(t)]) if g["n_collisions"] == 0 else None
    assert err is not None and err.max() < (1 / 16 + 1e-2) * (60 / 75 / 12)


def test_quantize_bins_and_collision(tmp_path):
    step = TPB // 12
    # two snares in step 5 (x = 5.0 and 5.3): the louder one is kept, one collision; a rim click in another lane
    drums = [(5 * step, SNARE, 50), (5 * step + 12, SNARE, 110), (5 * step + 12, 37, 90)] + groove(8, 1)
    tm, notes, hits, wins = make_window(tmp_path, drums=drums)
    win = wins[0]
    g = encode_window(hits, notes, tm, win, SHIFT_CENTRED)
    snare = drum_kit.ART_INDEX["snare"]
    assert g["n_collisions"] == 1
    assert g["vel"][5, snare] == drum_kit.velocity_layer(110)
    assert g["off"][5, snare] == int(np.floor((0.3 + 0.5) * 8))  # x = 5.3 -> u frac 0.8 -> bin 6
    assert g["hit"][5, drum_kit.ART_INDEX["snare_xstick"]] == 1
    # the literal-doc grid (shift 0) puts quantized hits on a step boundary (bin 0): a tie with the previous step
    g0 = encode_window(hits, notes, tm, win, shift=0.0)
    kick = drum_kit.ART_INDEX["kick"]
    assert set(g0["off"][:, kick][g0["hit"][:, kick] == 1].tolist()) == {0}


def test_acc_features(tmp_path):
    """Onset counts per family, pitch classes, sustain over steps."""
    p = tmp_path / "h.mid"
    notes = [(0, 60), (0, 64), (0, 67), (BAR, 62)]  # a C chord on beat 1, a D one bar later (piano: family 0)
    write_midi(p, drums=groove(8), piano=notes + piano(8)[8:])
    mid = mido.MidiFile(str(p))
    tm = TickMap(mid)
    nt = parse_notes(mid, tm)
    wins, _ = bar_windows(tm, total_s=100)
    from drumgen.data.grid import acc_features

    a = acc_features(nt, tm, wins[0])
    assert a[0, 0] == 3  # 3 piano onsets in step 0
    assert a[0, 32 + 0] == 1 and a[0, 32 + 4] == 1 and a[0, 32 + 7] == 1 and a[0, 32 + 2] == 0
    assert a[48, 32 + 2] == 1
    assert a[0, 16 + 0] == 1 and a[0, 44 + 0] == 1  # sustained at its onset step
    assert a[:, 1:16].sum() == 0 and a[:, 17:32].sum() == 0  # no other family


def test_alignment_score(tmp_path):
    step = TPB // 12
    drums = groove(4) + [(BAR * 4 + 10 * step + 20, SNARE)]  # +0.5 step off the 12/quarter grid: misaligned
    p = tmp_path / "i.mid"
    write_midi(p, drums=drums, piano=piano(5))
    mid = mido.MidiFile(str(p))
    tm = TickMap(mid)
    h = kit_hits(parse_notes(mid, tm))
    n_al, n = grid_alignment(tm, h.tick)
    assert n == len(drums) and n_al == n - 1


def test_process_song_end_to_end(tmp_path):
    """Both outputs from one window list, tags included; the AR window equals the grid window."""
    p = tmp_path / "j.mid"
    write_midi(p, tempos=[(0, 100), (6 * BAR, 130)], drums=groove(13), piano=piano(13))
    r = process_song(str(p), "validation", RecutConfig())
    assert r["status"] == "ok"
    assert set(r["grids"]) == {SHIFT_DOC, SHIFT_CENTRED}
    segs, side, grid = r["segments"], r["sidecars"][SHIFT_CENTRED], r["grids"][SHIFT_CENTRED]
    assert len(segs) == len(side) == len(grid["hit"]) == 3
    for s, sd in zip(segs, side):
        assert s.start == pytest.approx(sd["start_s"], abs=5e-4) and s.end == pytest.approx(sd["end_s"], abs=5e-4)
        assert s.time_signature == "4/4" and s.tags.get("timekeeper") == "hihat"
    assert grid["hit"].dtype == np.uint8 and grid["off"].dtype == np.int8 and grid["step_s"].dtype == np.float32
    assert grid["acc"].shape == (3, T, 56) and grid["beat_s"].shape == (3, 4)
    # the AR drum events and the grid hits describe the same notes (10 ms rounding aside)
    t, a, lay = decode_window(grid["hit"][0], grid["vel"][0], grid["off"][0], grid["step_s"][0])
    ev = hits_to_events(t - side[0]["start_s"], a, lay)
    assert len(ev) // 3 == len(segs[0].drums) // 3 == side[0]["n_hits_grid"]
    assert r["row"]["parity_n_ok"] == 1 and r["row"]["parity_max_dt"] <= 1
    # the AR window loads like the old builder's output and makes a training sequence
    from drumgen.data.segment import Segment
    from drumgen.data.sequence import build_training_sequence

    seg = Segment.from_dict(json.loads(json.dumps(segs[0].to_dict())))
    controls = [t for i in sorted(seg.controls) for t in seg.controls[i]]
    ids, labels = build_training_sequence([1, 2, 3], seg.drums, controls, seg.end_ticks)
    assert len(ids) == len(labels) > 3


def test_doc_convention_roundtrip(tmp_path):
    """docs/grid_format.md as written (shift 0): step_s[0] = window start, [192] = window end, export is exact."""
    tm, notes, hits, wins = make_window(tmp_path)
    win = wins[0]
    g = encode_window(hits, notes, tm, win, SHIFT_DOC)
    assert g["step_s"][0] == pytest.approx(win.start_s) and g["step_s"][T] == pytest.approx(win.end_s)
    kick = drum_kit.ART_INDEX["kick"]
    assert g["off"][:, kick][g["hit"][:, kick] == 1].tolist() == [0] * 8  # a metrical position is a step boundary
    t, _a, _lay = decode_window(g["hit"], g["vel"], g["off"], g["step_s"])
    in_win = (hits.tick >= win.start_tick) & (hits.tick < win.end_tick)
    orig = np.sort(tm.tick2sec(hits.tick[in_win]))
    assert len(t) == int(in_win.sum())
    assert np.max(np.abs(np.sort(t) - orig)) < (1 / 16 + 1e-3) / 24  # bin-centre residual of the doc's formula


def test_repack_and_ar_filter_drop_low_align_songs(tmp_path):
    """recut_repack.py --min-align and recut_filter_ar.py drop the same songs; genre leaves the tags; no score kept."""
    import subprocess
    import sys

    from drumgen.diffusion.data import make_synthetic_shard

    root = Path(__file__).parents[1]
    src = tmp_path / "grid_centred" / "train"
    src.mkdir(parents=True)
    make_synthetic_shard(src / "shard_00000", n=6, seed=0, split="train")
    npz = dict(np.load(src / "shard_00000.npz"))
    np.savez_compressed(src / "shard_00000.npz", **npz)
    rows = [json.loads(line) for line in open(src / "shard_00000.jsonl")]
    for i, r in enumerate(rows):
        r["song_id"] = "abc"[i // 2]
        r["tags"]["genre"] = "rock"
        r["ar_line"] = i
    (src / "shard_00000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "songs_recut.jsonl").write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in (
                {"song_id": "a", "align_score": 0.59},
                {"song_id": "b", "align_score": 0.6},
                {"song_id": "c", "align_score": None},
            )
        )
    )
    ar = tmp_path / "train.jsonl"
    ar.write_text("".join(json.dumps({"song_id": r["song_id"], "i": i}) + "\n" for i, r in enumerate(rows)))
    run = lambda *a: subprocess.run(
        [sys.executable, str(root / "scripts" / "data" / a[0]), *a[1:]], check=True, capture_output=True, text=True
    )  # noqa: E731
    run(
        "recut_repack.py",
        "--src",
        str(src),
        "--dst",
        str(tmp_path / "mmap"),
        "--split",
        "train",
        "--songs-recut",
        str(tmp_path / "songs_recut.jsonl"),
        "--min-align",
        "0.6",
    )
    out = run(
        "recut_filter_ar.py",
        "--ar",
        str(ar),
        "--songs-recut",
        str(tmp_path / "songs_recut.jsonl"),
        "--out",
        str(tmp_path / "train_align06.jsonl"),
    ).stdout
    side = [json.loads(line) for line in open(tmp_path / "mmap" / "train_0000.jsonl")]
    assert [r["song_id"] for r in side] == ["b", "b", "c", "c"] and all(
        r["genre"] == "rock" and "genre" not in r["tags"] for r in side
    )
    assert np.load(tmp_path / "mmap" / "train_0000.npz")["hit"].shape[0] == 4
    kept = [json.loads(line)["song_id"] for line in open(tmp_path / "train_align06.jsonl")]
    assert kept == ["b", "b", "c", "c"] and "dropped 2 windows, 1 songs" in out
    assert len(open(ar).readlines()) == 6  # the original is untouched
    with pytest.raises(subprocess.CalledProcessError):  # never overwrites
        run(
            "recut_filter_ar.py",
            "--ar",
            str(ar),
            "--songs-recut",
            str(tmp_path / "songs_recut.jsonl"),
            "--out",
            str(ar),
        )
