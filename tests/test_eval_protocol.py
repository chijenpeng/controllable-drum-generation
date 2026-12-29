import math

from drumgen.ar.vocab import DRUM_INSTR, DUR_OFFSET, TIME_OFFSET, make_note
from drumgen.data.dataset import select_segments
from drumgen.data.segment import Segment
from drumgen.eval.metrics import accompaniment_alignment, paired_song_bootstrap, song_bootstrap


def _seg(song, i):
    return Segment(
        song_id=song,
        split="test",
        start=float(i),
        end=float(i) + 4,
        bpm=120,
        time_signature="4/4",
        drums=[],
        controls={},
    )


def test_select_segments_spreads_over_songs():
    segs = [_seg(f"s{k}", i) for k in range(10) for i in range(20)]
    one = select_segments(segs, per_song=1)
    assert len(one) == 10 and len({s.song_id for s in one}) == 10
    assert all(0 < s.start < 19 for s in one)  # not the first / last window
    two = select_segments(segs, per_song=2, max_songs=4)
    assert len(two) == 8 and len({s.song_id for s in two}) == 4
    assert select_segments(segs, per_song=1) == select_segments(segs, per_song=1)  # deterministic


def test_song_bootstrap_weights_by_segment_and_resamples_songs():
    rows = [{"song_id": "a", "x": 1.0}] * 3 + [{"song_id": "b", "x": 0.0}] + [{"song_id": "c", "x": float("nan")}]
    mean, lo, hi = song_bootstrap(rows, "x", n_boot=500)
    assert math.isclose(mean, 0.75) and lo <= mean <= hi and lo >= 0.0 and hi <= 1.0
    d_mean, d_lo, d_hi = paired_song_bootstrap([("a", 0.1), ("b", 0.1), ("c", 0.1)])
    assert math.isclose(d_mean, 0.1) and math.isclose(d_lo, 0.1) and math.isclose(d_hi, 0.1)


def test_accompaniment_alignment():
    acc = [TIME_OFFSET + 0, DUR_OFFSET + 10, make_note(33, 40), TIME_OFFSET + 100, DUR_OFFSET + 10, make_note(33, 40)]
    drums = [
        TIME_OFFSET + 2,
        DUR_OFFSET + 1,
        make_note(DRUM_INSTR, 0),
        TIME_OFFSET + 50,
        DUR_OFFSET + 1,
        make_note(DRUM_INSTR, 0),
    ]
    assert accompaniment_alignment(drums, acc) == 0.5
    assert math.isnan(accompaniment_alignment(drums, []))
