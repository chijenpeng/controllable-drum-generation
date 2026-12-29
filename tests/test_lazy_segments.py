import pickle
import random

from drumgen.data.dataset import LazySegments, read_segments, write_segments
from drumgen.data.segment import Segment


def _segs(n, tag):
    return [
        Segment(
            song_id=f"{tag}{i}",
            split="train",
            start=float(i),
            end=float(i) + 4,
            bpm=120,
            time_signature="4/4",
            drums=[i, 1, 2],
            controls={33: [i, 5, 6]},
            tags={"k": tag},
        )
        for i in range(n)
    ]


def test_lazy_matches_eager_and_supports_mixing(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_segments(a, _segs(5, "a"))
    write_segments(b, _segs(3, "b"))
    lazy = LazySegments([(a, 1), (b, 2)])
    eager = read_segments(a) + read_segments(b) * 2
    assert len(lazy) == len(eager) == 11
    assert [s.song_id for s in lazy] == [s.song_id for s in eager]
    assert lazy[6].controls == {33: [1, 5, 6]}
    # same permutation as shuffling the eager list with the same seed
    random.Random(7).shuffle(eager)
    assert [s.song_id for s in lazy.shuffled(7)] == [s.song_id for s in eager]
    assert [s.song_id for s in lazy.head(2)] == ["a0", "a1"]
    assert len(LazySegments.from_file(a) + LazySegments.from_file(b)) == 8
    # picklable (DataLoader workers on spawn platforms) and readable after unpickling
    clone = pickle.loads(pickle.dumps(lazy))
    assert clone[10].song_id == lazy[10].song_id


def test_song_fraction_keeps_whole_songs_and_reuses_manifest(tmp_path):
    path = tmp_path / "segments.jsonl"
    segments = []
    for song in range(10):
        segments.extend(_segs(3, f"song{song}-"))
        for seg in segments[-3:]:
            seg.song_id = f"song{song}"
    write_segments(path, segments)
    manifest = tmp_path / "split.json"

    selected = LazySegments.from_file(path).select_song_fraction(0.2, seed=7, manifest_path=manifest)
    selected_ids = {s.song_id for s in selected}
    assert len(selected_ids) == 2
    assert len(selected) == 6
    assert all(sum(s.song_id == song for s in selected) == 3 for song in selected_ids)

    reused = LazySegments.from_file(path).select_song_fraction(0.2, seed=999, manifest_path=manifest)
    assert [s.song_id for s in reused] == [s.song_id for s in selected]


def test_song_fraction_rejects_mismatched_manifest(tmp_path):
    path = tmp_path / "segments.jsonl"
    write_segments(path, _segs(10, "song"))
    manifest = tmp_path / "split.json"
    lazy = LazySegments.from_file(path)
    lazy.select_song_fraction(0.2, manifest_path=manifest)
    try:
        lazy.select_song_fraction(0.5, manifest_path=manifest)
    except ValueError as exc:
        assert "does not match" in str(exc)
    else:
        raise AssertionError("expected mismatched manifest to fail")


def test_spread_is_an_even_deterministic_subset(tmp_path):
    path = tmp_path / "a.jsonl"
    write_segments(path, _segs(100, "s"))
    lazy = LazySegments.from_file(path)
    ids = [int(s.song_id[1:]) for s in lazy.spread(10)]
    assert ids == [5, 15, 25, 35, 45, 55, 65, 75, 85, 95]  # the middle of each tenth, not the first ten
    assert [s.song_id for s in lazy.spread(10)] == [f"s{i}" for i in ids]  # same call, same subset
    assert len(lazy.spread(100)) == len(lazy.spread(500)) == 100 and len(lazy.spread(0)) == 0
    assert len(set(lazy.spread(99).index[:, 1])) == 99  # never a repeat when n < len
