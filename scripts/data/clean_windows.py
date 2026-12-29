"""Which val windows are clean (exactly 4 real bars, start within 30 ms of a real bar line)?

Clean = exactly 4 real bars and a start within 30 ms of a bar line. Real bars come from
drum_labels.song_labels on the raw val300 MIDI (the full tempo / meter map). Read-only; prints counts for all val
windows and for the 150 reference-match windows (select_segments(per_song=1, max_songs=150)).

Usage: python scripts/data/clean_windows.py <out_json>
DRUMGEN_ROOT / DRUMGEN_DATA override the repository layout (drumgen.paths).
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from drumgen.data import drum_labels as dl
from drumgen.data.dataset import LazySegments, select_segments
from drumgen.paths import DATA_DIR as DATA

VAL = DATA / "processed" / "gigamidi22k_4bar_v2tags" / "validation.jsonl"
RAW = DATA / "raw" / "gigamidi" / "val300"


def main() -> None:
    lazy = LazySegments.from_file(VAL)
    segs = [lazy[i] for i in range(len(lazy))]
    pos = {id(s): i for i, s in enumerate(segs)}
    eval150 = {pos[id(s)] for s in select_segments(segs, 1, 150)}
    by_song: dict[str, list[int]] = {}
    for i, s in enumerate(segs):
        by_song.setdefault(s.song_id, []).append(i)
    rows = []
    for song_id, idxs in by_song.items():
        sl = dl.song_labels(dl.load_song(str(RAW / f"{song_id}.mid")))
        starts = np.array([b.start for b in sl["bars"]]) if sl["bars"] else np.array([1e9])
        for i in idxs:
            s = segs[i]
            i0, i1 = dl.bar_range(sl["bars"], s.start, s.end)
            off = float(np.min(np.abs(starts - s.start)))
            rows.append(
                {
                    "index": i,
                    "song_id": song_id,
                    "start": s.start,
                    "real_bars": i1 - i0,
                    "start_off_s": round(off, 4),
                    "clean": (i1 - i0) == 4 and off < 0.03,
                    "eval150": i in eval150,
                }
            )
    Path(sys.argv[1]).write_text(json.dumps(rows) + "\n", encoding="utf-8")

    def report(name, rs):
        n = len(rs)
        bad = [r for r in rs if not r["clean"]]
        songs_bad = len({r["song_id"] for r in bad})
        print(
            f"{name}: {n} windows from {len({r['song_id'] for r in rs})} songs; clean {n - len(bad)} "
            f"({100 * (n - len(bad)) / n:.1f}%), not clean {len(bad)} in {songs_bad} songs"
        )
        print("  real bars in not-clean windows:", dict(sorted(Counter(r["real_bars"] for r in bad).items())))
        print("  not clean with 4 bars but start off >= 30 ms:", sum(r["real_bars"] == 4 for r in bad))

    report("all val", rows)
    report("reference-match 150", [r for r in rows if r["eval150"]])


if __name__ == "__main__":
    main()
