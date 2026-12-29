#!/usr/bin/env python
"""Write a copy of a re-cut AR jsonl without the windows of songs whose ``align_score`` is below a threshold.

The original file is never modified (the output must be a different path).  Same rule as ``recut_repack.py
--min-align`` (songs without a score are kept), so the AR baseline and the masked model train on the same songs.

    python scripts/data/recut_filter_ar.py --ar train.jsonl --songs-recut songs_recut.jsonl --min-align 0.6 \
        --out train_align06.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from drumgen.data.recut import low_align_songs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ar", required=True)
    ap.add_argument("--songs-recut", required=True)
    ap.add_argument("--min-align", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).resolve() == Path(a.ar).resolve() or Path(a.out).exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    drop = low_align_songs(a.songs_recut, a.min_align)
    songs_all, songs_kept, n_in, n_out = set(), set(), 0, 0
    with open(a.ar) as src, open(a.out, "w") as dst:
        for line in src:
            sid = json.loads(line)["song_id"]
            n_in += 1
            songs_all.add(sid)
            if sid not in drop:
                dst.write(line)
                n_out += 1
                songs_kept.add(sid)
    print(
        f"{a.ar}: {n_in} windows / {len(songs_all)} songs -> {a.out}: {n_out} windows / {len(songs_kept)} songs "
        f"(dropped {n_in - n_out} windows, {len(songs_all) - len(songs_kept)} songs with align_score < {a.min_align})"
    )


if __name__ == "__main__":
    main()
