#!/usr/bin/env python
"""Re-cut a directory of MIDI files on the TRUE 4/4 bar lines (local tempo / meter) -> AR jsonl + drum-grid shards.

Same window list, two outputs (docs/grid_format.md, src/drumgen/data/{barlines,grid,recut}.py):

  <out>/<split>.jsonl          AR training windows, same Segment format as scripts/data/build_dataset.py
  <out>/songs.jsonl            Song.summary() of every processed song, as build_dataset.py
  <out>/songs_recut.jsonl      one audit row per song (tempo/meter regime, alignment score, window accounting, ...)
  <out>/grid/<split>_NNNN.{npz,jsonl}   hit / vel / off / acc / step_s / beat_s + sidecar (ar_line = line of the
                                                window in <split>.jsonl); step_s as docs/grid_format.md
  <out>/grid_centred/...                        the same windows with metrical position k at the CENTRE of step k
  <out>/stats.json, <out>/STATUS

It does NOT touch the old dataset.  Usage (the arguments of the baseline data are the defaults):

    python scripts/data/recut_build.py --root data/raw/gigamidi/val300 --split validation \
        --meta-jsonl data/raw/gigamidi/val300/meta.jsonl --out ../recut_data/val
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import signal
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from drumgen.data.build import canonical_genre
from drumgen.data.generic import iter_midi_files
from drumgen.data.recut import RecutConfig, process_song, write_shard

log = logging.getLogger("recut_build")
_CFG: RecutConfig | None = None
_META: dict[str, str] = {}
_TIMEOUT = 120


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="directory of MIDI files (one split)")
    ap.add_argument("--split", required=True, choices=["train", "validation", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta-jsonl", default=None, help="jsonl with md5 + genre, as build_dataset.py")
    ap.add_argument("--max-events", type=int, default=320)
    ap.add_argument("--min-drum-events", type=int, default=8)
    ap.add_argument("--min-control-events", type=int, default=8)
    ap.add_argument("--window-bars", type=int, default=4)
    ap.add_argument(
        "--shifts",
        type=float,
        nargs="+",
        default=[0.0, 0.5],
        help="step conventions to encode, see data/grid.py: 0 = docs/grid_format.md (dir grid/), "
        "0.5 = metrical position at the step centre (dir grid_centred/)",
    )
    ap.add_argument("--shard-size", type=int, default=8000, help="windows per grid shard (uncompressed np.savez)")
    ap.add_argument(
        "--closed-end", action="store_true", help="keep onsets at the window end (old ops.clip); cross-check only"
    )
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--no-tags", action="store_true")
    ap.add_argument("--sample", type=int, default=None, help="random subset of N songs (seeded), for validation runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N songs (path order)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=120)
    return ap.parse_args()


def _init(cfg: RecutConfig, meta: dict[str, str], timeout: int) -> None:
    global _CFG, _META, _TIMEOUT
    _CFG, _META, _TIMEOUT = cfg, meta, timeout
    import os

    os.nice(10)


class _Timeout(Exception):
    pass


def _alarm(_s, _f):
    raise _Timeout()


def _work(item: tuple[str, str]) -> dict:
    split, path = item
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(_TIMEOUT)
    try:
        return process_song(path, split, _CFG, _META.get(Path(path).stem))
    except _Timeout:
        return {"track": path, "split": split, "status": "error: timeout"}
    except Exception as e:  # noqa: BLE001
        return {"track": path, "split": split, "status": f"error: {type(e).__name__}: {str(e)[:120]}"}
    finally:
        signal.alarm(0)


def grid_dir_name(shift: float) -> str:
    return "grid" if shift == 0 else "grid_centred" if shift == 0.5 else f"grid_shift{shift}"


class ShardWriter:
    def __init__(self, root: Path, split: str, size: int, shift: float):
        self.dir = root / grid_dir_name(shift)
        self.split, self.size, self.n_shard, self.buf, self.side, self.n = split, size, 0, [], [], 0

    def add(self, grid: dict, side: list[dict]) -> None:
        self.buf.append(grid)
        self.side.extend(side)
        self.n += len(side)
        if self.n >= self.size:
            self.flush()

    def flush(self) -> None:
        if not self.n:
            return
        arrays = {k: np.concatenate([g[k] for g in self.buf]) for k in self.buf[0]}
        write_shard(self.dir, self.split, self.n_shard, arrays, self.side)
        self.n_shard += 1
        self.buf, self.side, self.n = [], [], 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    meta: dict[str, str] = {}
    if args.meta_jsonl:
        with open(args.meta_jsonl) as f:
            for line in f:
                r = json.loads(line)
                g = canonical_genre(r.get("genre"))
                if g:
                    meta[r["md5"]] = g
    cfg = RecutConfig(
        max_events=args.max_events,
        min_drum_events=args.min_drum_events,
        min_control_events=args.min_control_events,
        window_bars=args.window_bars,
        shifts=tuple(args.shifts),
        tags=not args.no_tags,
        grid=not args.no_grid,
        closed_end=args.closed_end,
    )
    files = [str(f) for f in iter_midi_files(args.root)]
    if args.sample:
        files = sorted(random.Random(args.seed).sample(files, min(args.sample, len(files))))
    if args.limit:
        files = files[: args.limit]
    items = [(args.split, f) for f in files]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log.info("%d songs -> %s", len(items), out)

    status: Counter = Counter()
    audit: Counter = Counter()
    bars_by_meter: Counter = Counter()
    other = Counter()
    n_win = n_songs_win = 0
    shards = {sh: ShardWriter(out, args.split, args.shard_size, sh) for sh in cfg.shifts} if cfg.grid else {}
    t0 = time.time()
    with (
        open(out / f"{args.split}.jsonl", "w") as ar_f,
        open(out / "songs.jsonl", "w") as songs_f,
        open(out / "songs_recut.jsonl", "w") as rows_f,
        Pool(args.workers, initializer=_init, initargs=(cfg, meta, args.timeout)) as pool,
    ):
        for i, res in enumerate(pool.imap(_work, items, chunksize=2), 1):
            st = res["status"]
            status[st.split(":")[0] if st.startswith("error") else st] += 1
            if st.startswith("error"):
                log.warning("%s: %s", res["track"], st)
            if "song" in res:
                songs_f.write(json.dumps(res["song"]) + "\n")
            if "row" in res:
                rows_f.write(json.dumps(res["row"], separators=(",", ":")) + "\n")
            if st == "ok":
                audit.update(res["audit"])
                for k, v in res["accounting"]["bars_by_meter"].items():
                    bars_by_meter[k] += v
                other["cand_other_meter"] += res["accounting"]["cand_other_meter"]
                other["cand_meter_cut_bars"] += res["accounting"]["cand_meter_cut_bars"]
                other["incomplete_tail"] += res["accounting"]["incomplete_tail"]
                other["parity_n_mismatch"] += 1 - res["row"]["parity_n_ok"]
                other["parity_dt_gt1"] += int(res["row"]["parity_max_dt"] > 1)
                segs = res["segments"]
                if segs:
                    n_songs_win += 1
                    first = n_win
                    for seg in segs:
                        ar_f.write(json.dumps(seg.to_dict(), separators=(",", ":")) + "\n")
                    n_win += len(segs)
                    for sh, w in shards.items():
                        side = res["sidecars"][sh]
                        for j, r in enumerate(side):
                            r["ar_line"] = first + j
                        w.add(res["grids"][sh], side)
            if i % 100 == 0 or i == len(items):
                el = time.time() - t0
                (out / "STATUS").write_text(
                    json.dumps(
                        {
                            "songs_done": i,
                            "songs_total": len(items),
                            "windows": n_win,
                            "elapsed_s": round(el),
                            "songs_per_s": round(i / el, 3),
                            "eta_s": round(el / i * (len(items) - i)),
                            "status": dict(status),
                            "finished": i == len(items),
                        },
                        indent=1,
                    )
                )
    for w in shards.values():
        w.flush()
    stats = {
        "args": vars(args),
        "tracks": dict(status),
        "splits": {args.split: {"n_segments": n_win, "n_songs": n_songs_win}},
        "window_audit": dict(audit),
        "bars_by_meter": dict(bars_by_meter),
        "other": dict(other),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
