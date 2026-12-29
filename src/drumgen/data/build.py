"""Build windowed drum/control segments from Slakh2100.

Two sources are supported:

``--source slakh-stems`` (default)
    ``--root/{train,validation,test}/TrackXXXXX/`` with ``metadata.yaml`` and
    per-stem MIDI (the Slakh2100 release / its MIDI-only mirrors).
``--source midi-dir``
    any directory of multitrack MIDI files (e.g. Slakh's ``original_midis``,
    Lakh, GigaMIDI); instruments from ``program_change``, drums from channel 10,
    split by ``--split-rule`` (``slakh`` track numbers or filename ``hash``).

Each song is tokenized with the AMT tokenizer, cut into sliding windows and
written as one JSONL file per split plus ``stats.json``.

Usage:
    python scripts/data/build_dataset.py --root data/raw/slakh2100_midi_redux \
        --out data/processed/slakh_w20 --drum-duration 1
    python scripts/data/build_dataset.py --source midi-dir --root data/raw/slakh_tarball/original_midis \
        --split-rule slakh --out data/processed/slakh_w20
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

from drumgen.data import drum_kit
from drumgen.data import drum_labels as dl
from drumgen.data.controls import control_tags
from drumgen.data.drum_map import DRUM_MAPS
from drumgen.data.generic import SPLIT_RULES, iter_midi_files, load_song_from_midi
from drumgen.data.segment import segment_events
from drumgen.data.slakh import iter_track_dirs, load_song
from drumgen.eval.metrics import flam_stats

log = logging.getLogger("build_dataset")


# Window build of the untagged data (configs/amt/amt_baseline.yaml):
# the "build" line of configs/data/amt_baseline_inputs.json without --root / --split-rule
# (checked against the manifest).
REFERENCE_BUILD = [
    "--source",
    "midi-dir",
    "--window-bars",
    "4",
    "--hop-bars",
    "4",
    "--align-bars",
    "--max-events",
    "320",
    "--drum-map",
    "kit",
    "--controls",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", "--slakh-root", dest="root", required=True, help="dataset root directory")
    ap.add_argument("--source", choices=["slakh-stems", "midi-dir"], default="slakh-stems")
    ap.add_argument("--split-rule", choices=sorted(SPLIT_RULES), default="slakh", help="for --source midi-dir")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--window", type=float, default=20.0, help="window length (s)")
    ap.add_argument("--hop", type=float, default=10.0, help="hop between windows (s)")
    ap.add_argument(
        "--window-bars",
        type=int,
        default=None,
        help="use exactly this many musical bars per window instead of --window seconds",
    )
    ap.add_argument(
        "--hop-bars", type=int, default=None, help="bar hop with --window-bars (default: non-overlapping windows)"
    )
    ap.add_argument("--max-events", type=int, default=600, help="max notes per window (3 tokens each)")
    ap.add_argument("--min-drum-events", type=int, default=8)
    ap.add_argument("--min-control-events", type=int, default=8)
    ap.add_argument(
        "--drum-duration",
        default="1",
        help="fix every drum note duration to N ticks of 10 ms, or 'raw' to keep file durations",
    )
    ap.add_argument(
        "--drum-map",
        choices=sorted(DRUM_MAPS) + ["kit"],
        default="kit",
        help="'kit': articulation x velocity-layer ids, non-kit percussion dropped (data/drum_kit.py); "
        "'canonical': GM pitches folded onto one kit, velocity dropped; 'none': raw pitches",
    )
    ap.add_argument(
        "--kit-no-velocity",
        action="store_true",
        help="with --drum-map kit: put every hit on the 'normal' layer (velocity-free ablation)",
    )
    ap.add_argument(
        "--kit-source",
        choices=["gm", "gmd"],
        default="gm",
        help="with --drum-map kit: interpret source pitches as General MIDI or Roland TD-11 (GMD)",
    )
    ap.add_argument(
        "--meta-jsonl",
        default=None,
        help="with --source midi-dir: JSONL with 'md5' (file stem) and tag fields (e.g. genre) added to the prompt",
    )
    ap.add_argument(
        "--controls",
        action="store_true",
        help="add control tags (groove, density, intensity, fills, ...) derived from the drums",
    )
    ap.add_argument("--align-bars", action="store_true", help="start every window on a bar line")
    ap.add_argument("--include-omitted", action="store_true", help="also use the 'omitted' duplicates split")
    ap.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    ap.add_argument("--limit", type=int, default=None, help="process at most N tracks (debug)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=120, help="seconds per song before it is skipped (0 = no limit)")
    return ap.parse_args(argv)


_ARGS: argparse.Namespace | None = None
_META: dict[str, dict] = {}

KNOWN_GENRES = {
    "rock",
    "pop",
    "metal",
    "punk",
    "jazz",
    "blues",
    "funk",
    "soul",
    "r&b",
    "hip hop",
    "electronic",
    "country",
    "folk",
    "latin",
    "reggae",
    "classical",
}


def canonical_genre(label: str | None) -> str | None:
    """Keep only canonical genre labels (drops compilation tags such as "hits of the 2000s")."""
    return label if label in KNOWN_GENRES else None


def _init(args: argparse.Namespace, meta: dict[str, dict] | None = None) -> None:
    global _ARGS, _META
    _ARGS = args
    _META = meta or {}


class _Timeout(Exception):
    pass


def _alarm(_signum, _frame):
    raise _Timeout()


def _process(item: tuple[str, str]) -> dict:
    """Process one song with a wall-clock limit so a pathological file cannot stall the pool."""
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(_ARGS.timeout if _ARGS and _ARGS.timeout else 0)
    try:
        return _process_song(item)
    except _Timeout:
        return {"track": item[1], "split": item[0], "status": "error: timeout", "segments": []}
    finally:
        signal.alarm(0)


def _process_song(item: tuple[str, str]) -> dict:
    split, track_dir = item
    a = _ARGS
    dur = None if a.drum_duration == "raw" else int(a.drum_duration)
    if a.drum_map == "kit":
        dmap, ktab = {}, (drum_kit.GMD_SOURCE_TO_ART if a.kit_source == "gmd" else drum_kit.SOURCE_TO_ART)
    else:
        dmap, ktab = DRUM_MAPS[a.drum_map], None
    try:
        if a.source == "midi-dir":
            song = load_song_from_midi(
                track_dir,
                split,
                drum_duration_ticks=dur,
                drum_map=dmap,
                kit_table=ktab,
                kit_fixed_velocity=80 if a.kit_no_velocity else None,
            )
        else:
            song = load_song(
                track_dir,
                split,
                drum_duration_ticks=dur,
                drum_map=dmap,
                kit_table=ktab,
                kit_fixed_velocity=80 if a.kit_no_velocity else None,
            )
    except Exception as e:  # noqa: BLE001
        return {"track": track_dir, "split": split, "status": f"error: {e}", "segments": []}
    if song is None:
        return {"track": track_dir, "split": split, "status": "no_drums", "segments": []}
    segmented = segment_events(
        song.events,
        song_id=song.id,
        split=split,
        bpm=song.bpm,
        time_signature=song.time_signature,
        instr_classes=song.instr_classes,
        window_s=a.window,
        hop_s=a.hop,
        max_events=a.max_events,
        min_drum_events=a.min_drum_events,
        min_control_events=a.min_control_events,
        align_bars=a.align_bars,
        window_bars=a.window_bars,
        hop_bars=a.hop_bars,
        return_audit=a.window_bars is not None,
    )
    if a.window_bars is not None:
        segs, window_audit = segmented
    else:
        segs, window_audit = segmented, None
    if a.controls and segs:
        if a.source == "midi-dir":
            try:
                sl = dl.song_labels(dl.load_song(track_dir, gmd=(a.kit_source == "gmd")))
            except Exception as e:  # noqa: BLE001
                return {"track": track_dir, "split": split, "status": f"error: drum_labels: {e}", "segments": []}
            for seg in segs:
                tags = dl.window_labels_at(sl, seg.start, seg.end)
                seg.tags.update({k: (v.item() if hasattr(v, "item") else v) for k, v in tags.items() if v is not None})
        else:  # slakh-stems: the rules of data/controls.py
            for seg in segs:
                seg.tags.update(
                    control_tags(
                        seg.drums,
                        bpm=seg.bpm,
                        time_signature=seg.time_signature,
                        duration_s=seg.end - seg.start,
                        kit=(a.drum_map == "kit"),
                    )
                )
    extra = _META.get(Path(track_dir).stem)
    if extra:
        for seg in segs:
            seg.tags.update({k: v for k, v in extra.items() if v})
    summary = song.summary()
    summary["flam_stats"] = flam_stats(song.events) if a.drum_map == "kit" else None
    return {
        "track": track_dir,
        "split": split,
        "status": "ok",
        "song": summary,
        "segments": segs,
        "window_audit": window_audit,
    }


def repo_args(root: str, rule: str, meta_jsonl: str) -> argparse.Namespace:
    """The Namespace parse_args gives for the reference build of one split (configs/data/amt_baseline_inputs.json)."""
    return parse_args(
        [*REFERENCE_BUILD, "--root", root, "--split-rule", rule, "--meta-jsonl", meta_jsonl, "--out", "unused"]
    )


def load_meta(path: Path) -> dict:
    """The --meta-jsonl table of main(), read as UTF-8."""
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            genre = canonical_genre(r.get("genre"))
            meta[r["md5"]] = {"genre": genre} if genre else {}
    return meta


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    if args.source == "midi-dir":
        rule = SPLIT_RULES[args.split_rule]
        items = [(rule(f.stem), str(f)) for f in iter_midi_files(args.root)]
        items = [it for it in items if it[0] in args.splits]
    else:
        items = [(s, str(d)) for s, d in iter_track_dirs(args.root, args.splits, args.include_omitted)]
    if args.limit:
        items = items[: args.limit]
    log.info("found %d tracks", len(items))

    status = Counter()
    meta: dict[str, dict] = {}
    if args.meta_jsonl:
        with open(args.meta_jsonl) as f:
            for line in f:
                r = json.loads(line)
                genre = canonical_genre(r.get("genre"))
                meta[r["md5"]] = {"genre": genre} if genre else {}
        log.info("metadata for %d files", len(meta))

    # Stream results to disk: memory use is independent of the dataset size.
    # imap (ordered) over path-sorted items keeps the output deterministic.
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    writers: dict = {}
    acc: dict[str, dict] = {}
    flam = [0, 0, 0]
    window_audit = Counter()
    window_audit_by_tempo: dict[str, Counter] = {"<96": Counter(), ">=96": Counter()}
    with (
        open(out / "songs.jsonl", "w") as songs_f,
        Pool(args.workers, initializer=_init, initargs=(args, meta)) as pool,
    ):
        for res in tqdm(pool.imap(_process, items, chunksize=4), total=len(items)):
            status[res["status"].split(":")[0]] += 1
            if res["status"] != "ok":
                if res["status"].startswith("error"):
                    log.warning("%s: %s", res["track"], res["status"])
                continue
            song = res["song"]
            songs_f.write(json.dumps(song) + "\n")
            if res.get("window_audit"):
                window_audit.update(res["window_audit"])
                stratum = "<96" if song["bpm"] < 96 else ">=96"
                window_audit_by_tempo[stratum].update(res["window_audit"])
            if song.get("flam_stats"):
                for i in range(3):
                    flam[i] += song["flam_stats"][i]
            segs = res["segments"]
            if not segs:
                continue
            split = res["split"]
            if split not in writers:
                writers[split] = open(out / f"{split}.jsonl", "w")  # noqa: SIM115
                acc[split] = {"n": 0, "songs": set(), "drum": 0, "ctrl": 0, "tok": 0, "max_tok": 0}
            a = acc[split]
            for seg in segs:
                writers[split].write(json.dumps(seg.to_dict(), separators=(",", ":")) + "\n")
                n_tok = 3 * (seg.n_drum_events + seg.n_control_events)
                a["n"] += 1
                a["songs"].add(seg.song_id)
                a["drum"] += seg.n_drum_events
                a["ctrl"] += seg.n_control_events
                a["tok"] += n_tok
                a["max_tok"] = max(a["max_tok"], n_tok)
    for w in writers.values():
        w.close()

    stats = {"args": vars(args), "tracks": dict(status), "splits": {}}
    if args.window_bars is not None:
        stats["window_audit"] = {
            "overall": dict(window_audit),
            "tempo_strata": {key: dict(value) for key, value in window_audit_by_tempo.items()},
        }
    if flam[0]:
        stats["flams"] = {
            "snare_hits": flam[0],
            "flam_pairs": flam[1],
            "flam_pair_share": round(flam[1] / flam[0], 4),
            "grace_softer_share": round(flam[2] / max(flam[1], 1), 3),
        }
    for split, a in acc.items():
        n = max(a["n"], 1)
        stats["splits"][split] = {
            "n_segments": a["n"],
            "n_songs": len(a["songs"]),
            "mean_drum_events": a["drum"] / n,
            "mean_control_events": a["ctrl"] / n,
            "mean_midi_tokens": a["tok"] / n,
            "max_midi_tokens": a["max_tok"],
        }
    with open(out / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    log.info("wrote %s", out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
