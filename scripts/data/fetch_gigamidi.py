#!/usr/bin/env python
"""Stream a filtered subset of GigaMIDI (gated on the Hub) to local MIDI files.

Reads ``all-instruments-with-drums/<split>.parquet`` with ``datasets`` streaming
(no full download), keeps files that parse, last 30–600 s, contain a drum track
and at least one other instrument, and are not in an exclusion list of md5s
(e.g. the Slakh test songs, which are also in GigaMIDI).  Writes
``<out>/<md5>.mid`` plus ``<out>/meta.jsonl`` with genre tags
(Discogs / Tagtraum / Last.fm, most frequent label).

With ``--md5-list FILE`` it writes exactly the listed songs instead (no filters, no ``--n``) and exits with status 1 if
one of them is not found. ``configs/data/splits/`` holds the lists behind the report; ``data/README.md`` gives the
dataset revision they were checked against (``--revision``).

Usage:
    python scripts/data/fetch_gigamidi.py --out data/raw/gigamidi/train20k --n 20000 \
        --exclude-md5-dir data/raw/slakh_tarball/original_midis
    python scripts/data/fetch_gigamidi.py --out data/raw/gigamidi/val300 --split validation \\
        --md5-list configs/data/splits/val300.txt --revision <dataset commit>
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
from collections import Counter
from pathlib import Path

import mido
from tqdm import tqdm

log = logging.getLogger("fetch_gigamidi")

GENRE_ALIASES = {
    "rock": "rock",
    "pop": "pop",
    "metal": "metal",
    "heavy metal": "metal",
    "punk": "punk",
    "jazz": "jazz",
    "blues": "blues",
    "funk": "funk",
    "soul": "soul",
    "r&b": "r&b",
    "rnb": "r&b",
    "hip hop": "hip hop",
    "hip-hop": "hip hop",
    "rap": "hip hop",
    "electronic": "electronic",
    "dance": "electronic",
    "house": "electronic",
    "techno": "electronic",
    "country": "country",
    "folk": "folk",
    "latin": "latin",
    "reggae": "reggae",
    "classical": "classical",
    "alternative": "rock",
    "indie": "rock",
    "hard rock": "rock",
    "progressive rock": "rock",
}


CANONICAL_GENRES = set(GENRE_ALIASES.values())


def normalize_genre(label: str) -> str | None:
    """Map a scraped label to a canonical genre; compilation / misc tags return ``None``."""
    s = re.sub(r"[_/]", " ", label.lower()).strip()
    for k in sorted(GENRE_ALIASES, key=len, reverse=True):
        if re.search(rf"(?<![a-z]){re.escape(k)}(?![a-z])", s):
            return GENRE_ALIASES[k]
    return None


def pick_genre(row: dict) -> str | None:
    votes: Counter = Counter()
    for col in ("genres_discogs", "genres_tagtraum", "genres_lastfm"):
        g = row.get(col) or {}
        for label, count in zip(g.get("genre") or [], g.get("count") or []):
            genre = normalize_genre(label)
            if genre:
                votes[genre] += int(count or 1)
    if not votes and (row.get("genres_scraped") or ""):
        genre = normalize_genre(str(row["genres_scraped"]))
        if genre:
            votes[genre] += 1
    return votes.most_common(1)[0][0] if votes else None


def midi_summary(data: bytes) -> dict | None:
    try:
        mid = mido.MidiFile(file=io.BytesIO(data))
    except Exception:  # noqa: BLE001
        return None
    drums = others = 0
    programs: set[int] = set()
    for tr in mid.tracks:
        for m in tr:
            if m.type == "note_on" and m.velocity > 0:
                if m.channel == 9:
                    drums += 1
                else:
                    others += 1
            elif m.type == "program_change" and m.channel != 9:
                programs.add(m.program)
    try:
        length = mid.length
    except Exception:  # noqa: BLE001
        return None
    return {"length": length, "drum_notes": drums, "other_notes": others, "n_programs": len(programs)}


def md5_set_of_dir(d: str | Path) -> set[str]:
    out = set()
    for p in Path(d).rglob("*.mid"):
        out.add(hashlib.md5(p.read_bytes()).hexdigest())
    return out


def read_md5_list(path: str | Path) -> set[str]:
    """One md5 per line."""
    ids = set(Path(path).read_text(encoding="ascii").split())
    bad = sorted(i for i in ids if not re.fullmatch(r"[0-9a-f]{32}", i))
    if bad or not ids:
        raise SystemExit(f"{path}: expected one md5 per line, got {bad[:3] or 'an empty file'}")
    return ids


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, help="number of songs to keep (required without --md5-list)")
    ap.add_argument("--md5-list", help="fetch exactly the songs listed in this file (one md5 per line)")
    ap.add_argument("--revision", help="commit of the Metacreation/GigaMIDI dataset repository (default: latest)")
    ap.add_argument("--split", default="train", choices=["train", "validation", "test"])
    ap.add_argument("--subset", default="all-instruments-with-drums")
    ap.add_argument("--min-seconds", type=float, default=30)
    ap.add_argument("--max-seconds", type=float, default=600)
    ap.add_argument("--min-drum-notes", type=int, default=100)
    ap.add_argument("--min-other-notes", type=int, default=200)
    ap.add_argument("--exclude-md5-dir", action="append", default=[], help="directories whose MIDI md5s are excluded")
    ap.add_argument("--skip", type=int, default=0, help="skip the first N streamed rows (for disjoint subsets)")
    args = ap.parse_args()
    wanted = read_md5_list(args.md5_list) if args.md5_list else None
    if wanted is None and args.n is None:
        ap.error("--n is required without --md5-list")
    if wanted is not None and (args.n is not None or args.skip or args.exclude_md5_dir):
        ap.error("--md5-list selects the songs itself: do not combine it with --n, --skip or --exclude-md5-dir")

    from datasets import load_dataset

    exclude: set[str] = set()
    for d in args.exclude_md5_dir:
        exclude |= md5_set_of_dir(d)
    log.info("excluding %d md5s", len(exclude))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(
        "Metacreation/GigaMIDI",
        data_files={args.split: f"{args.subset}/{args.split}.parquet"},
        split=args.split,
        streaming=True,
        revision=args.revision,
    )
    target = len(wanted) if wanted is not None else args.n
    found: set[str] = set()
    kept = 0
    seen = 0
    reasons: Counter = Counter()
    genres: Counter = Counter()
    with open(out / "meta.jsonl", "a") as mf, tqdm(total=target) as bar:
        for row in ds:
            seen += 1
            if seen <= args.skip:
                continue
            md5 = row["md5"]
            data = row["music"]
            if wanted is not None:
                if md5 not in wanted or md5 in found:
                    continue
                found.add(md5)
                info = midi_summary(data) or {"length": 0.0, "drum_notes": 0, "other_notes": 0}
            else:
                if md5 in exclude:
                    reasons["excluded"] += 1
                    continue
                if hashlib.md5(data).hexdigest() in exclude:
                    reasons["excluded"] += 1
                    continue
                info = midi_summary(data)
                if info is None:
                    reasons["unparseable"] += 1
                    continue
                if not (args.min_seconds <= info["length"] <= args.max_seconds):
                    reasons["length"] += 1
                    continue
                if info["drum_notes"] < args.min_drum_notes or info["other_notes"] < args.min_other_notes:
                    reasons["too_few_notes"] += 1
                    continue
            (out / f"{md5}.mid").write_bytes(data)
            genre = pick_genre(row)
            genres[genre or "unknown"] += 1
            mf.write(
                json.dumps(
                    {
                        "md5": md5,
                        "genre": genre,
                        "title": row.get("title_scraped"),
                        "artist": row.get("artist_scraped"),
                        "length": round(info["length"], 1),
                        "drum_notes": info["drum_notes"],
                        "other_notes": info["other_notes"],
                    }
                )
                + "\n"
            )
            kept += 1
            bar.update(1)
            if kept >= target:
                break
    stats = {"kept": kept, "streamed": seen, "rejected": dict(reasons), "genres": genres.most_common(20)}
    (out / "fetch_stats.json").write_text(json.dumps(stats, indent=2))
    log.info("%s", json.dumps(stats))
    if wanted is not None and wanted - found:
        missing = sorted(wanted - found)
        log.error("%d of %d listed songs not found, e.g. %s", len(missing), len(wanted), missing[:3])
        return 1
    return 0


if __name__ == "__main__":
    status = main()
    # datasets' streaming reader leaves non-daemon threads behind after an early break; exit explicitly
    logging.shutdown()
    os._exit(status)
