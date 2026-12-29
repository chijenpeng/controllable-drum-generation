"""Tag-control protocol, the model-independent steps shared by all systems: does a model play the tag value it is
asked for?

  freeze    the request table -> eval_sets/tag_control/{windows.json, requests.jsonl, freeze_info.json}
  ceiling   no model: how well the two scorers read real drums (own drums, and drums moved in from another song)
  score     re-label every output of <run>/gen.jsonl: splice and loop  -> <run>/scored.jsonl
  analyze   per scorer and tag, rows.jsonl in control_eval.py's format, then drumgen.eval.analyze_controls

Each model writes <run>/gen.jsonl with its own generation step (AMT: scripts/amt/eval_tag_control.py generate;
MIDI-LLM: scripts/midillm/eval_protocol.py control). The full protocol is described in drumgen.amt.tag_control.

    python scripts/eval/tag_control.py score --out <run>
    python scripts/eval/tag_control.py analyze --out <run>
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np

from drumgen.data import drum_labels as dl  # the labeller the v2tags builder uses
from drumgen.data import tags as tt  # drum tags (TAGS)
from drumgen.data.dataset import LazySegments
from drumgen.data.requests import request_prompt
from drumgen.eval import analyze_controls
from drumgen.paths import DATA_DIR, EVAL_SETS, REPO_ROOT

log = logging.getLogger("tag_control")
VAL = DATA_DIR / "processed" / "gigamidi22k_4bar_v2tags" / "validation.jsonl"
RAW = DATA_DIR / "raw" / "gigamidi"
CLEAN = REPO_ROOT / "runs" / "data_prep" / "val_clean_windows.json"  # written by scripts/data/clean_windows.py
TABLE = EVAL_SETS / "tag_control"
N_SONGS = 60
TAG_REQUESTS = {
    "crashes": (1, 2, 3),
    "density": (1, 2, 3, 4, 5),
    "intensity": (1, 2, 3, 4, 5),
    "fills": (1, 3),
    "feel": ("normal", "half-time"),
    "subdivision": ("quarter", "8th", "16th"),
    "timekeeper": ("hihat", "open_hh", "ride", "crash", "tom", "none"),
}
ORDINAL = ("crashes", "density", "intensity", "fills")
SCORERS = ("splice", "loop")
SAMPLING = {
    "top_p": 0.98,
    "temperature": 1.0,
    "max_events": 600,
    "max_body_tokens": 1012,
    "kit": True,
    "allow_eos": False,
}  # kit ids, no eos; MIDI-LLM must not stop on eos either


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


#: Written into freeze_info.json as "rule"; part of the frozen output, so it is a constant and not read off a docstring.
FREEZE_RULE = """Clean windows only, about 60 songs: val300 songs with a clean window \
(exactly 4 real bars and a start within
30 ms of a bar line; runs/data_prep/val_clean_windows.json), minus the 7 songs whose artist and title match a training
song; per song the clean window nearest the middle of the song's windows; 60 songs evenly spaced over the file.

Requests: per tag, every value; the other fields keep the window's true values: tempo, time signature, instruments, the
other tags and genre. Values: crashes 1-3, density 1-5, intensity 1-5, feel normal / half-time, subdivision quarter /
8th / 16th, timekeeper all 6, fills {1, 3} (binary); groove is not requested. timekeeper=none also leaves subdivision
out. The request for a tag's true value is the window's full prompt, shared by all tags. One sampling seed per window,
1000 x window number, for all its requests. Sampling: top-p 0.98, temperature 1, at most 600 drum events, kit ids, body
<= 1012 tokens; it stops half a 16th before the window end."""


# ---- freeze ---------------------------------------------------------------------------------------------------------
def duplicate_songs() -> set[str]:
    """val300 md5s whose (artist, title) also names a training file (case and spaces ignored)."""

    def key(r):
        a, t = r.get("artist"), r.get("title")
        return (a.strip().lower(), t.strip().lower()) if a and t else None

    train = {key(r) for r in read_jsonl(RAW / "train20k" / "meta.jsonl")} - {None}
    return {r["md5"] for r in read_jsonl(RAW / "val300" / "meta.jsonl") if key(r) in train}


def select_windows(segs, clean_rows: list[dict], n_songs: int, exclude: set[str]) -> list[int]:
    clean = {r["index"] for r in clean_rows if r["clean"]}
    by_song: dict[str, list[int]] = {}
    for i in range(len(segs)):
        by_song.setdefault(segs[i].song_id, []).append(i)
    cands = []
    for song, idxs in by_song.items():
        if song in exclude:
            continue
        mid = (len(idxs) - 1) / 2
        options = [(abs(p - mid), i) for p, i in enumerate(idxs) if i in clean]
        if options:
            cands.append(min(options)[1])
    if n_songs >= len(cands):
        return cands
    return [cands[k] for k in sorted(set(np.linspace(0, len(cands) - 1, n_songs).round().astype(int).tolist()))]


def cmd_freeze(args) -> None:
    out = Path(args.out)
    if (out / "requests.jsonl").exists() and not args.force:
        raise SystemExit(
            f"{out / 'requests.jsonl'} exists: the table is frozen (use --force only before any model ran)"
        )
    out.mkdir(parents=True, exist_ok=True)
    segs = LazySegments.from_file(VAL)
    clean_rows = json.loads(CLEAN.read_text(encoding="utf-8"))
    dups = duplicate_songs()
    chosen = select_windows(segs, clean_rows, args.n_songs, dups)
    windows, requests = [], []
    for w, idx in enumerate(chosen):
        seg = segs[idx]
        tags = {t: seg.tags.get(t) for t in (*tt.TAGS, "genre")}
        flags = [
            f
            for f, on in (
                ("rare_meter", seg.time_signature not in ("4/4", "2/4", "3/4")),
                ("tempo_200_plus", round(seg.bpm) >= 200),
            )
            if on
        ]
        windows.append(
            {
                "window": w,
                "index": idx,
                "song_id": seg.song_id,
                "start": seg.start,
                "end": seg.end,
                "bpm": seg.bpm,
                "time_signature": seg.time_signature,
                "tags": tags,
                "flags": flags,
            }
        )
        seed = 1000 * w
        full_request = {
            "gen_id": f"w{w:03d}_r0",
            "window": w,
            "index": idx,
            "song_id": seg.song_id,
            "start": seg.start,
            "seed": seed,
            "set": {},
            "drop": [],
            "prompt": request_prompt(seg),
            "serves": [],
        }
        requests.append(full_request)
        for tag, values in TAG_REQUESTS.items():
            for v in values:
                if v == tags[tag]:
                    full_request["serves"].append([tag, v])
                    continue
                drop = ["subdivision"] if (tag == "timekeeper" and v == "none") else []
                requests.append(
                    {
                        "gen_id": f"w{w:03d}_{tag}_{v}",
                        "window": w,
                        "index": idx,
                        "song_id": seg.song_id,
                        "start": seg.start,
                        "seed": seed,
                        "set": {tag: v},
                        "drop": drop,
                        "prompt": request_prompt(seg, {tag: v}, drop),
                        "serves": [[tag, v]],
                    }
                )
    (out / "windows.json").write_text(json.dumps(windows, indent=1) + "\n", encoding="utf-8", newline="\n")
    write_jsonl(out / "requests.jsonl", requests)
    info = {
        "rule": FREEZE_RULE,
        "n_windows": len(windows),
        "n_songs": len({w["song_id"] for w in windows}),
        "n_generations": len(requests),
        "excluded_duplicate_songs": sorted(dups),
        "sampling": SAMPLING,
        "tag_requests": TAG_REQUESTS,
        "val_sha256": sha256(VAL),
        "clean_windows_sha256": sha256(CLEAN),
        "drum_labels_sha256": sha256(Path(dl.__file__)),
        "requests_sha256": sha256(out / "requests.jsonl"),
        "flags": dict(Counter(f for w in windows for f in w["flags"])),
    }
    (out / "freeze_info.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in info.items() if k not in ("rule", "tag_requests")}, indent=1))


# ---- scoring --------------------------------------------------------------------------------------------------------
def tok_hits(drums: list[int], t_abs: float) -> list:
    """Kit-id drum tokens -> drum_labels hits at t_abs + token time."""
    from drumgen.ar.vocab import TIME_OFFSET, TIME_RESOLUTION, note_pitch
    from drumgen.data import drum_kit

    out = []
    for t, n in zip(drums[0::3], drums[2::3]):
        p = note_pitch(n)
        if not drum_kit.is_kit_slot(p):
            continue
        art, layer = drum_kit.decode_slot(p)
        out.append(
            dl.Hit(t_abs + (t - TIME_OFFSET) / TIME_RESOLUTION, art, dl.role(art), drum_kit.LAYER_VELOCITY[layer])
        )
    out.sort(key=lambda h: h.t)
    return out


def read_window(sl: dict, t0: float, t1: float) -> dict:
    """The window's labels (window_labels_at) plus, for the ordinal tags, the raw value each level is cut from."""
    labels = dl.window_labels_at(sl, t0, t1)
    i0, i1 = dl.bar_range(sl["bars"], t0, t1)
    bars = sl["bars"][i0:i1]
    n = sum(b.n_hits for b in bars)
    dens = [x for x in sl["density"][i0:i1] if x is not None]
    idx, counted = [], []  # fills_level's bars for a window in seconds
    for j, b in enumerate(sl["bars"]):
        tol = (b.end - b.start) / b.n_slots / 2
        if b.end > t0 + tol and b.start < t1 - tol:
            idx.append(j)
            last_beat = b.end - (b.end - b.start) / dl.felt_beats(b.num, b.den)
            counted.append(sl["fill"][j] and last_beat >= t0 - tol and b.end <= t1 + tol)
    raw = {
        "density": sum(dens) / len(dens) if dens else None,
        "intensity": sum(b.mean_layer * b.n_hits for b in bars) / n if n else None,
        "crashes": sum(sl["crash_accents"][i0:i1]) / len(bars) if bars else None,
        "fills": sum(counted) / len(idx) if idx else None,
    }
    return {"labels": labels, "raw": raw, "n_hits": n, "n_bars": len(bars)}


def splice_score(song, drums: list[int], t0: float, t1: float) -> dict:
    """The output replaces the window's drums inside the raw song."""
    lo, hi = round(t0 * 100), round(t1 * 100)
    keep = [h for h in song.hits if not (lo <= round(h.t * 100) < hi)]
    new = dl.Song(
        song.path,
        sorted(keep + tok_hits(drums, t0), key=lambda h: h.t),
        song.downbeats,
        song.beats,
        song.ts_changes,
        song.end,
    )
    return read_window(dl.song_labels(new), t0, t1)


def clip_song(drums: list[int], bpm: float, ts: str, dur: float):
    """The output alone on the window's constant grid."""
    import pretty_midi

    num, den = (int(v) for v in ts.split("/"))
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(num, den, 0.0))
    pad = pretty_midi.Instrument(0, is_drum=True)
    pad.notes.append(pretty_midi.Note(1, 36, max(0.0, dur - 1e-3), dur))
    pm.instruments.append(pad)
    db = np.array([x for x in pm.get_downbeats() if x < dur - 1e-6])
    bt = np.array([x for x in pm.get_beats() if x < dur - 1e-6])
    return dl.Song("clip", tok_hits(drums, 0.0), db, bt, [(0.0, num, den)], dur)


def loop_score(drums: list[int], bpm: float, ts: str, dur: float) -> dict:
    """The clip played twice, the second copy labelled."""
    clip = clip_song(drums, bpm, ts, dur)
    hits = [dl.Hit(h.t + j * dur, h.art, h.role, h.vel) for j in range(2) for h in clip.hits]
    song = dl.Song(
        "loop",
        hits,
        np.concatenate([clip.downbeats, clip.downbeats + dur]),
        np.concatenate([clip.beats, clip.beats + dur]),
        clip.ts_changes,
        2 * dur,
    )
    return read_window(dl.song_labels(song), dur, 2 * dur)


class Scorer:
    """Both scorers for outputs on the frozen windows; raw songs are loaded once."""

    def __init__(self) -> None:
        self.songs: dict[str, object] = {}

    def song(self, song_id: str):
        if song_id not in self.songs:
            self.songs[song_id] = dl.load_song(str(RAW / "val300" / f"{song_id}.mid"))
        return self.songs[song_id]

    def __call__(self, win: dict, drums: list[int]) -> dict:
        dur = win["end"] - win["start"]
        return {
            "splice": splice_score(self.song(win["song_id"]), drums, win["start"], win["end"]),
            "loop": loop_score(drums, win["bpm"], win["time_signature"], dur),
        }


def rescale(drums: list[int], end_from: int, end_to: int) -> list[int]:
    """Donor tokens stretched to the slot's length, bar positions kept."""
    from drumgen.ar.vocab import TIME_OFFSET

    ev = sorted(
        (TIME_OFFSET + min(end_to - 1, round((t - TIME_OFFSET) * end_to / end_from)), d, n)
        for t, d, n in zip(drums[0::3], drums[1::3], drums[2::3])
    )
    return [x for e in ev for x in e]


def cmd_ceiling(args) -> None:
    """The scorers on real drums: own = the window's reference drums; cross = the reference drums of the next frozen
    window of another song with the same meter, stretched to the slot (the stand-in for a generated part)."""
    table = Path(args.table)
    windows = json.loads((table / "windows.json").read_text(encoding="utf-8"))
    segs = LazySegments.from_file(VAL)
    score = Scorer()
    keys = tuple(TAG_REQUESTS) + ("groove",)
    hit = {(k, s, kind): [] for k in keys for s in SCORERS for kind in ("own", "cross")}
    for n, w in enumerate(windows):
        seg = segs[w["index"]]
        truth = w["tags"]
        res = {"own": score(w, seg.drums)}
        donor = next(
            (
                v
                for v in windows[n + 1 :] + windows[:n]
                if v["song_id"] != w["song_id"] and v["time_signature"] == w["time_signature"]
            ),
            None,
        )
        if donor is not None:
            dseg = segs[donor["index"]]
            res["cross"] = score(w, rescale(dseg.drums, dseg.end_ticks, seg.end_ticks))
        for kind, r in res.items():
            want = truth if kind == "own" else donor["tags"]
            for k in keys:
                if want.get(k) is None:
                    continue
                for s in SCORERS:
                    hit[(k, s, kind)].append(r[s]["labels"].get(k) == want[k])
    lines = [
        f"{len(windows)} frozen windows; share of cases where the scorer reads the truth (truth None left out)",
        f"{'tag':12s} {'splice own':>12s} {'loop own':>12s} {'splice cross':>13s} {'loop cross':>12s}",
    ]
    for k in keys:
        cells = []
        for kind in ("own", "cross"):
            for s in SCORERS:
                v = hit[(k, s, kind)]
                cells.append(f"{100 * sum(v) / len(v):5.1f}% n={len(v):<3d}" if v else "   -        ")
        lines.append(f"{k:12s} {cells[0]:>12s} {cells[1]:>12s} {cells[2]:>13s} {cells[3]:>12s}")
    text = "\n".join(lines) + "\n"
    (table / "ceiling.txt").write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")


# ---- generate / score / analyze -------------------------------------------------------------------------------------
def cmd_score(args) -> None:
    out = Path(args.out)
    windows = {w["window"]: w for w in json.loads((Path(args.table) / "windows.json").read_text(encoding="utf-8"))}
    reqs = {r["gen_id"]: r for r in read_jsonl(Path(args.table) / "requests.jsonl")}
    gens = read_jsonl(out / "gen.jsonl")
    path = out / "scored.jsonl"
    done = {r["gen_id"] for r in read_jsonl(path)} if path.exists() else set()
    score = Scorer()
    t0 = time.time()
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for n, g in enumerate(x for x in gens if x["gen_id"] not in done):
            res = score(windows[reqs[g["gen_id"]]["window"]], g["drums"])
            f.write(json.dumps({"gen_id": g["gen_id"], **res}) + "\n")
            if (n + 1) % 100 == 0:
                log.info("scored %d (%.0fs)", n + 1, time.time() - t0)
    log.info("scored.jsonl: %d rows", len(read_jsonl(path)))


def cmd_analyze(args) -> None:
    """rows.jsonl per (scorer, tag) in control_eval.py's format (segment, song_id, requested, realized_tag, realized,
    ref_tag, n_hits), then analyze_controls.py on the 7 tags of each scorer."""
    out = Path(args.out)
    windows = json.loads((Path(args.table) / "windows.json").read_text(encoding="utf-8"))
    if args.n_windows:
        windows = windows[: args.n_windows]
    keep = {w["window"] for w in windows}
    reqs = read_jsonl(Path(args.table) / "requests.jsonl")
    tags = args.tags or list(TAG_REQUESTS)
    scored = {r["gen_id"]: r for r in read_jsonl(out / "scored.jsonl")}
    serving = {
        (r["window"], tag, v): r["gen_id"] for r in reqs if r["window"] in keep for tag, v in r["serves"] if tag in tags
    }
    missing = [k for k, g in serving.items() if g not in scored]
    if missing:
        raise SystemExit(f"{len(missing)} requests have no scored output yet, e.g. {missing[0]}")
    for s in SCORERS:
        dirs, n_filled = [], Counter()
        for tag in tags:
            values = TAG_REQUESTS[tag]
            rows = []
            for w in windows:
                for v in values:
                    r = scored[serving[(w["window"], tag, v)]][s]
                    raw = r["raw"].get(tag) if tag in ORDINAL else None
                    if tag in ORDINAL and raw is None:
                        raw = 0.0
                        n_filled[tag] += 1
                    rows.append(
                        {
                            "segment": w["window"],
                            "song_id": w["song_id"],
                            "requested": v,
                            "realized_tag": r["labels"].get(tag),
                            "realized": raw,
                            "ref_tag": w["tags"].get(tag),
                            "n_hits": r["n_hits"],
                            "flags": w["flags"],
                        }
                    )
            d = out / "analysis" / s / tag
            d.mkdir(parents=True, exist_ok=True)
            write_jsonl(d / "rows.jsonl", rows)
            (d / "summary.json").write_text(json.dumps({"control": tag, "scorer": s}) + "\n", encoding="utf-8")
            dirs.append(str(d))
        print(f"\n######## scorer: {s} (ordinal raw values filled with 0.0: {dict(n_filled) or 'none'})")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            analyze_controls.main([*dirs, "--out", str(out / "analysis" / f"{s}_report.json")])
        (out / "analysis" / f"{s}_report.txt").write_text(buf.getvalue(), encoding="utf-8", newline="\n")
        print(buf.getvalue(), end="")


COMMANDS = {"freeze": cmd_freeze, "ceiling": cmd_ceiling, "score": cmd_score, "analyze": cmd_analyze}


def add_freeze_parsers(sub) -> None:
    p = sub.add_parser("freeze")
    p.add_argument("--out", default=str(TABLE))
    p.add_argument("--n-songs", type=int, default=N_SONGS)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("ceiling")
    p.add_argument("--table", default=str(TABLE))


def add_scoring_parsers(sub) -> None:
    for name in ("score", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--table", default=str(TABLE))
        p.add_argument("--out", required=True)
        if name == "analyze":
            p.add_argument("--n-windows", type=int, default=None, help="first N windows only (tests)")
            p.add_argument("--tags", nargs="+", choices=list(TAG_REQUESTS), default=None, help="these tags only")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_freeze_parsers(sub)
    add_scoring_parsers(sub)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    COMMANDS[args.cmd](args)
