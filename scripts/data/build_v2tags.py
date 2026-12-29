"""Rebuild the untagged 4-bar GigaMIDI windows of the baseline data, then relabel them with drum_labels.

For every song, in the order the build writes them (sorted file paths, ordered imap):
  1. Baseline window. The per-song build drumgen.data.build._process_song, with the arguments of
     configs/data/amt_baseline_inputs.json ("build" line) plus --meta-jsonl <split>/meta.jsonl. meta.jsonl is read as
     UTF-8 (the data were built on Linux; drumgen.data.build.main would use the locale encoding). Each window is written
     as drumgen.data.build.main writes it on Linux: json.dumps(seg.to_dict(), separators=(",", ":")) + "\\n", as bytes.
     -> <out>/gigamidi22k_4bar_untagged/<split>.jsonl
  2. New tags. drum_labels.song_labels once per song, window_labels_at(sl, seg.start, seg.end) per window. `tags`
     becomes the 8 new tags that are not None, plus `genre` from the old tags (= --meta-jsonl after canonical_genre),
     in sorted key order. Every other field is the same bytes as in step 1. If the labeller cannot read a song, its
     windows keep only genre (logged as label_error).
     -> <out>/gigamidi22k_4bar_v2tags/<split>.jsonl
  3. Per window: the AMT flag + music length (all accompaniment, before instrument dropout), and how many of its tokens
     fall on the ids the AMT-Tag prefix uses (control-side drums 0-41 and 88-127 = AMT 54897-54938 and 54985-55024).

The builder's 120 s per-song timeout relies on SIGALRM and is not applied here. Every song's build time is logged, and
the song / window counts and the audit are compared with the manifest, so a song that the original build dropped by
timeout shows up as a difference.

The relabelled file is the one the models read; its sha256 is what has to match (``v2tags_sha256`` in the manifest).
The untagged intermediate differs from the manifest's sha256 in its ``tags`` only: the manifest recorded it with an
earlier labeller, and step 2 replaces those tags.

Outputs besides the data: <log-dir>/<split>_songs.jsonl (one line per song) and <log-dir>/<split>_summary.json.

Usage, from the repository root:
  python scripts/data/build_v2tags.py --raw data/raw/gigamidi --out data/processed --workers 12
"""

import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import Counter  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from drumgen.ar.vocab import CONTROL_OFFSET, DRUM_INSTR, MAX_PITCH, NOTE_OFFSET  # noqa: E402
from drumgen.data import build  # noqa: E402
from drumgen.data import drum_labels as dl  # noqa: E402
from drumgen.data.build import REFERENCE_BUILD, load_meta, repo_args  # noqa: E402
from drumgen.data.generic import iter_midi_files  # noqa: E402
from drumgen.data.sequence import build_midi_tokens  # noqa: E402
from drumgen.paths import CONFIGS, REPO_ROOT  # noqa: E402

SPLITS = {  # name: (raw subfolder, --split-rule, manifest dataset, output file)
    "val300": ("val300", "validation", "gigamidi_val300_4bar_untagged", "validation.jsonl"),
    "train20k": ("train20k", "train", "gigamidi20k_4bar_untagged", "train.jsonl"),
}
OUT_BASE, OUT_V2 = "gigamidi22k_4bar_untagged", "gigamidi22k_4bar_v2tags"
CTRL_DRUM0 = CONTROL_OFFSET + NOTE_OFFSET + DRUM_INSTR * MAX_PITCH  # control-side drum "pitch" 0
PREFIX_IDS = frozenset(range(CTRL_DRUM0, CTRL_DRUM0 + 42)) | frozenset(range(CTRL_DRUM0 + 88, CTRL_DRUM0 + 128))
assert (CTRL_DRUM0, CTRL_DRUM0 + 41, CTRL_DRUM0 + 88, CTRL_DRUM0 + 127) == (54897, 54938, 54985, 55024)
TEAM_TIMEOUT_S = 120  # the drumgen.data.build --timeout default; the manifest's build line does not change it


_W: dict = {}


def init_worker(root: str, rule: str, meta_jsonl: str, meta: dict) -> None:
    warnings.simplefilter("ignore")
    build._init(repo_args(root, rule, meta_jsonl), meta)  # as the builder's Pool initializer
    _W.update(rule=rule)


def dumps_line(d: dict) -> bytes:
    return (json.dumps(d, separators=(",", ":")) + "\n").encode()


def work(path: str) -> dict:
    rule = _W["rule"]
    t0 = time.perf_counter()
    res = build._process_song((rule, path))  # the per-song build, without its SIGALRM wrapper
    t1 = time.perf_counter()
    r = {"stem": Path(path).stem, "status": res["status"], "t_build": round(t1 - t0, 3)}
    if res["status"] != "ok":
        return r
    segs = res["segments"]
    sl, err = None, None
    if segs:
        try:
            sl = dl.song_labels(dl.load_song(path))  # --kit-source gm, as the baseline build
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
    base_lines, v2, lens, hits, win_err = [], [], [], 0, 0
    for seg in segs:
        d = seg.to_dict()
        base_lines.append(dumps_line(d))
        tags = {}
        if sl is not None:
            try:
                tags = {k: v for k, v in dl.window_labels_at(sl, seg.start, seg.end).items() if v is not None}
            except Exception:  # noqa: BLE001
                win_err += 1
                tags = {}
        if seg.tags.get("genre"):
            tags["genre"] = seg.tags["genre"]
        d["tags"] = dict(sorted(tags.items()))
        v2.append(dumps_line(d))
        ctrl = [t for i in sorted(seg.controls) for t in seg.controls[i]]
        midi = build_midi_tokens(seg.drums, ctrl, seg.end_ticks, "anticipate")
        lens.append(len(midi))
        hits += sum(t in PREFIX_IDS for t in midi)
    r.update(
        n=len(segs),
        audit=res["window_audit"],
        label_error=err,
        window_label_errors=win_err,
        t_post=round(time.perf_counter() - t1, 3),  # labels + serialising + token counts
        prefix_id_hits=hits,
        base_lines=base_lines,
        v2=v2,
        lens=lens,
    )
    return r


def run_split(name: str, raw: Path, out: Path, workers: int, limit: int | None, log_dir: Path, manifest: dict) -> dict:
    sub, rule, key, fname = SPLITS[name]
    root = (raw / sub).resolve()
    want = manifest["datasets"][key]
    meta = load_meta(root / "meta.jsonl")
    files = [str(f) for f in iter_midi_files(root)]  # sorted paths, as drumgen.data.build.main
    if limit:
        files = files[:limit]
    dirs = [out / OUT_BASE, out / OUT_V2]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    parts = [d / (fname + ".part") for d in dirs]
    hashes = [hashlib.sha256(), hashlib.sha256()]
    status, audit, songs, n_win = Counter(), Counter(), 0, 0
    lens, hits, label_err_songs, label_err_windows, win_err, slow = [], 0, 0, 0, 0, []
    t_build, t_post = [], []
    print(f"[{name}] {len(files):,} MIDI files under {root}; meta {len(meta):,} md5s; {workers} workers", flush=True)
    t0 = time.time()
    with (
        Pool(workers, initializer=init_worker, initargs=(str(root), rule, str(root / "meta.jsonl"), meta)) as pool,
        open(parts[0], "wb") as fa,
        open(parts[1], "wb") as fb,
        open(log_dir / f"{name}_songs.jsonl", "w", encoding="utf-8", newline="\n") as flog,
    ):
        for k, r in enumerate(pool.imap(work, files, chunksize=4), 1):  # ordered, as drumgen.data.build.main
            status[r["status"].split(":")[0]] += 1
            t_build.append(r["t_build"])
            if r["t_build"] > TEAM_TIMEOUT_S:
                slow.append((r["stem"], r["t_build"]))
            if r["status"] == "ok":
                if r["audit"]:
                    audit.update(r["audit"])
                for line in r.pop("base_lines"):
                    fa.write(line)
                    hashes[0].update(line)
                for line in r.pop("v2"):
                    fb.write(line)
                    hashes[1].update(line)
                lens.extend(r.pop("lens"))
                hits += r["prefix_id_hits"]
                n_win += r["n"]
                songs += r["n"] > 0
                t_post.append(r["t_post"])
                if r["label_error"]:
                    label_err_songs += 1
                    label_err_windows += r["n"]
                win_err += r["window_label_errors"]
            flog.write(json.dumps(r) + "\n")
            if k % 2000 == 0:
                el = time.time() - t0
                print(
                    f"[{name}] {k:,}/{len(files):,} songs, {n_win:,} windows, {el:.0f} s "
                    f"(eta {el / k * (len(files) - k):.0f} s)",
                    flush=True,
                )
    wall = time.time() - t0
    finals = [d / fname for d in dirs]
    for p, f in zip(parts, finals):
        os.replace(p, f)
    la = np.asarray(lens, dtype=np.int64)
    summary = {
        "split": name,
        "files": len(files),
        "limit": limit,
        "workers": workers,
        "wall_s": round(wall, 1),
        "status": dict(status),
        "songs_with_windows": songs,
        "windows": n_win,
        "window_audit": dict(audit),
        "manifest": {
            "songs": want["songs"],
            "segments": want["segments"],
            "window_audit": want["window_audit"],
            "sha256": want["sha256"][fname],
            "v2tags_sha256": want["v2tags_sha256"],
            "token_budget": want.get("token_budget"),
        },
        "sha256": {f"{OUT_BASE}/{fname}": hashes[0].hexdigest(), f"{OUT_V2}/{fname}": hashes[1].hexdigest()},
        "untagged_sha256_matches_manifest": hashes[0].hexdigest() == want["sha256"][fname],
        "match": {
            "v2tags_sha256": hashes[1].hexdigest() == want["v2tags_sha256"],
            "songs": songs == want["songs"],
            "windows": n_win == want["segments"],
            "window_audit": dict(audit) == want["window_audit"],
        },
        "label_error_songs": label_err_songs,
        "label_error_windows": label_err_windows,
        "window_label_errors": win_err,
        "tokens_flag_plus_music": {
            "p50": int(np.percentile(la, 50)),
            "p90": int(np.percentile(la, 90)),
            "p99": int(np.percentile(la, 99)),
            "max": int(la.max()),
            "over_1012": int((la > 1012).sum()),
            "over_1024": int((la > 1024).sum()),
        },
        "prefix_id_hits": hits,
        "song_time_s": {
            "build_max": max(t_build),
            "build_mean": round(float(np.mean(t_build)), 3),
            "post_max": max(t_post) if t_post else None,
            "post_mean": round(float(np.mean(t_post)), 3) if t_post else None,
            f"build_over_{TEAM_TIMEOUT_S}s": slow,
        },
    }
    (log_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder holding train20k/ and val300/ (data/raw/gigamidi)")
    ap.add_argument("--out", required=True, help="datasets/processed; writes gigamidi22k_4bar_{untagged,v2tags}/ there")
    ap.add_argument("--splits", nargs="+", default=["val300", "train20k"], choices=sorted(SPLITS))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None, help="first N files only (debug; use a scratch --out)")
    ap.add_argument("--log-dir", default=str(REPO_ROOT / "runs" / "data_prep"))
    args = ap.parse_args()
    manifest = json.loads((CONFIGS / "data" / "amt_baseline_inputs.json").read_text(encoding="utf-8"))
    line20 = " ".join(
        ["build_dataset.py", *REFERENCE_BUILD, "--root", "data/raw/gigamidi/train20k", "--split-rule", "train"]
    )
    assert manifest["datasets"]["gigamidi20k_4bar_untagged"]["build"] == line20, "manifest build line changed"
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name in args.splits:
        run_split(name, Path(args.raw), Path(args.out), args.workers, args.limit, log_dir, manifest)
    print(f"total wall {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
