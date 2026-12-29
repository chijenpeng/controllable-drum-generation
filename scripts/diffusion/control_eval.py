#!/usr/bin/env python
"""Tag-control evaluation of the masked model, same protocol as the AR model's (drumgen.eval.tag_control,
control_eval.py and analyze_controls.py): does the model play the tag value it is asked for?

For each val window and each tag, EVERY value of the tag is requested (the other tags keep the window's true values;
timekeeper = none also leaves subdivision out), drums are generated, the *realized* tag is computed with drum_labels
(``drumgen/data/drum_labels.py``, the rules that labelled the training data), and the rows go to
``analyze_controls.analyze`` unchanged (null-corrected tag match, Spearman rho, ordering accuracy, ...). The null is the
within-window empirical null of ``analyze``: how often a realized value of the window equals a *different* request of
the same window (so a model that ignores the tag scores 0).

Values (as drumgen.eval.tag_control TAG_REQUESTS): crashes 1-3, density 1-5, intensity 1-5, fills {1, 3}, feel normal /
half-time, subdivision quarter / 8th / 16th, timekeeper hihat / open_hh / ride / crash / tom / none. groove is not
requested.

Two scorers, as in the tag-control protocol (rows in control_eval.py's format):
  splice  the generated hits replace the window's drums in the raw song, the whole song is labelled, the window is read
          with window_labels_at (the main scorer; the training tags were made the same way, in-song);
  alone   the generated hits alone on the window's REAL beat grid (control_eval.py + label_eval.WindowLabeler; 4 bars,
          no context for fills / feel).
Ceilings: the same scorers applied to the window's own gold grid events (``ref_realized``).

One window per val song (the one nearest the middle of the song's windows), all songs of the val split; the report
also gives the subset of songs shared with the protocol's 60 (``--subset-from``).

    python scripts/diffusion/control_eval.py generate --ckpt .../best.pt --data-dir <val> --out <dir> --guidance 1.0 2.0
    python scripts/diffusion/control_eval.py score    --data-dir <val> --midi-root <val300> --out <dir> --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from drumgen.data import drum_labels as dl
from drumgen.data.label_eval import events_to_hits, window_grid
from drumgen.diffusion.data import TAG_FIELDS, TAG_VALUES
from drumgen.eval.analyze_controls import analyze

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
SCORERS = ("splice", "alone")


# ---- windows ---------------------------------------------------------------------------------------------------------
def read_sidecar(data_dir: str, split: str) -> list[dict]:
    """Sidecar rows of the split in ShardDataset order (shards sorted, lines in order)."""
    out = []
    for p in sorted(Path(data_dir).glob("*.npz")):
        out += [r for r in map(json.loads, open(p.with_suffix(".jsonl"))) if r["split"] == split]
    return out


def pick_windows(meta: list[dict]) -> list[int]:
    """Per song the window in the middle of the song's windows; ordered by song, then position."""
    by_song: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(meta):
        by_song[r["song_id"]].append(i)
    return [ids[len(ids) // 2] for _, ids in sorted(by_song.items())]


def tag_control_windows(meta: list[dict], path: str, tol: float = 0.05) -> tuple[list[int], list[int], list[dict]]:
    """The protocol's frozen windows (windows.json) mapped to recut grid windows by song_id and start time (<= tol s).
    Returns (dataset indices, frozen window numbers, unmapped frozen windows)."""
    by_song: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(meta):
        by_song[r["song_id"]].append(i)
    sel, num, miss = [], [], []
    for w in json.load(open(path)):
        c = [i for i in by_song.get(w["song_id"], []) if abs(meta[i]["start_s"] - w["start"]) <= tol]
        if c:
            sel.append(min(c, key=lambda i: abs(meta[i]["start_s"] - w["start"])))
            num.append(w["window"])
        else:
            miss.append(w)
    return sel, num, miss


def requests_of(tags_idx: np.ndarray, only: tuple | None = None) -> list[tuple[str, object, np.ndarray]]:
    """[(tag, value, tag index vector)] for one window: its gold tag vector with one field replaced (only the tags in
    ``only``)."""
    out = []
    for tag, values in TAG_REQUESTS.items():
        if only and tag not in only:
            continue
        f = TAG_FIELDS.index(tag)
        for v in values:
            t = tags_idx.copy()
            t[f] = 1 + TAG_VALUES[tag].index(v)
            if tag == "timekeeper" and v == "none":
                t[TAG_FIELDS.index("subdivision")] = 0
            out.append((tag, v, t))
    return out


# ---- generate (GPU) --------------------------------------------------------------------------------------------------
def cmd_generate(a) -> None:
    import torch

    from drumgen.data.drum_kit import ARTICULATIONS
    from drumgen.diffusion.data import ShardDataset, to_device
    from drumgen.diffusion.eval_split import load_split
    from drumgen.diffusion.model import load_checkpoint
    from drumgen.diffusion.sample import SampleConfig, parse_field_guidance, sample

    if a.threads:
        torch.set_num_threads(a.threads)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    if device.type == "cuda" and os.environ.get("MASKED_MEM_CAP_GB"):  # shared GPU: cap this process's allocator
        torch.cuda.set_per_process_memory_fraction(
            float(os.environ["MASKED_MEM_CAP_GB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
    model, cfg = load_checkpoint(a.ckpt, device)
    ds = ShardDataset(a.data_dir, a.split)
    meta = read_sidecar(a.data_dir, a.split)
    assert len(meta) == len(ds)
    sel = pick_windows(meta)
    protocol_num = None
    if a.tag_control_windows:  # the protocol's 60 windows instead of one window per song
        sel, protocol_num, miss = tag_control_windows(meta, a.tag_control_windows)
        print(
            f"frozen windows mapped to the recut grid: {len(sel)} of {len(sel) + len(miss)}; unmapped: "
            f"{[(m['window'], m['song_id'][:8]) for m in miss]}",
            flush=True,
        )
    if a.songs_from:  # SPLIT.json:WHICH -> only the songs of that split
        path, which = a.songs_from.split(":")
        songs = set(load_split(path, which)["songs"])
        sel = [i for i in sel if meta[i]["song_id"] in songs]
    if a.max_windows:
        sel = sel[: a.max_windows]
        protocol_num = protocol_num[: a.max_windows] if protocol_num else None
    items = [ds[i] for i in sel]
    w = to_device({k: torch.stack([it[k] for it in items]) for k in items[0]}, device)
    gold_tags = ds.tags[sel].astype(np.int64)
    reqs = [
        (wi, tag, v, t)
        for wi in range(len(sel))
        for tag, v, t in requests_of(gold_tags[wi], tuple(a.tags) if a.tags else None)
    ]
    json.dump(
        {
            "windows": [
                {
                    "ds_index": i,
                    **{k: meta[i][k] for k in ("song_id", "start_s", "end_s", "bpm_window", "tags", "bar_index")},
                    **({"tag_control_window": protocol_num[j]} if protocol_num else {}),
                }
                for j, i in enumerate(sel)
            ],
            "requests": [{"window": wi, "tag": tag, "value": v} for wi, tag, v, _ in reqs],
            "args": vars(a),
            "sample_cfg": cfg["sample"],
        },
        open(out / "requests.json", "w"),
    )
    for g in a.guidance:
        extra = {}
        if a.field_guidance:
            extra["field_guidance"] = parse_field_guidance(a.field_guidance)
        if a.quota_rounding:
            extra["quota_rounding"] = a.quota_rounding
        if a.remask_n:
            extra["remask_n"] = a.remask_n
        if a.no_self_cond:
            extra["self_cond"] = False
        if a.logit_bias:
            lb = json.load(open(a.logit_bias))
            extra["logit_bias"] = (
                tuple(float(lb.get(x.name, 0.0)) for x in ARTICULATIONS) if isinstance(lb, dict) else tuple(lb)
            )
        sc = SampleConfig(
            **{**cfg["sample"], "sampler": a.sampler, "steps": a.steps, "guidance_scale": g, "seed": a.seed, **extra}
        )
        hit, vel, off = [], [], []
        t0 = time.time()
        for lo in range(0, len(reqs), a.batch_size):
            chunk = reqs[lo : lo + a.batch_size]
            wi = torch.tensor([c[0] for c in chunk], device=device)
            batch = {
                "acc": w["acc"][wi],
                "beat_s": w["beat_s"][wi],
                "tags": torch.from_numpy(np.stack([c[3] for c in chunk])).to(device),
            }
            gen = sample(model, batch, sc)
            hit.append(gen["hit"].cpu().numpy().astype(np.uint8)), vel.append(gen["vel"].cpu().numpy().astype(np.uint8))
            off.append(gen["off"].cpu().numpy().astype(np.uint8))
        name = f"gen_g{g}.npz"
        np.savez(out / name, hit=np.concatenate(hit), vel=np.concatenate(vel), off=np.concatenate(off))
        # gold grid of the same windows (ceiling), once
        if not (out / "gold.npz").exists():
            np.savez(
                out / "gold.npz",
                hit=w["hit"].cpu().numpy().astype(np.uint8),
                vel=w["vel"].cpu().numpy().astype(np.uint8),
                off=w["off"].cpu().numpy().astype(np.uint8),
                step_s=w["step_s"].cpu().numpy(),
            )
        np.save(out / "step_s.npy", w["step_s"].cpu().numpy())
        print(
            f"guidance {g}: {len(reqs)} generations for {len(sel)} windows in {time.time() - t0:.0f} s -> {name}",
            flush=True,
        )


# ---- score (CPU) -----------------------------------------------------------------------------------------------------
def read_window(sl: dict, t0: float, t1: float) -> dict:
    """The window's labels (window_labels_at) plus, for the ordinal tags, the raw value each level is cut from
    (as drumgen.eval.tag_control.read_window; analyze_controls needs it for Spearman / ordering)."""
    labels = dl.window_labels_at(sl, t0, t1)
    i0, i1 = dl.bar_range(sl["bars"], t0, t1)
    bars = sl["bars"][i0:i1]
    n = sum(b.n_hits for b in bars)
    dens = [x for x in sl["density"][i0:i1] if x is not None]
    idx, counted = [], []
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


def splice(song: dl.Song, hits: list[dl.Hit], t0: float, t1: float) -> dict:
    """The hits replace the window's drums inside the raw song (as tag_control.splice_score)."""
    lo, hi = round(t0 * 100), round(t1 * 100)
    keep = [h for h in song.hits if not (lo <= round(h.t * 100) < hi)]
    new = dl.Song(
        song.path, sorted(keep + hits, key=lambda h: h.t), song.downbeats, song.beats, song.ts_changes, song.end
    )
    return read_window(dl.song_labels(new), t0, t1)


def alone(song: dl.Song, hits: list[dl.Hit], t0: float, t1: float) -> dict:
    """The hits alone on the window's real beat grid (label_eval.label_events; window starts at 0)."""
    g = window_grid(song, t0, t1)
    rel = [dl.Hit(h.t - t0, h.art, h.role, h.vel) for h in hits]
    s = dl.Song("window", rel, g["downbeats"], g["beats"], g["ts_changes"], t1 - t0)
    return read_window(dl.song_labels(s), 0.0, t1 - t0)


def score_hits(song, events: list[int], t0: float, t1: float) -> dict:
    hits = [dl.Hit(h.t + t0, h.art, h.role, h.vel) for h in events_to_hits(events)]
    out = {}
    for name, fn in (("splice", splice), ("alone", alone)):
        try:
            out[name] = fn(song, hits, t0, t1)
        except Exception as e:  # noqa: BLE001  a window the labeller cannot read is a missing row, counted
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    return out


def _work(task: dict) -> dict:
    song = dl.load_song(task["path"])
    t0, t1 = task["start"], task["end"]
    res = {"window": task["window"], "gens": [], "ref": score_hits(song, task["ref_events"], t0, t1)}
    res["orig"] = read_window(dl.song_labels(song), t0, t1)["labels"]  # sanity: must equal the sidecar tags
    for g in task["gens"]:
        res["gens"].append(
            {"gi": g["gi"], "tag": g["tag"], "value": g["value"], **score_hits(song, g["events"], t0, t1)}
        )
    return res


def cmd_score(a) -> None:
    from drumgen.diffusion.export import grid_to_events

    out = Path(a.out)
    req = json.load(open(out / "requests.json"))
    wins, reqs = req["windows"], req["requests"]
    shift = a.grid_shift
    gold = dict(np.load(out / "gold.npz"))
    step_s = gold["step_s"]
    ev_gold = [
        grid_to_events(gold["hit"][i], gold["vel"][i], gold["off"][i], step_s[i], shift) for i in range(len(wins))
    ]
    by_win: dict[int, list[int]] = defaultdict(list)
    for gi, r in enumerate(reqs):
        by_win[r["window"]].append(gi)
    subset = None
    if a.subset_from:
        subset = {w["song_id"] for w in json.load(open(a.subset_from))}
    for gfile in sorted(out.glob("gen_g*.npz")):
        g = gfile.stem.removeprefix("gen_g")
        if (out / f"report_g{g}.json").exists() and not a.force:
            print("skip", gfile.name)
            continue
        z = dict(np.load(gfile))  # load each array once (NpzFile re-reads on every access)
        tasks = []
        for wi, w in enumerate(wins):
            tasks.append(
                {
                    "window": wi,
                    "path": str(Path(a.midi_root) / f"{w['song_id']}.mid"),
                    "start": w["start_s"],
                    "end": w["end_s"],
                    "ref_events": ev_gold[wi],
                    "gens": [
                        {
                            "gi": gi,
                            "tag": reqs[gi]["tag"],
                            "value": reqs[gi]["value"],
                            "events": grid_to_events(z["hit"][gi], z["vel"][gi], z["off"][gi], step_s[wi], shift),
                        }
                        for gi in by_win[wi]
                    ],
                }
            )
        t0 = time.time()
        with mp.get_context("fork").Pool(a.workers) as pool:
            results = []
            for k, r in enumerate(pool.imap(_work, tasks, chunksize=1)):
                results.append(r)
                if k % 20 == 0:
                    print(f"g{g}: {k + 1}/{len(tasks)} windows, {time.time() - t0:.0f} s", flush=True)
        results.sort(key=lambda r: r["window"])
        json.dump(results, open(out / f"scored_g{g}.json", "w"))
        report = build_report(wins, results, analyze, subset)
        json.dump(report, open(out / f"report_g{g}.json", "w"), indent=1)
        print(f"g{g}: scored in {time.time() - t0:.0f} s")


def rows_for(wins, results, scorer: str, tag: str, keep: set[int] | None):
    rows, n_err = [], 0
    for r in results:
        if keep is not None and r["window"] not in keep:
            continue
        w = wins[r["window"]]
        for g in r["gens"]:
            if g["tag"] != tag:
                continue
            s = g[scorer]
            if "error" in s:
                n_err += 1
                continue
            raw = s["raw"].get(tag) if tag in ORDINAL else None
            if tag in ORDINAL and raw is None:
                raw = 0.0
            rows.append(
                {
                    "segment": r["window"],
                    "song_id": w["song_id"],
                    "requested": g["value"],
                    "realized_tag": s["labels"].get(tag),
                    "realized": raw,
                    "ref_tag": w["tags"].get(tag),
                    "n_hits": s["n_hits"],
                    "flags": [],
                }
            )
    return rows, n_err


def build_report(wins, results, analyze, subset) -> dict:
    """Per scorer, per tag: analyze_controls.analyze on all windows (and on the subset); ceilings; sanity."""
    sets = {"all": None}
    if subset:
        sets["tag_control_overlap"] = {i for i, w in enumerate(wins) if w["song_id"] in subset}
    rep: dict = {"n_windows": len(wins)}
    # sanity: labelling the untouched song reproduces the sidecar tags
    ok = {t: [] for t in TAG_REQUESTS}
    for r in results:
        for t in TAG_REQUESTS:
            ok[t].append(r["orig"].get(t) == wins[r["window"]]["tags"].get(t))
    rep["sanity_original_song_equals_sidecar"] = {t: float(np.mean(v)) for t, v in ok.items()}
    for sname, keep in sets.items():
        rep[sname] = {}
        for scorer in SCORERS:
            per_tag = {}
            for tag in TAG_REQUESTS:
                rows, n_err = rows_for(wins, results, scorer, tag, keep)
                if not rows:
                    continue
                a = analyze(rows)
                a["n_label_errors"] = n_err
                # ceiling: the gold grid events of the window, labelled by the same scorer
                refs = [
                    (r["ref"][scorer], wins[r["window"]]["tags"].get(tag))
                    for r in results
                    if (keep is None or r["window"] in keep)
                    and tag in wins[r["window"]]["tags"]
                    and "error" not in r["ref"][scorer]
                ]
                a["ceiling_ref_realized_agrees"] = (
                    float(np.mean([s["labels"].get(tag) == t for s, t in refs])) if refs else None
                )
                per_tag[tag] = a
            rep[sname][scorer] = per_tag
    return rep


def fmt_report(path: str) -> str:
    rep = json.load(open(path))
    lines = []
    for sname in [k for k in rep if k in ("all", "tag_control_overlap")]:
        for scorer in SCORERS:
            if scorer not in rep[sname]:
                continue
            lines.append(f"[{sname} / {scorer}] windows: {rep['n_windows'] if sname == 'all' else 'subset'}")
            lines.append("tag          null-corrected [95% CI]   tag_match  null   rho    order_acc  ceiling  abstain")
            for tag, a in rep[sname][scorer].items():
                m = a["empirical_null_corrected_tag_match"]
                ceil = a["ceiling_ref_realized_agrees"]
                lines.append(
                    f"{tag:12s} {m['mean']:+.3f} [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}]   "
                    f"{a['tag_match']['mean']:.3f}     "
                    f"{a['empirical_null']['mean']:.3f}  {a['rho']['mean'] if 'rho' in a else float('nan'):+.3f}  "
                    f"{a['ordering_acc']['mean'] if 'ordering_acc' in a else float('nan'):.3f}      "
                    f"{float('nan') if ceil is None else ceil:.3f}    "
                    f"{a['abstention']['mean']:.3f}"
                )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--data-dir", required=True)
    g.add_argument("--split", default="validation")
    g.add_argument("--out", required=True)
    g.add_argument("--guidance", type=float, nargs="+", default=[1.0, 2.0])
    g.add_argument("--sampler", default="balanced")
    g.add_argument("--steps", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--max-windows", type=int, default=None, help="first N selected windows (tests)")
    g.add_argument(
        "--songs-from", default=None, metavar="SPLIT.json:WHICH", help="only the songs of val_song_split.json[WHICH]"
    )
    g.add_argument(
        "--tag-control-windows",
        default=None,
        metavar="WINDOWS.json",
        help="use the protocol's frozen windows (eval_sets/tag_control/windows.json) "
        "mapped to the recut grid by song_id + start time",
    )
    g.add_argument(
        "--tags", nargs="+", default=None, choices=list(TAG_REQUESTS), help="request only these tags (default all 7)"
    )
    g.add_argument("--field-guidance", default=None, help="e.g. crashes=2 (diffusion/sample.py)")
    g.add_argument("--quota-rounding", default=None, choices=("round", "stochastic", "carry"))
    g.add_argument("--logit-bias", default=None, help="json {articulation: bias} or list of 22")
    g.add_argument(
        "--remask-n",
        type=int,
        default=0,
        help="remask head: committed cells re-masked per window and round (diffusion/sample.py)",
    )
    g.add_argument(
        "--no-self-cond", action="store_true", help="do not feed the previous prediction to a self-conditioned model"
    )
    g.add_argument("--threads", type=int, default=None)
    g.add_argument("--cpu", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--midi-root", required=True, help="dir with <song_id>.mid of the val songs (the raw files)")
    s.add_argument("--analyze-controls", required=True, help="path of scripts/eval/analyze_controls.py")
    s.add_argument("--grid-shift", type=float, default=0.5)
    s.add_argument("--subset-from", default=None, help="frozen windows.json: also report the songs shared with it")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--force", action="store_true")
    s.add_argument("--print", dest="print_", action="store_true")
    a = ap.parse_args()
    if a.cmd == "generate":
        cmd_generate(a)
    else:
        cmd_score(a)
        for p in sorted(Path(a.out).glob("report_g*.json")):
            print("\n==", p.name)
            print(fmt_report(str(p)))


if __name__ == "__main__":
    main()
