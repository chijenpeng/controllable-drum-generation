#!/usr/bin/env python
"""Checks of a ``scripts/data/recut_build.py`` output (all CPU, no model).

  roundtrip   gold drums -> grid -> MIDI (export formula of docs/grid_format.md) -> class-matched onset F1 vs gold
  audit       tempo_audit's offset metric (start / end distance to the true bar lines) on the new windows
  crosscheck  new window starts vs the old builder's, for songs with one tempo and one 4/4 meter
  align       drum-to-grid alignment score (songs_recut.jsonl): histogram with / without tempo changes, threshold
  summary     songs / windows / drop reasons vs the old dataset

Each prints JSON and writes it to ``<recut dir>/eval/<name>.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from drumgen.ar.vocab import TIME_RESOLUTION
from drumgen.data.grid import GRID_KEYS, decode_window
from drumgen.eval import metrics

_SEG_RE = re.compile(r'^\{"song_id":"([0-9a-zA-Z_.-]+)","split":"[^"]*","start":([-0-9.eE]+),"end":([-0-9.eE]+),')


def read_starts(path: Path) -> dict[str, list[tuple[float, float]]]:
    """song_id -> [(start, end)] of an AR jsonl (regex on the fixed field order of Segment.to_dict)."""
    out: dict[str, list[tuple[float, float]]] = {}
    with open(path) as f:
        for line in f:
            m = _SEG_RE.match(line)
            if m:
                out.setdefault(m[1], []).append((float(m[2]), float(m[3])))
            else:
                d = json.loads(line)
                out.setdefault(d["song_id"], []).append((d["start"], d["end"]))
    return out


def ar_name(split: str) -> str:
    return "train.jsonl" if split == "train" else f"{split}.jsonl"


def save(root: Path, name: str, obj: dict) -> None:
    (root / "eval").mkdir(exist_ok=True)
    (root / "eval" / f"{name}.json").write_text(json.dumps(obj, indent=2))
    print(json.dumps(obj, indent=2))


# --------------------------------------------------------------------------------------------------------------
def iter_shards(root: Path, split: str, grid: str = "grid"):
    d = root / grid / split if (root / grid / split).is_dir() else root / grid  # old layout / flat layout
    for npz in sorted(d.glob("*.npz")):
        side = [json.loads(line) for line in open(npz.with_suffix(".jsonl"))]
        yield np.load(npz), side


def cmd_roundtrip(a) -> None:
    root, split = Path(a.dir), a.split
    # choose windows: all of them, or a seeded sample of `--sample`
    n_total = sum(len(s) for _, s in iter_shards(root, split, a.grid))
    rng = np.random.default_rng(a.seed)
    pick = set(rng.choice(n_total, size=min(a.sample, n_total), replace=False).tolist()) if a.sample else None
    picked: list[tuple[dict, dict]] = []  # (arrays of one window, sidecar row)
    g = 0
    for arr, side in iter_shards(root, split, a.grid):
        data = {k: arr[k] for k in GRID_KEYS}
        for i, row in enumerate(side):
            if pick is None or g in pick:
                picked.append(({k: data[k][i] for k in GRID_KEYS}, row))
            g += 1
    want = {row["ar_line"] for _, row in picked}
    gold: dict[int, dict] = {}
    with open(root / ar_name(split)) as f:
        for i, line in enumerate(f):
            if i in want:
                gold[i] = json.loads(line)
    tols = [0.05, 0.025]
    rows: dict[str, list] = {"offsets": [], "centre": []}
    n_gold = n_grid = n_coll = n_exp = 0
    bin_hist = np.zeros(8, dtype=np.int64)
    for arrays, row in picked:
        seg = gold[row["ar_line"]]
        ref = seg["drums"]
        s_tick = round(row["start_s"] * TIME_RESOLUTION)
        e_tick = round(row["end_s"] * TIME_RESOLUTION)
        n_gold += len(ref) // 3
        n_grid += row["n_hits_grid"]
        n_coll += row["n_collisions"]
        bin_hist += np.bincount(arrays["off"][arrays["hit"] == 1].astype(np.int64), minlength=8)
        for key, with_off in (("offsets", True), ("centre", False)):
            t, art, layer = decode_window(arrays["hit"], arrays["vel"], arrays["off"], arrays["step_s"], with_off)
            tick = np.rint(t * TIME_RESOLUTION).astype(np.int64) - s_tick
            keep = (tick >= 0) & (tick < e_tick - s_tick)  # the AR window is half-open
            from drumgen.data.grid import hits_to_events

            gen = hits_to_events(tick[keep] / TIME_RESOLUTION, art[keep], layer[keep])
            if with_off:
                n_exp += int(keep.sum())
            dur = (e_tick - s_tick) / TIME_RESOLUTION
            for tol in tols:
                r = metrics.evaluate_pair(
                    gen, ref, bpm=seg["bpm"], time_signature="4/4", duration_s=dur, tol=tol, kit=True
                )
                rows[key].append((tol, r))
    out = {
        "dir": str(root),
        "grid": a.grid,
        "split": split,
        "windows": len(picked),
        "tolerances_s": tols,
        "gold_hits": n_gold,
        "grid_hits_before_collisions": n_grid,
        "collisions": n_coll,
        "exported_hits_in_window": n_exp,
        "collision_rate": n_coll / max(n_grid, 1),
        "frac_gold_hits_lost_to_collisions": n_coll / max(n_gold, 1),
        "net_edge_difference_over_gold": (n_grid - n_gold) / max(n_gold, 1),
        "frac_gold_hits_not_exported": 1 - n_exp / max(n_gold, 1),
        "off_bin_share": (bin_hist / max(bin_hist.sum(), 1)).round(4).tolist(),
    }
    for key in rows:
        for tol in tols:
            rs = [r for t, r in rows[key] if t == tol]
            agg = {
                m: float(np.nanmean([r[m] for r in rs]))
                for m in (
                    "onset_f1_class",
                    "onset_precision_class",
                    "onset_recall_class",
                    "onset_f1_class_macro",
                    "onset_f1",
                    "layer_acc",
                    "layer_acc_within1",
                )
            }
            tp = sum(r["onset_precision_class"] * r["n_gen"] for r in rs)
            pf = 2 * tp / max(sum(r["n_gen"] + r["n_ref"] for r in rs), 1)
            agg["onset_f1_class_pooled"] = pf
            out[f"{key}_tol{int(tol * 1000)}ms"] = agg
    save(root, a.name or f"roundtrip_{split}_{a.grid}", out)


# --------------------------------------------------------------------------------------------------------------
_AUDIT = {}


def _audit_mod(path: str):
    if path in _AUDIT:
        return _AUDIT[path]
    spec = importlib.util.spec_from_file_location("tempo_audit_audit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _AUDIT[path] = mod
    return mod


def _audit_song(args):
    path, wins, audit_py = args
    import mido

    mod = _audit_mod(audit_py)
    maps = mod.SongMaps(mido.MidiFile(path))
    D = maps.downbeats(max(e for _, e in wins) + 60.0)
    st = np.array([s for s, _ in wins])
    en = np.array([e for _, e in wins])
    k = np.clip(np.searchsorted(D, st), 1, len(D) - 1)
    k = np.where(np.abs(D[k - 1] - st) <= np.abs(D[k] - st), k - 1, k)
    kk = np.minimum(k + 4, len(D) - 1)
    return ((st - D[k]) * 1e3).tolist(), ((en - D[kk]) * 1e3).tolist()


def cmd_audit(a) -> None:
    root, split = Path(a.dir), a.split
    starts = read_starts(root / ar_name(split))
    jobs = [(str(Path(a.raw) / f"{sid}.mid"), w, a.audit_py) for sid, w in starts.items()]
    so, eo = [], []
    with Pool(a.workers) as pool:
        for s, e in pool.imap(_audit_song, jobs, chunksize=8):
            so += s
            eo += e
    so, eo = np.abs(np.array(so)), np.abs(np.array(eo))
    out = {"dir": str(root), "split": split, "windows": len(so), "songs": len(jobs)}
    for name, v in (("start_offset_ms", so), ("end_drift_ms", eo)):
        out[name] = {
            "max": float(v.max()),
            "p99": float(np.percentile(v, 99)),
            "p50": float(np.percentile(v, 50)),
            "gt_1ms": float((v > 1).mean()),
            "gt_10ms": float((v > 10).mean()),
            "gt_30ms": float((v > 30).mean()),
            "gt_60ms": float((v > 60).mean()),
        }
    out["either_end_gt_30ms"] = float(((so > 30) | (eo > 30)).mean())
    save(root, a.name or f"audit_{split}", out)


# --------------------------------------------------------------------------------------------------------------
def explain_rounding(ids, old, new, rows, raw: str) -> dict:
    """Of the old windows (same count as new) that start > 1.5 ms from the new ones: how many sit exactly where the old
    builder's 0.1-bpm-rounded first tempo puts them (``new_start * true_bpm / rounded_bpm``)?"""
    import mido

    from drumgen.data.barlines import TickMap

    bpm_first = {r["song_id"]: r["bpm_first"] for r in rows}
    tot = bad_n = expl = skipped = 0
    for sid in ids:
        o = np.array(sorted(s for s, _ in old.get(sid, [])))
        n = np.array(sorted(s for s, _ in new.get(sid, [])))
        if len(o) != len(n) or not len(o):
            skipped += len(o)
            continue
        tot += len(o)
        bad = np.abs(o - n) > 0.0015
        if not bad.any():
            continue
        b = float(TickMap(mido.MidiFile(str(Path(raw) / f"{sid}.mid"))).bpm_at(0))
        ok = np.abs(n * b / bpm_first[sid] - o) <= 0.0016
        bad_n += int(bad.sum())
        expl += int((bad & ok).sum())
    return {
        "windows_compared": tot,
        "windows_in_songs_with_different_counts_skipped": skipped,
        "start_gt_1.5ms": bad_n,
        "explained_by_bpm_rounding": expl,
    }


def cmd_crosscheck(a) -> None:
    root, split = Path(a.dir), a.split
    rows = [json.loads(line) for line in open(root / "songs_recut.jsonl")]
    rows = [r for r in rows if "quarantine" not in r]
    done = {r["song_id"] for r in rows}
    simple = {r["song_id"] for r in rows if r["n_tempo_values"] == 1 and r["meters"] == ["4/4"]}
    old = {k: v for k, v in read_starts(Path(a.old)).items() if k in done}
    new = read_starts(root / ar_name(split))
    out = {"dir": str(root), "old": a.old, "songs_processed_ok": len(done), "songs_single_tempo_44": len(simple)}
    for label, ids in (("single_tempo_single_44", simple), ("all_ok_songs", done)):
        n_old = n_new = m_old = m_new = 0
        diffs: list[float] = []
        for sid in ids:
            o = np.array(sorted(s for s, _ in old.get(sid, [])))
            n = np.array(sorted(s for s, _ in new.get(sid, [])))
            n_old += len(o)
            n_new += len(n)
            if len(o) and len(n):
                j = np.searchsorted(n, o)
                cand = np.stack([n[np.clip(j - 1, 0, len(n) - 1)], n[np.clip(j, 0, len(n) - 1)]])
                d = np.abs(cand - o).min(axis=0)
                diffs += d.tolist()
                m_old += int((d <= 0.0015).sum())
                j2 = np.searchsorted(o, n)
                cand2 = np.stack([o[np.clip(j2 - 1, 0, len(o) - 1)], o[np.clip(j2, 0, len(o) - 1)]])
                m_new += int((np.abs(cand2 - n).min(axis=0) <= 0.0015).sum())
        dd = np.array(diffs) if diffs else np.array([math.nan])
        expl = explain_rounding(ids, old, new, rows, a.raw) if a.raw and label.startswith("single") else None
        out[label] = {
            "mismatch_vs_bpm_rounding": expl,
            "old_windows": n_old,
            "new_windows": n_new,
            "old_windows_with_new_start_within_1.5ms": m_old / max(n_old, 1),
            "new_windows_with_old_start_within_1.5ms": m_new / max(n_new, 1),
            "old_within_10ms": float((dd <= 0.01).mean()),
            "old_within_30ms": float((dd <= 0.03).mean()),
        }
    save(root, a.name or f"crosscheck_{split}", out)


# --------------------------------------------------------------------------------------------------------------
def cmd_align(a) -> None:
    root = Path(a.dir)
    rows = [json.loads(line) for line in open(root / "songs_recut.jsonl")]
    rows = [r for r in rows if r.get("align_score") is not None and r["align_hits"] >= a.min_hits]
    edges = np.round(np.arange(0, 1.0001, 0.05), 2)
    out = {"dir": str(root), "min_hits": a.min_hits, "songs": len(rows), "bin_edges": edges.tolist()}
    for label, sel in (
        ("tempo_change", lambda r: r["n_tempo_values"] > 1),
        ("no_tempo_change", lambda r: r["n_tempo_values"] == 1),
        ("all", lambda r: True),
    ):
        sc = np.array([r["align_score"] for r in rows if sel(r)])
        h, _ = np.histogram(sc, bins=edges)
        out[label] = {
            "n": int(len(sc)),
            "hist": h.tolist(),
            "mean": float(sc.mean()),
            "quantiles": {q: float(np.quantile(sc, q / 100)) for q in (1, 5, 10, 25, 50, 75, 90)},
        }
    w = np.array([r["n_windows_kept"] for r in rows])
    sc_all = np.array([r["align_score"] for r in rows])
    tc = np.array([r["n_tempo_values"] > 1 for r in rows])
    thr_tab = []
    for thr in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9):
        bad = sc_all < thr
        thr_tab.append(
            {
                "threshold": thr,
                "songs_below": int(bad.sum()),
                "frac_songs_below": float(bad.mean()),
                "windows_below": int(w[bad].sum()),
                "frac_windows_below": float(w[bad].sum() / max(w.sum(), 1)),
                "tempo_change_songs_below": int((bad & tc).sum()),
                "no_change_songs_below": int((bad & ~tc).sum()),
            }
        )
    out["threshold_table"] = thr_tab
    save(root, a.name or "align", out)


# --------------------------------------------------------------------------------------------------------------
def cmd_summary(a) -> None:
    root = Path(a.dir)
    st = json.load(open(root / "stats.json"))
    rows = [json.loads(line) for line in open(root / "songs_recut.jsonl")]
    old = json.load(open(a.old_stats)) if a.old_stats else {}
    split = a.split
    ok = [r for r in rows if "quarantine" not in r]
    meters = Counter()
    for r in ok:
        for m, n in r["bars_by_meter"].items():
            meters[m] += n
    tot_bars = sum(meters.values())
    win_by_regime = Counter()
    for r in ok:
        key = (
            "tempo+meter"
            if r["tempo_changed"] and r["meter_changed"]
            else "tempo only"
            if r["tempo_changed"]
            else "meter only"
            if r["meter_changed"]
            else "no change"
        )
        win_by_regime[key] += r["n_windows_kept"]
    old_by_regime: Counter = Counter()
    if a.old_ar:
        old_w = {k: len(v) for k, v in read_starts(Path(a.old_ar)).items()}
        for r in rows:
            key = (
                "quarantined"
                if "quarantine" in r
                else "tempo+meter"
                if r["tempo_changed"] and r["meter_changed"]
                else "tempo only"
                if r["tempo_changed"]
                else "meter only"
                if r["meter_changed"]
                else "no change"
            )
            old_by_regime[key] += old_w.get(r["song_id"], 0)
    out = {
        "dir": str(root),
        "split": split,
        "old_windows_by_song_regime": dict(old_by_regime),
        "tracks": st["tracks"],
        "new": st["splits"].get(split),
        "old": old.get("splits", {}).get(split),
        "old_tracks": old.get("tracks"),
        "old_window_audit": old.get("window_audit", {}).get("overall"),
        "new_window_audit": st["window_audit"],
        "other": st["other"],
        "quarantine": Counter(r["quarantine"] for r in rows if "quarantine" in r),
        "bars_by_meter": dict(meters.most_common()),
        "bar_share_by_meter": {k: round(v / tot_bars, 4) for k, v in meters.most_common(8)},
        "songs_by_regime_windows_kept": dict(win_by_regime),
        "songs_with_tempo_change": sum(r["tempo_changed"] for r in ok),
        "songs_with_meter_change": sum(r["meter_changed"] for r in ok),
        "songs_ok": len(ok),
    }
    save(root, a.name or f"summary_{split}", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (
        ("roundtrip", cmd_roundtrip),
        ("audit", cmd_audit),
        ("crosscheck", cmd_crosscheck),
        ("align", cmd_align),
        ("summary", cmd_summary),
    ):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True, help="recut_build.py output dir")
        p.add_argument("--split", default="train")
        p.add_argument("--name", default=None)
        p.set_defaults(fn=fn)
        if name == "roundtrip":
            p.add_argument("--sample", type=int, default=None)
            p.add_argument("--grid", default="grid", help="grid dir: grid (docs/grid_format.md) or grid_centred")
            p.add_argument("--seed", type=int, default=0)
        if name == "audit":
            p.add_argument("--raw", required=True, help="directory of the MIDI files")
            p.add_argument("--audit-py", required=True, help="path of the external tempo_audit audit.py")
            p.add_argument("--workers", type=int, default=4)
        if name == "crosscheck":
            p.add_argument("--old", required=True, help="old AR jsonl (train.jsonl / validation.jsonl)")
            p.add_argument("--raw", default=None, help="MIDI dir: also explain mismatches by 0.1-bpm rounding")
        if name == "align":
            p.add_argument("--min-hits", type=int, default=50)
        if name == "summary":
            p.add_argument("--old-stats", default=None)
            p.add_argument("--old-ar", default=None, help="old AR jsonl: windows of the old data per song regime")
    a = ap.parse_args()
    if hasattr(a, "audit_py"):
        a.audit_py = str(Path(a.audit_py).expanduser())
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
