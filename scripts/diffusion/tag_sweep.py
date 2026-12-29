#!/usr/bin/env python
"""Diagnostics for the masked model's tag response and balanced-sampler quotas (no training; CPU is fine).

mass   paired tag sweep at FULL mask (no sampling): for each window and each requested value of a tag (other tags at
       truth), the predicted hit probability mass per articulation and per beat; reports means and paired differences
       against the first value of the tag (song-clustered SE).
       python scripts/diffusion/tag_sweep.py mass --ckpt C --data-dir D --split-file S.json --which tune \\
           --tags fills crashes intensity --out mass.json
decode summarise a scripts/diffusion/control_eval.py generate+score output dir (balanced decoding with the same
       seeds): per requested value: hits / window per articulation group, label hit rate,
       mean raw measure of the labeller.
       python scripts/diffusion/tag_sweep.py decode --dir <control out dir> [--g 1.0]
quota  expected vs realised positive reveals per articulation and round of the balanced sampler, for each --rounding.
       python scripts/diffusion/tag_sweep.py quota --ckpt C --data-dir D --split-file S.json --which tune \\
           --n 200 --steps 4 --out quota.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ART = [
    "kick",
    "snare",
    "snare_rim",
    "snare_xstick",
    "hh_pedal",
    "hh_closed_bow",
    "hh_closed_edge",
    "hh_open_bow",
    "hh_open_edge",
    "ride_bow",
    "ride_bell",
    "ride_edge",
    "crash1_bow",
    "crash1_edge",
    "crash2_bow",
    "crash2_edge",
    "china",
    "splash",
    "tom1",
    "tom2",
    "tom3",
    "tom4",
]
GROUPS = {
    "crash_all": ["crash1_bow", "crash1_edge", "crash2_bow", "crash2_edge", "china", "splash"],
    "toms": ["tom1", "tom2", "tom3", "tom4"],
    "snare": ["snare", "snare_rim", "snare_xstick"],
    "hats": ["hh_pedal", "hh_closed_bow", "hh_closed_edge", "hh_open_bow", "hh_open_edge"],
    "ride": ["ride_bow", "ride_bell", "ride_edge"],
    "kick": ["kick"],
}
GIDX = {g: [ART.index(a) for a in names] for g, names in GROUPS.items()}


def _setup(a):
    import torch

    from drumgen.data.drum_kit import ARTICULATIONS
    from drumgen.diffusion.data import ShardDataset, to_device
    from drumgen.diffusion.eval_split import load_split, spread
    from drumgen.diffusion.model import load_checkpoint

    assert [x.name for x in ARTICULATIONS] == ART
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device("cpu")
    model, cfg = load_checkpoint(a.ckpt, device)
    ds = ShardDataset(a.data_dir, "validation")
    sp = load_split(a.split_file, a.which)
    return torch, model, cfg, ds, sp, to_device, spread


def _windows_per_song(ds, meta_songs, windows, per_song, n):
    by = defaultdict(list)
    for i in windows:
        by[meta_songs[i]].append(i)
    sel = []
    for s in sorted(by):
        ids = by[s]
        sel += [ids[int(j)] for j in np.linspace(0, len(ids) - 1, min(per_song, len(ids))).round()]
    return sel[:n] if n else sel


def song_ids(data_dir):
    out = []
    for p in sorted(Path(data_dir).glob("*.npz")):
        out += [r["song_id"] for r in map(json.loads, open(p.with_suffix(".jsonl"))) if r["split"] == "validation"]
    return out


def cmd_mass(a):
    from drumgen.diffusion.data import TAG_FIELDS, TAG_VALUES

    torch, model, cfg, ds, sp, to_device, spread = _setup(a)
    sids = song_ids(a.data_dir)
    sel = _windows_per_song(ds, sids, sp["windows"], a.per_song, a.n)
    items = [ds[i] for i in sel]
    w = to_device({k: torch.stack([it[k] for it in items]) for k in items[0]}, "cpu")
    gold = ds.tags[sel].astype(np.int64)
    sids_sel = np.array([sids[i] for i in sel])
    values = {"fills": (1, 2, 3), "crashes": (1, 2, 3), "intensity": (1, 2, 3, 4, 5), "density": (1, 2, 3, 4, 5)}
    res = {"n_windows": len(sel), "n_songs": len(set(sids_sel)), "tags": {}}
    mass_fn = lambda hl: torch.sigmoid(hl.float())  # noqa: E731
    for tag in a.tags:
        f = TAG_FIELDS.index(tag)
        per_val = {}
        for v in values[tag]:
            t = gold.copy()
            t[:, f] = 1 + TAG_VALUES[tag].index(v)
            maps = []
            with torch.no_grad():
                for lo in range(0, len(sel), 32):
                    sl = slice(lo, lo + 32)
                    st = torch.zeros(len(range(*sl.indices(len(sel)))), 192, 22, dtype=torch.long)
                    hl = model(st, st, st, w["acc"][sl], torch.from_numpy(t[sl]), w["beat_s"][sl])[0]
                    maps.append(mass_fn(hl).numpy())
            p = np.concatenate(maps)  # [N, T, A]
            art = p.sum(1)  # [N, A]
            beat = p.sum(2).reshape(len(sel), 16, 12).sum(2)  # [N, 16]
            last_beat = p.reshape(len(sel), 4, 4, 12, 22)[:, :, 3].sum(
                2
            )  # [N, bar, A] mass in the 4th beat of each bar
            down = p.reshape(len(sel), 4, 48, 22)[:, :, :6].sum(2)  # [N, bar, A] mass on each bar's first half beat
            per_val[v] = {
                "art": art,
                "beat": beat,
                "group": {g: art[:, ix].sum(1) for g, ix in GIDX.items()},
                "last_beat_tom_snare": last_beat[:, :, GIDX["toms"] + GIDX["snare"]].sum((1, 2)),
                "last_bar_last_beat_tom_snare": last_beat[:, 3][:, GIDX["toms"] + GIDX["snare"]].sum(1),
                "downbeat_crash": down[:, :, GIDX["crash_all"]].sum((1, 2)),
                "total": art.sum(1),
            }
        ref = values[tag][0]

        def clustered(d):  # d [N] paired difference -> mean, SE over songs
            per = {s: d[sids_sel == s].mean() for s in set(sids_sel)}
            x = np.array(list(per.values()))
            return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))

        out = {}
        for v in values[tag]:
            pv = per_val[v]
            row = {
                "mean_total_mass": float(pv["total"].mean()),
                "mean_group_mass": {g: float(x.mean()) for g, x in pv["group"].items()},
                "mean_art_mass": {n: float(x) for n, x in zip(ART, pv["art"].mean(0))},
                "mean_beat_mass": [float(x) for x in pv["beat"].mean(0)],
                "last_beat_tom_snare": float(pv["last_beat_tom_snare"].mean()),
                "last_bar_last_beat_tom_snare": float(pv["last_bar_last_beat_tom_snare"].mean()),
                "downbeat_crash": float(pv["downbeat_crash"].mean()),
            }
            if v != ref:
                base = per_val[ref]
                row["delta_vs_ref"] = {
                    "total": clustered(pv["total"] - base["total"]),
                    **{f"group:{g}": clustered(pv["group"][g] - base["group"][g]) for g in GIDX},
                    "last_beat_tom_snare": clustered(pv["last_beat_tom_snare"] - base["last_beat_tom_snare"]),
                    "last_bar_last_beat_tom_snare": clustered(
                        pv["last_bar_last_beat_tom_snare"] - base["last_bar_last_beat_tom_snare"]
                    ),
                    "downbeat_crash": clustered(pv["downbeat_crash"] - base["downbeat_crash"]),
                    "art": {n: clustered(pv["art"][:, j] - base["art"][:, j]) for j, n in enumerate(ART)},
                    "beat_l1": float(np.abs(pv["beat"].mean(0) - base["beat"].mean(0)).sum()),
                }
            out[str(v)] = row
        res["tags"][tag] = {"ref": ref, "values": out}
        print(
            tag,
            {
                v: (
                    round(o["mean_group_mass"]["crash_all"], 3),
                    round(o["last_bar_last_beat_tom_snare"], 3),
                    round(o["mean_total_mass"], 2),
                )
                for v, o in out.items()
            },
            flush=True,
        )
    json.dump(res, open(a.out, "w"), indent=1)


def cmd_decode(a):
    d = Path(a.dir)
    req = json.load(open(d / "requests.json"))
    gen = np.load(d / f"gen_g{a.g}.npz")["hit"]  # [R, T, A]
    scored = json.load(open(d / f"scored_g{a.g}.json"))
    by_gi = {g["gi"]: g for r in scored for g in r["gens"]}
    rep = json.load(open(d / f"report_g{a.g}.json"))
    out = {}
    for tag in sorted({r["tag"] for r in req["requests"]}):
        vals = sorted({str(r["value"]) for r in req["requests"] if r["tag"] == tag})
        o = {}
        for v in vals:
            ids = [i for i, r in enumerate(req["requests"]) if r["tag"] == tag and str(r["value"]) == v]
            h = gen[ids].astype(np.float64)
            row = {
                "n": len(ids),
                "hits_per_window": float(h.sum((1, 2)).mean()),
                "group_hits": {g: float(h[:, :, ix].sum((1, 2)).mean()) for g, ix in GIDX.items()},
            }
            for scorer in ("splice", "alone"):
                ok = [by_gi[i][scorer] for i in ids if "error" not in by_gi[i][scorer]]
                raw = [s["raw"].get(tag) for s in ok]
                raw = (
                    [0.0 if x is None else x for x in raw]
                    if tag in ("crashes", "fills", "intensity", "density")
                    else []
                )
                rv = [s["labels"].get(tag) for s in ok]
                row[scorer] = {
                    "raw_mean": float(np.mean(raw)) if raw else None,
                    "label_hit_rate": float(np.mean([str(x) == v for x in rv])) if rv else None,
                    "n_ok": len(ok),
                }
            o[v] = row
        m = rep["all"]["splice"].get(tag, {})
        out[tag] = {
            "values": o,
            "null_corrected_match": m.get("empirical_null_corrected_tag_match"),
            "rho": m.get("rho"),
            "ordering_acc": m.get("ordering_acc"),
        }
    json.dump(out, open(d / f"decode_summary_g{a.g}.json", "w"), indent=1)
    for tag, o in out.items():
        print(
            tag,
            "null-corr",
            None if not o["null_corrected_match"] else round(o["null_corrected_match"]["mean"], 3),
            {
                v: (
                    round(r["hits_per_window"], 1),
                    None if r["splice"]["raw_mean"] is None else round(r["splice"]["raw_mean"], 3),
                    round(r["splice"]["label_hit_rate"], 2),
                )
                for v, r in o["values"].items()
            },
        )


def cmd_quota(a):
    from drumgen.diffusion.sample import SampleConfig, sample

    torch, model, cfg, ds, sp, to_device, spread = _setup(a)
    idx = spread(sp["windows"], a.n)
    items = [ds[i] for i in idx]
    w = to_device({k: torch.stack([it[k] for it in items]) for k in items[0]}, "cpu")
    res = {"n": len(idx), "steps": a.steps, "gold_per_window": w["hit"].sum((0, 1)).float().div(len(idx)).tolist()}
    for rounding in a.roundings:
        tr_all = [[] for _ in range(a.steps)]
        hits = torch.zeros(22)
        for lo in range(0, len(idx), 32):
            sl = slice(lo, lo + 32)
            tr: list = []
            out = sample(
                model,
                {k: v[sl] for k, v in w.items() if k in ("acc", "tags", "beat_s")},
                SampleConfig("balanced", a.steps, seed=a.seed + lo, quota_rounding=rounding),
                trace=tr,
            )
            hits += out["hit"].sum((0, 1)).float()
            for k, t in enumerate(tr):
                tr_all[k].append(t)
        rounds = []
        for k, ts in enumerate(tr_all):
            e = torch.cat([t["expected_pos"] for t in ts]).sum(0)
            n = torch.cat([t["n_pos"] for t in ts]).sum(0).float()
            small = torch.cat([t["expected_pos"] for t in ts])
            nn_ = torch.cat([t["n_pos"] for t in ts])
            rounds.append(
                {
                    "expected_pos": e.tolist(),
                    "realized_pos": n.tolist(),
                    "frac_small_quota_zero": [
                        float(((small[:, j] > 0) & (small[:, j] < 0.5) & (nn_[:, j] == 0)).float().mean())
                        for j in range(22)
                    ],
                    "frac_cells_with_small_quota": [
                        float(((small[:, j] > 0) & (small[:, j] < 0.5)).float().mean()) for j in range(22)
                    ],
                }
            )
        tot_e = np.sum([r["expected_pos"] for r in rounds], 0)
        tot_n = np.sum([r["realized_pos"] for r in rounds], 0)
        res[rounding] = {
            "rounds": rounds,
            "total_expected_pos": tot_e.tolist(),
            "total_realized_pos": tot_n.tolist(),
            "ratio_realized_expected": [float(x / e) if e > 0 else None for x, e in zip(tot_n, tot_e)],
            "hits_per_window": (hits / len(idx)).tolist(),
        }
        print(
            rounding,
            {
                ART[j]: (round(float(tot_e[j]) / len(idx), 2), round(float(tot_n[j]) / len(idx), 2))
                for j in (10, 13, 15, 16, 17, 18, 19, 20, 21)
            },
            flush=True,
        )
    json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("mass", "quota"):
        p = sub.add_parser(name)
        p.add_argument("--ckpt", required=True)
        p.add_argument("--data-dir", required=True)
        p.add_argument("--split-file", required=True)
        p.add_argument("--which", default="tune")
        p.add_argument("--out", required=True)
        p.add_argument("--n", type=int, default=None)
        p.add_argument("--threads", type=int, default=4)
        if name == "mass":
            p.add_argument("--tags", nargs="+", default=["fills", "crashes", "intensity"])
            p.add_argument("--per-song", type=int, default=1)
        else:
            p.add_argument("--steps", type=int, default=4)
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--roundings", nargs="+", default=["round", "stochastic", "carry"])
    d = sub.add_parser("decode")
    d.add_argument("--dir", required=True)
    d.add_argument("--g", default="1.0")
    a = ap.parse_args()
    {"mass": cmd_mass, "decode": cmd_decode, "quota": cmd_quota}[a.cmd](a)


if __name__ == "__main__":
    main()
