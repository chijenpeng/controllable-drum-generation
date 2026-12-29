"""Song-level analysis of control sweeps produced by ``control_eval.py``.

For ordinal controls (density, intensity, fills, crashes) every test segment
was generated at all requested levels, so the response is analysed *within*
segment: Spearman rho between requested level and realized feature, pairwise
ordering accuracy (share of level pairs whose realized values are in the
requested order; ties count 1/2), and the realized range (max level minus min
level).  For categorical controls (timekeeper, feel, subdivision) it reports
the realized-tag match rate per requested value and the share of segments
whose output changes with the request.  All means come with 95 % confidence
intervals from resampling songs.

Usage:
    python scripts/eval/analyze_controls.py outputs/ctrl_density outputs/ctrl_feel ... [--out report.json]
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from drumgen.eval.metrics import song_bootstrap


def analyze(rows: list[dict]) -> dict:
    by_seg: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_seg[r["segment"]].append(r)
    levels = sorted({r["requested"] for r in rows}, key=str)
    ordinal = all(isinstance(lv, int) for lv in levels) and all(r.get("realized") is not None for r in rows)
    chance = 1.0 / len(levels)
    out: dict = {
        "levels": levels,
        "n_segments": len(by_seg),
        "n_songs": len({r["song_id"] for r in rows}),
        "uniform_chance": chance,
    }
    per_seg = []
    for rs in by_seg.values():
        rs = sorted(rs, key=lambda r: str(r["requested"]))
        row: dict = {"song_id": rs[0]["song_id"]}
        if ordinal:
            req = np.array([r["requested"] for r in rs], dtype=float)
            real = np.array([r["realized"] for r in rs], dtype=float)
            row["rho"] = float(spearmanr(req, real)[0]) if np.ptp(real) > 0 else 0.0
            pairs = [(a, b) for a, b in itertools.combinations(range(len(rs)), 2) if req[a] != req[b]]
            score = 0.0
            for a, b in pairs:
                lo, hi = (a, b) if req[a] < req[b] else (b, a)
                score += 1.0 if real[hi] > real[lo] else 0.5 if real[hi] == real[lo] else 0.0
            row["ordering_acc"] = score / max(len(pairs), 1)
            row["range"] = float(real[np.argmax(req)] - real[np.argmin(req)])
        matches = [r["realized_tag"] == r["requested"] for r in rs]
        empirical_null = float(
            np.mean([realized.get("realized_tag") == requested["requested"] for realized in rs for requested in rs])
        )
        observed = [r for r in rs if r.get("realized_tag") is not None]
        changed = [r for r in rs if r.get("ref_tag") is not None and r["requested"] != r["ref_tag"]]
        row["tag_match"] = float(np.mean(matches))
        row["chance_corrected_tag_match"] = (row["tag_match"] - chance) / (1.0 - chance)
        row["empirical_null"] = empirical_null
        row["empirical_null_corrected_tag_match"] = (
            (row["tag_match"] - empirical_null) / (1.0 - empirical_null) if empirical_null < 1.0 else float("nan")
        )
        row["abstention"] = float(np.mean([r.get("realized_tag") is None for r in rs]))
        row["tag_match_nonabstained"] = (
            float(np.mean([r["realized_tag"] == r["requested"] for r in observed])) if observed else float("nan")
        )
        row["request_match_when_changed"] = (
            float(np.mean([r["realized_tag"] == r["requested"] for r in changed])) if changed else float("nan")
        )
        row["reference_retention_when_changed"] = (
            float(np.mean([r["realized_tag"] == r["ref_tag"] for r in changed])) if changed else float("nan")
        )
        row["changes_with_request"] = float(len({json.dumps(r["realized_tag"]) for r in rs}) > 1)
        per_seg.append(row)
    diagnostic_keys = [
        "tag_match",
        "chance_corrected_tag_match",
        "empirical_null",
        "empirical_null_corrected_tag_match",
        "abstention",
        "tag_match_nonabstained",
        "request_match_when_changed",
        "reference_retention_when_changed",
        "changes_with_request",
    ]
    for key in (["rho", "ordering_acc", "range"] if ordinal else []) + diagnostic_keys:
        mean, lo, hi = song_bootstrap(per_seg, key)
        out[key] = {"mean": mean, "ci95": [lo, hi]}
    # Reference retention can be indistinguishable from a majority-class bias.
    # Report it separately by reference class, then estimate a marginal null by
    # shuffling segment-level reference labels between segments.
    ref_class: dict[str, list[dict]] = defaultdict(list)
    segment_rows = list(by_seg.values())
    for rs, summary in zip(segment_rows, per_seg):
        refs = [r.get("ref_tag") for r in rs if r.get("ref_tag") is not None]
        if refs:
            ref_class[str(refs[0])].append(summary)
    out["reference_retention_per_class"] = {
        ref: {
            "n_segments": len(summaries),
            "retention": song_bootstrap(summaries, "reference_retention_when_changed"),
        }
        for ref, summaries in ref_class.items()
    }
    rows_and_refs = [
        (rs, ref)
        for rs in segment_rows
        if (ref := next((r.get("ref_tag") for r in rs if r.get("ref_tag") is not None), None)) is not None
    ]
    if len(rows_and_refs) > 1:
        rng = np.random.default_rng(0)
        nulls = []
        refs_array = np.array([ref for _, ref in rows_and_refs], dtype=object)
        for _ in range(2000):
            shuffled = rng.permutation(refs_array)
            values = []
            for (rs, _), ref in zip(rows_and_refs, shuffled):
                changed = [r for r in rs if r["requested"] != ref]
                if changed:
                    values.extend(r.get("realized_tag") == ref for r in changed)
            if values:
                nulls.append(float(np.mean(values)))
        if nulls:
            out["reference_retention_marginal_null"] = {
                "mean": float(np.mean(nulls)),
                "interval95": [float(np.quantile(nulls, 0.025)), float(np.quantile(nulls, 0.975))],
            }
    # per requested level
    lvl = {}
    for lv in levels:
        rs = [r for r in rows if r["requested"] == lv]
        entry = {
            "tag_match": song_bootstrap(
                [{"song_id": r["song_id"], "m": float(r["realized_tag"] == lv)} for r in rs], "m"
            )
        }
        if ordinal:
            entry["realized"] = song_bootstrap([{"song_id": r["song_id"], "v": r["realized"]} for r in rs], "v")
        lvl[str(lv)] = entry
    out["per_level"] = lvl
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="control_eval output directories (contain rows.jsonl)")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--tempo-audit", default=None, help="JSON from audit_tempo_maps.py; also report stable/change strata"
    )
    args = ap.parse_args(argv)
    tempo_audit = json.loads(Path(args.tempo_audit).read_text()) if args.tempo_audit else None
    tempo_songs = tempo_audit.get("songs", tempo_audit) if tempo_audit else None
    report = {}
    for d in args.dirs:
        with open(Path(d) / "rows.jsonl") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        name = (
            json.loads((Path(d) / "summary.json").read_text())["control"]
            if (Path(d) / "summary.json").is_file()
            else Path(d).name
        )
        report[name] = analyze(rows)
        if tempo_songs is not None:
            by_status = {
                "stable": [
                    r for r in rows if not tempo_songs.get(r["song_id"], {}).get("has_true_tempo_change", False)
                ],
                "changed": [r for r in rows if tempo_songs.get(r["song_id"], {}).get("has_true_tempo_change", False)],
            }
            report[name]["tempo_strata"] = {
                status: analyze(stratum) for status, stratum in by_status.items() if stratum
            }
        r = report[name]
        print(f"\n== {name}: {r['n_segments']} segments from {r['n_songs']} songs")
        print(f"  {'uniform_chance':22s} {r['uniform_chance']:7.3f}")
        for key in (
            "rho",
            "ordering_acc",
            "range",
            "tag_match",
            "chance_corrected_tag_match",
            "empirical_null",
            "empirical_null_corrected_tag_match",
            "abstention",
            "tag_match_nonabstained",
            "request_match_when_changed",
            "reference_retention_when_changed",
            "changes_with_request",
        ):
            if key in r:
                m, (lo, hi) = r[key]["mean"], r[key]["ci95"]
                print(f"  {key:22s} {m:7.3f}  [{lo:.3f}, {hi:.3f}]")
        for lv, e in r["per_level"].items():
            extra = (
                f"  realized {e['realized'][0]:.3f} [{e['realized'][1]:.3f}, {e['realized'][2]:.3f}]"
                if "realized" in e
                else ""
            )
            print(
                f"    level {lv:>10s}: tag match {e['tag_match'][0]:.3f} "
                f"[{e['tag_match'][1]:.3f}, {e['tag_match'][2]:.3f}]{extra}"
            )
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
