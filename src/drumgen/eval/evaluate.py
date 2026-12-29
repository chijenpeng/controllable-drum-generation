"""Score generated drum parts against their references.

Usage:
    python scripts/eval/evaluate.py --manifest outputs/gen_test/manifest.jsonl [--tol 0.05] \
        [--midi-root data/raw/gigamidi/val300]

Writes ``metrics.json`` (per-example rows + mean/std) next to the manifest and
prints the aggregate table.

Requested drum_labels tags (``tags`` of a manifest row) are scored on the realized tags of the generated drums:
``match_<key>`` (1 when the realized tag equals the requested one; a realized None is a miss), ``absdiff_<key>`` for
integer tags, and ``ceiling_<key>`` / ``ceiling_absdiff_<key>``: the same score for the reference drums labelled on
their own. A 20 s window labelled alone does not always get its in-song label (groove about 57%, fills 84%, the others
93-98%), so read ``match_`` next to ``ceiling_``. ``--midi-root`` (the folder of the source MIDI files, found by
``song_id`` = file stem) gives the real beat grid; without it a constant grid from bpm and time signature is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from drumgen.data import drum_kit
from drumgen.data.drum_labels import CONTROL_KEYS
from drumgen.data.label_eval import WindowLabeler, score_window
from drumgen.eval.metrics import aggregate, evaluate_pair, song_bootstrap


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tol", type=float, default=0.05, help="onset tolerance (s)")
    ap.add_argument("--out", default=None, help="metrics json (default: next to manifest)")
    ap.add_argument(
        "--midi-root",
        default=None,
        help="folder of the source MIDI files (searched recursively for <song_id>.mid) for the real beat "
        "grid when labelling the generated drums; default: a constant grid from bpm and meter",
    )
    args = ap.parse_args(argv)
    labeler = WindowLabeler(args.midi_root)

    rows = []
    with open(args.manifest) as f:
        lines = [ln for ln in f if ln.strip()]
    for line in lines:
        r = json.loads(line)
        if not r.get("ref"):
            continue
        ref = r["ref"]
        if r.get("ref_kit") and not r.get("kit"):
            ref, _ = drum_kit.kit_events_to_gm(ref)  # kit references vs. a GM-generating model
        m = evaluate_pair(
            r["gen"],
            ref,
            bpm=r["bpm"],
            time_signature=r["time_signature"],
            duration_s=r["duration_s"],
            tol=args.tol,
            kit=bool(r.get("kit", False)),
        )
        tags = r.get("tags") or {}
        m["_grid"] = "-"
        if r.get("kit") and any(k in tags for k in CONTROL_KEYS):
            m.update(
                score_window(
                    tags,
                    r["gen"],
                    r["ref"],
                    labeler,
                    song_id=r.get("song_id", "?"),
                    start=r.get("start") or 0.0,
                    duration_s=r["duration_s"],
                    bpm=r["bpm"],
                    time_signature=r["time_signature"],
                )
            )
            m["_grid"] = labeler.last_grid
        m["dir"] = r["dir"]
        m["song_id"] = r.get("song_id", "?")
        m["start"] = r.get("start")
        rows.append(m)
    skip = ("dir", "song_id", "start", "_grid")
    agg = aggregate([{k: v for k, v in r.items() if k not in skip} for r in rows])
    for k in agg:
        _mean, lo, hi = song_bootstrap(rows, k)
        agg[k]["ci95_song"] = [lo, hi]
    n_songs = len({r["song_id"] for r in rows})
    out = Path(args.out or Path(args.manifest).with_name("metrics.json"))
    out.write_text(json.dumps({"n": len(rows), "n_songs": n_songs, "aggregate": agg, "rows": rows}, indent=2))
    print(f"{len(rows)} examples from {n_songs} songs (95% CI: song-level bootstrap)")
    grids = {g: sum(r["_grid"] == g for r in rows) for g in ("midi", "constant")}
    if any(grids.values()):
        print(
            f"  tags labelled on the real beat grid in {grids['midi']} windows, "
            f"on a constant grid in {grids['constant']}"
        )

    def show(name: str, k: str) -> None:
        lo, hi = agg[k]["ci95_song"]
        print(f"  {name:18s} {agg[k]['mean']:.3f}  [{lo:.3f}, {hi:.3f}]")

    for k in [
        "onset_f1",
        "onset_precision",
        "onset_recall",
        "f1_kick",
        "f1_snare",
        "f1_hh_closed",
        "density_ratio",
        "class_jsd",
        "groove_sim",
        "layer_acc",
        "layer_acc_within1",
    ]:
        if k in agg:
            show(k, k)
    if any(f"match_{k}" in agg for k in CONTROL_KEYS):
        print("  requested tag realized by the generated drums (match_) and by the reference drums (ceiling_):")
        for k in CONTROL_KEYS:
            if f"match_{k}" in agg:
                show(f"match_{k}", f"match_{k}")
                if f"ceiling_{k}" in agg:
                    show(f"ceiling_{k}", f"ceiling_{k}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
