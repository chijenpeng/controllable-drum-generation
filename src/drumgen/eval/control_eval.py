"""Measure how well generated drums follow a control tag.

For each test segment and each requested level of ``--control``, the prompt is
rewritten with that level (other tags kept), drums are generated, and the
*realized* tag is computed with the rules that labelled the training data
(``data/drum_labels.py``, on the real beat grid of the source MIDI file when
``--midi-root`` is given, else on a constant grid from bpm and meter).
Reports the match rate per requested level (a realized None is a miss) and, for
integer tags, the Spearman correlation between requested and realized level.
``ref_realized_agrees`` is the same labelling applied to the reference drums
(labelled alone, as the generated ones): how often it gives the segment's own
tag, i.e. the ceiling of a match score for this tag.

Usage:
    python scripts/eval/control_eval.py --adapter checkpoints/midillm \
        --segments data/recut_v0/val/validation_align06.jsonl \
        --midi-root data/raw/gigamidi/val300 \
        --control density --levels 1 2 3 4 5 --n 30 --out outputs/ctrl_density
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from tqdm import tqdm

from drumgen.ar.sampling import SampleConfig, generate_drums, stop_ticks
from drumgen.ar.train import (
    TrainConfig,
    load_adapter,
    load_base_model,
    load_tokenizer,
    pick_device,
)
from drumgen.data.dataset import read_segments, select_segments
from drumgen.data.drum_labels import CONTROL_KEYS
from drumgen.data.label_eval import WindowLabeler
from drumgen.data.prompt import format_prompt

log = logging.getLogger("control_eval")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--control", required=True, choices=CONTROL_KEYS)
    ap.add_argument("--levels", nargs="+", required=True, help="values to request (ints or strings)")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument(
        "--per-song", type=int, default=None, help="segments per song (spread subset; overrides --n/--offset)"
    )
    ap.add_argument("--max-songs", type=int, default=None)
    ap.add_argument(
        "--midi-root",
        default=None,
        help="folder of the source MIDI files (<song_id>.mid, searched recursively) for the real beat grid; "
        "default: a constant grid from bpm and meter",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--kit", action="store_true", default=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args(argv)

    levels = [int(v) if v.lstrip("-").isdigit() else v for v in args.levels]
    cfg = TrainConfig(dtype=args.dtype, kit_vocab=args.kit)
    device = pick_device()
    tok = load_tokenizer(cfg.model_name, cfg.model_revision)
    model = load_adapter(args.adapter, cfg, device) if args.adapter else load_base_model(cfg, device).eval()
    labeler = WindowLabeler(args.midi_root)
    segs = read_segments(args.segments)
    segs = (
        select_segments(segs, args.per_song, args.max_songs)
        if args.per_song
        else segs[args.offset : args.offset + args.n]
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for si, seg in enumerate(tqdm(segs)):
        instruments = sorted(seg.controls)
        controls = [t for i in instruments for t in seg.controls[i]]
        classes = [seg.instr_classes.get(i, "Unknown") for i in instruments]
        window = {
            "song_id": seg.song_id,
            "start": seg.start,
            "duration_s": seg.end - seg.start,
            "bpm": seg.bpm,
            "time_signature": seg.time_signature,
        }
        ref_realized = labeler.label(seg.drums, **window)[args.control]
        for lv in levels:
            tags = dict(seg.tags)
            tags[args.control] = lv
            if args.control == "timekeeper" and lv == "none":
                tags.pop("subdivision", None)
            prompt = format_prompt(tempo=seg.bpm, time_signature=seg.time_signature, instruments=classes, tags=tags)
            drums = generate_drums(
                model,
                tok,
                prompt,
                controls,
                stop_ticks(seg.end_ticks, seg.bpm),
                SampleConfig(seed=args.seed + 1000 * si, kit=args.kit),
            )
            realized_tag = labeler.label(drums, **window)[args.control]
            rows.append(
                {
                    "segment": si,
                    "song_id": seg.song_id,
                    "requested": lv,
                    "realized_tag": realized_tag,
                    "ref_tag": seg.tags.get(args.control),
                    "ref_realized_tag": ref_realized,
                    "n_hits": len(drums) // 3,
                    "grid": labeler.last_grid,
                }
            )
    with open(out / "rows.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)

    summary: dict = {
        "control": args.control,
        "levels": levels,
        "n_segments": len(segs),
        "n_windows_constant_grid": sum(r["grid"] == "constant" for r in rows),
    }
    summary["realized_none_rate"] = float(np.mean([r["realized_tag"] is None for r in rows])) if rows else None
    if all(isinstance(lv, int) for lv in levels):
        ok = [r for r in rows if isinstance(r["realized_tag"], int)]
        if len(ok) > 2 and len({r["requested"] for r in ok}) > 1 and len({r["realized_tag"] for r in ok}) > 1:
            rho, p = spearmanr([r["requested"] for r in ok], [r["realized_tag"] for r in ok])
            summary["spearman_rho"], summary["p_value"] = float(rho), float(p)
        summary["mean_realized_per_level"] = {
            lv: float(np.mean([r["realized_tag"] for r in ok if r["requested"] == lv]))
            for lv in levels
            if any(r["requested"] == lv for r in ok)
        }
    summary["tag_match_rate"] = float(np.mean([r["realized_tag"] == r["requested"] for r in rows])) if rows else None
    summary["tag_match_per_level"] = {
        str(lv): float(np.mean([r["realized_tag"] == lv for r in rows if r["requested"] == lv]))
        for lv in levels
        if any(r["requested"] == lv for r in rows)
    }
    has_ref = [r for r in rows if r["ref_tag"] is not None]
    summary["ref_realized_agrees"] = (
        float(np.mean([r["ref_realized_tag"] == r["ref_tag"] for r in has_ref])) if has_ref else None
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
