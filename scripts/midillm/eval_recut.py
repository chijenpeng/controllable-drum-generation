#!/usr/bin/env python
"""Evaluate an AR adapter (MIDI-LLM + LoRA, AMT kit tokens) on the fixed subset of re-cut validation windows, scored
exactly like the masked model (scripts/diffusion/eval.py), so two MIDI-LLM adapters and the masked model compare on
identical windows.

    CUDA_VISIBLE_DEVICES=1 python scripts/midillm/eval_recut.py --out outputs/old_ar_recut_eval \
        --adapter outputs/gigamidi20k_4bar_1gpu/checkpoint-13000
    # the retrained adapter, same windows:
    python scripts/midillm/eval_recut.py --out outputs/new_ar_recut_eval \\
        --adapter outputs/gigamidi20k_4bar_recut_1gpu/<adapter>

Windows: ``--subset`` (scripts/data/recut_subset.py) indexes ``--segments`` (validation_align06.jsonl) and, by the same
index, the masked grid shards in ``--grid-dir`` (alignment is re-checked per window). One sample per window, full prompt
with the window's gold drum_labels tags (the masked model is conditioned on the same gold tags), sampling and stop rule
of the frozen protocol (eval_protocol.SAMPLING: top-p 0.98, T 1, <= 600 events, <= 1012 AMT tokens, kit ids, no eos,
stop half a 16th before the window end), sampling seed ``--seed + 1000 * index``.

Scoring = drumgen.diffusion.evaluation.score: ``metrics.evaluate_pair(gen, gold, bpm=60/beat_s[0], time_signature="4/4",
duration_s=step_s[-1]-step_s[0], tol=0.05, kit=True)`` where ``gold`` is the window's GRID gold exported with
``drumgen.diffusion.export.grid_to_events`` (grid shift from the sidecar), the same events the masked model is scored
against, and per-articulation counts as in evaluation.summarize. As a side metric ``raw_gold`` scores the same
generation against the AR file's own (un-quantised) drums.

Resumable: ``<out>/gen.jsonl`` gets one flushed line per window; windows already in it are skipped. ``<out>/rows.jsonl``
and ``<out>/summary.json`` are rewritten from gen.jsonl at the end. ``--oracle`` substitutes the AR file's gold drums
for the generation (no model, no GPU) to test the whole path; ``--limit N`` takes the first N subset windows.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from drumgen.ar.vocab import TIME_OFFSET, TIME_RESOLUTION, note_pitch  # noqa: E402
from drumgen.data import drum_kit  # noqa: E402
from drumgen.data.dataset import LazySegments  # noqa: E402
from drumgen.eval.metrics import _match, evaluate_pair  # noqa: E402
from drumgen.midillm import eval_protocol as midillm_protocol  # prompt, sampling, resumable jsonl, model loading
from drumgen.paths import REPO_ROOT  # noqa: E402

log = logging.getLogger("ar_eval_recut")
TOL = 0.05  # drumgen.diffusion.evaluation.TOL
A = len(drum_kit.ARTICULATIONS)
GRID_KEYS = ("hit", "vel", "off", "step_s", "beat_s")


def load_export(masked_src: str):
    """drumgen.diffusion.export. --masked-src is still accepted, but only for this repository's src/."""
    if Path(masked_src).resolve() != (REPO_ROOT / "src").resolve():
        raise SystemExit(f"--masked-src {masked_src}: only {REPO_ROOT / 'src'} is supported (drumgen.diffusion.export)")
    from drumgen.diffusion import export

    return export


class Grid:
    """The masked shards of one split, with the sidecar rows; arrays are cast like diffusion.data.to_device does."""

    def __init__(self, grid_dir: str):
        self.arrays: list[dict] = []
        self.side: list[dict] = []
        for p in sorted(Path(grid_dir).glob("*.npz")):
            z = np.load(p)
            self.arrays.append({k: z[k] for k in GRID_KEYS})
            self.side += [json.loads(line) for line in open(p.with_suffix(".jsonl")) if line.strip()]
        self.starts = np.cumsum([0] + [len(a["hit"]) for a in self.arrays])

    def __len__(self) -> int:
        return len(self.side)

    def window(self, i: int) -> dict:
        s = int(np.searchsorted(self.starts, i, side="right") - 1)
        r = i - int(self.starts[s])
        a = self.arrays[s]
        return {
            "hit": a["hit"][r].astype(np.int64),
            "vel": a["vel"][r].astype(np.int64),
            "off": a["off"][r].astype(np.int64),
            "step_s": a["step_s"][r].astype(np.float32),
            "beat_s": a["beat_s"][r].astype(np.float32),
        }


def art_times_events(events: list[int]) -> list[np.ndarray]:
    """Per-articulation onset times (s) of AMT kit events (what the evaluator sees for the generation)."""
    by: list[list[float]] = [[] for _ in range(A)]
    for t, n in zip(events[0::3], events[2::3]):
        a = note_pitch(n) // drum_kit.N_LAYERS
        if 0 <= a < A:
            by[a].append((t - TIME_OFFSET) / TIME_RESOLUTION)
    return [np.sort(np.array(x)) for x in by]


def score_window(gen: list[int], seg, win: dict, shift: float, export) -> dict:
    """One window, as diffusion.evaluation.score: metrics vs the grid gold + per-articulation (tp, n_gen, n_ref)
    counts."""
    step_s = win["step_s"]
    gold = export.grid_to_events(win["hit"], win["vel"], win["off"], step_s, shift)
    m = evaluate_pair(
        gen,
        gold,
        bpm=60.0 / float(win["beat_s"][0]),
        time_signature="4/4",
        duration_s=float(step_s[-1] - step_s[0]),
        tol=TOL,
        kit=True,
    )
    tg = art_times_events(gen)
    by: list[list[float]] = [[] for _ in range(A)]
    for t, a, _ in export.grid_notes(win["hit"], win["vel"], win["off"], step_s, shift):
        by[a].append(t)
    tr = [np.array(x) for x in by]
    m["art_counts"] = [(_match(a, b, TOL), len(a), len(b)) for a, b in zip(tg, tr)]
    raw = evaluate_pair(
        gen, seg.drums, bpm=seg.bpm, time_signature="4/4", duration_s=seg.end - seg.start, tol=TOL, kit=True
    )
    m["raw_gold"] = {k: raw[k] for k in ("onset_f1_class", "onset_precision_class", "onset_recall_class", "n_ref")}
    return m


def summarize(rows: list[dict], seconds: float, n_songs: int) -> dict:
    key = "onset_f1_class"
    out = {
        "n_windows": len(rows),
        "n_songs": n_songs,
        "onset_f1_class": float(np.mean([r[key] for r in rows])),
        "onset_precision_class": float(np.mean([r["onset_precision_class"] for r in rows])),
        "onset_recall_class": float(np.mean([r["onset_recall_class"] for r in rows])),
        "onset_f1_class_macro": float(np.mean([r["onset_f1_class_macro"] for r in rows])),
        "hits_gen": float(np.mean([r["n_gen"] for r in rows])),
        "hits_gold": float(np.mean([r["n_ref"] for r in rows])),
        "seconds_per_window": seconds / len(rows),
    }
    tp = float(sum(r["onset_precision_class"] * r["n_gen"] for r in rows))
    ng, nr = sum(r["n_gen"] for r in rows), sum(r["n_ref"] for r in rows)
    out["pooled_micro"] = {
        "f1": 2 * tp / (ng + nr) if ng + nr else 1.0,
        "precision": tp / ng if ng else 0.0,
        "recall": tp / nr if nr else 0.0,
    }
    c = np.array([r["art_counts"] for r in rows]).sum(0)  # [A, 3] tp, n_gen, n_ref
    out["per_articulation"] = {
        a.name: {
            "precision": float(c[i, 0] / c[i, 1]) if c[i, 1] else None,
            "recall": float(c[i, 0] / c[i, 2]) if c[i, 2] else None,
            "n_gen": int(c[i, 1]),
            "n_gold": int(c[i, 2]),
        }
        for i, a in enumerate(drum_kit.ARTICULATIONS)
    }
    out["raw_gold"] = {
        "onset_f1_class": float(np.mean([r["raw_gold"]["onset_f1_class"] for r in rows])),
        "onset_precision_class": float(np.mean([r["raw_gold"]["onset_precision_class"] for r in rows])),
        "onset_recall_class": float(np.mean([r["raw_gold"]["onset_recall_class"] for r in rows])),
        "hits_gold": float(np.mean([r["raw_gold"]["n_ref"] for r in rows])),
    }
    for k in ("layer_acc", "groove_sim", "class_jsd", "density_ratio", "onset_f1"):
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else None
    return out


def main() -> None:
    root = REPO_ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--adapter",
        default=str(root / "checkpoints" / "midillm"),
        help="LoRA adapter dir (default: the released MIDI-LLM adapter after scripts/download_checkpoints.py)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", default=str(root / "data/recut_v0/val/eval_subset_1000.json"))
    ap.add_argument("--segments", default=str(root / "data/recut_v0/val/validation_align06.jsonl"))
    ap.add_argument("--grid-dir", default=str(root / "data/recut_v0/grid_centred_mmap/val"))
    ap.add_argument("--masked-src", default=str(root / "src"), help="src/ dir holding drumgen/diffusion/export.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--limit", type=int, default=None, help="first N subset windows only (tests)")
    ap.add_argument(
        "--oracle", action="store_true", help="generation := the AR file's gold drums (no model): path test"
    )
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(args.subset).read_text())
    windows = spec["windows"][: args.limit] if args.limit else spec["windows"]
    segs = LazySegments.from_file(args.segments)
    grid = Grid(args.grid_dir)
    export = load_export(args.masked_src)
    assert len(segs) == len(grid), f"{len(segs)} AR windows vs {len(grid)} grid windows"
    for w in windows:  # one index addresses both files: same window?
        seg, side = segs[w["index"]], grid.side[w["index"]]
        assert seg.song_id == w["song_id"] == side["song_id"], w
        assert abs(seg.start - w["start_s"]) < 1e-3 and abs(side["start_s"] - w["start_s"]) < 1e-3, w
        assert side["bar_index"] == w["bar_index"], w
    n_songs = len({w["song_id"] for w in windows})
    log.info(
        "%d windows from %d songs; adapter %s%s",
        len(windows),
        n_songs,
        args.adapter,
        " (ORACLE: gold as generation)" if args.oracle else "",
    )

    gen_path = out / "gen.jsonl"
    done = {r["index"] for r in midillm_protocol.read_resumable(gen_path)}
    todo = [w for w in windows if w["index"] not in done]
    log.info("%d already generated, %d to go", len(done), len(todo))
    (out / "run_info.json").write_text(
        json.dumps(
            {
                "adapter": args.adapter,
                "subset": args.subset,
                "segments": args.segments,
                "grid_dir": args.grid_dir,
                "seed": args.seed,
                "sampling": midillm_protocol.SAMPLING,
                "stop_rule": midillm_protocol.STOP_RULE,
                "prompt": "full, gold tags",
                "oracle": args.oracle,
                "scorer": "metrics.evaluate_pair vs grid gold (as drumgen.diffusion.evaluation), tol 0.05, kit, 4/4",
            },
            indent=1,
        )
    )
    if todo:
        backbone = model = tokenizer = None
        if not args.oracle:
            backbone, model, tokenizer = midillm_protocol.load_generator(args.adapter, args.segments, args.dtype)
        t0 = time.time()
        with open(gen_path, "a", encoding="utf-8", newline="\n") as f:
            for n, w in enumerate(todo):
                seg = segs[w["index"]]
                prompt = midillm_protocol.build_prompt(seg)
                seed = args.seed + 1000 * w["index"]
                t = time.time()
                if args.oracle:
                    res = {"drums": [int(x) for x in seg.drums], "body": [], "stop": "oracle", "stop_ticks": 0}
                else:
                    res = midillm_protocol.sample_window(model, tokenizer, backbone, seg, prompt, seed)
                f.write(
                    json.dumps(
                        {
                            "index": w["index"],
                            "song_id": w["song_id"],
                            "start_s": w["start_s"],
                            "seed": seed,
                            "prompt": prompt,
                            "drums": res["drums"],
                            "n_gen": len(res["drums"]) // 3,
                            "stop": res["stop"],
                            "midi_tokens": len(res["body"]),
                            "seconds": round(time.time() - t, 2),
                        }
                    )
                    + "\n"
                )
                f.flush()
                if (n + 1) % 20 == 0 or n + 1 == len(todo):
                    el = time.time() - t0
                    log.info(
                        "generated %d/%d (%.1f s each, %.0f min left)",
                        n + 1,
                        len(todo),
                        el / (n + 1),
                        el / (n + 1) * (len(todo) - n - 1) / 60,
                    )

    # ---- score everything in gen.jsonl that belongs to the subset ----
    by_index = {r["index"]: r for r in midillm_protocol.read_resumable(gen_path)}
    rows, seconds = [], 0.0
    with open(out / "rows.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for w in windows:
            g = by_index[w["index"]]
            side = grid.side[w["index"]]
            m = score_window(
                g["drums"], segs[w["index"]], grid.window(w["index"]), float(side.get("shift", 0.5)), export
            )
            m.update(
                index=w["index"],
                song_id=w["song_id"],
                bar_index=w["bar_index"],
                start_s=w["start_s"],
                stop=g["stop"],
                seconds=g["seconds"],
                midi_tokens=g["midi_tokens"],
            )
            rows.append(m)
            seconds += g["seconds"]
            f.write(json.dumps(m) + "\n")
    summary = summarize(rows, seconds, n_songs)
    summary["adapter"] = args.adapter
    summary["stop_counts"] = {s: sum(r["stop"] == s for r in rows) for s in sorted({r["stop"] for r in rows})}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # gold vs gold through the same scorer (sanity: should be 1)
    chk = [
        score_window(
            export.grid_to_events(
                *(w_[k] for k in ("hit", "vel", "off")), w_["step_s"], float(grid.side[i].get("shift", 0.5))
            ),
            segs[i],
            w_,
            float(grid.side[i].get("shift", 0.5)),
            export,
        )
        for i, w_ in ((w["index"], grid.window(w["index"])) for w in windows[:5])
    ]
    print(
        "gold-vs-gold (grid gold through the scorer, first 5 windows) F1_class:",
        [round(r["onset_f1_class"], 4) for r in chk],
    )
    print(
        f"F1 {summary['onset_f1_class']:.3f} (P {summary['onset_precision_class']:.3f} "
        f"R {summary['onset_recall_class']:.3f}) macro {summary['onset_f1_class_macro']:.3f}  "
        f"hits/window {summary['hits_gen']:.1f} vs gold {summary['hits_gold']:.1f}  "
        f"{summary['seconds_per_window']:.2f} s/window  [vs raw AR gold F1 {summary['raw_gold']['onset_f1_class']:.3f}]"
    )
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
