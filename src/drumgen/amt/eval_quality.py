"""Evaluate an AMT-Tag adapter without other models: (1) quality, (2) tag gain, (3) delta-NLL, on the 150
reference-match windows.

1. Windows: ``select_segments(per_song=1, max_songs=150)`` on the relabelled (v2tags) validation file. The untagged AMT
   baseline (configs/amt/amt_baseline.yaml) is scored on the same selection, and
   the two files differ only in the tags. Written to ``windows.json``.
2. Generation with ``drumgen.amt.generate``: top-p 0.98, temperature 1, at most 600 drum events, kit ids, body at most
   1012 tokens (the prefix takes 12 of AMT's 1024 positions), stopping half a 16th before the window end
   (generate.stop_ticks). ``full_tags`` = the full prompt with the window's true values; ``no_tags`` = task only (all
   slots NA). The two requests of a window share their sampling seed.
3. Scoring with ``drumgen.eval.evaluate`` (scripts/eval/evaluate.py), on ``eval_manifest.jsonl``: generate.py's row
   format
   (gen, ref, bpm, time_signature, duration_s, kit, ...) without ``tags``. With tags, evaluate.py would re-label the
   output with the old rules and report ``match_*`` for the names the new tags share.
4. Tag gain full_tags - no_tags with ``drumgen.eval.compare_runs`` (paired by window, song-level bootstrap).
5. Delta-NLL (``delta_nll.py``) on the same windows.

Run from the repository root (GPU):
    python scripts/amt/eval_quality.py --adapter checkpoints/amt_tag --out runs/amt_tag/reference_match
Generation is skipped for a condition whose manifest is complete, so a rerun after a failure resumes.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import logging
import time
from pathlib import Path

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import delta_nll
from drumgen.amt import generate as amt_generate
from drumgen.data.dataset import LazySegments, select_segments
from drumgen.eval import compare_runs, evaluate
from drumgen.paths import CONFIGS, DATA_DIR

log = logging.getLogger("eval_quality")
VAL = DATA_DIR / "processed" / "gigamidi22k_4bar_v2tags" / "validation.jsonl"
CONDITIONS = {"full_tags": [], "no_tags": ["--task-only"]}


def select_windows(segs, max_songs: int) -> list[int]:
    """Indices (file lines) of select_segments(per_song=1, max_songs) on the whole file."""
    all_segs = [segs[i] for i in range(len(segs))]
    pos = {id(s): i for i, s in enumerate(all_segs)}
    return [pos[id(s)] for s in select_segments(all_segs, 1, max_songs)]


def n_lines(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for line in f if line.strip())


def convert(cond_dir: Path, segs) -> Path:
    """generate.py's manifest -> evaluate.py's input: the MIDI-LLM manifest row, without tags."""
    out = cond_dir / "eval_manifest.jsonl"
    rows = [json.loads(x) for x in (cond_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    if any(r.get("stop_rule") != amt_generate.STOP_RULE for r in rows):
        raise SystemExit(f"{cond_dir}: outputs sampled with an older stop rule; use another --out")
    with open(out, "w", encoding="ascii", newline="\n") as g:
        for r in rows:
            seg = segs[r["index"]]
            tok = json.loads((Path(r["dir"]) / "tokens.json").read_text(encoding="utf-8"))
            if r["song_id"] != seg.song_id or r["start"] != seg.start or len(tok["drums"]) // 3 != r["n_gen"]:
                raise AssertionError(f"manifest row does not match its window: {r['dir']}")
            row = {
                "dir": r["dir"],
                "song_id": seg.song_id,
                "start": seg.start,
                "end": seg.end,
                "bpm": seg.bpm,
                "time_signature": seg.time_signature,
                "prompt": r["prompt"],
                "n_gen": r["n_gen"],
                "n_ref": len(seg.drums) // 3,
                "n_controls": sum(len(v) for v in seg.controls.values()) // 3,
                "duration_s": r["duration_s"],
                "seconds": r["seconds"],
                "gen": tok["drums"],
                "ref": seg.drums,
                "kit": True,
                "ref_kit": False,
                "stop": r["stop"],
                "midi_tokens": r["midi_tokens"],
                "index": r["index"],
                "seed": r["seed"],
            }
            g.write(json.dumps(row) + "\n")
    return out


def run_scorer(scorer, args: list[str], log_path: Path) -> str:
    """Run one of drumgen.eval's command-line scorers in this process; keep what it prints."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        scorer(args)
    text = buf.getvalue()
    log_path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    return text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--config", default=str(CONFIGS / "amt" / "amt_tag.yaml"))
    ap.add_argument("--segments", default=str(VAL))
    ap.add_argument("--max-songs", type=int, default=150, help="as the untagged baseline: 150")
    ap.add_argument("--max-events", type=int, default=600, help="as the untagged baseline: generate.py's default 600")
    ap.add_argument("--nll-batch-size", type=int, default=8)
    ap.add_argument("--skip-nll", action="store_true")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    segs = LazySegments.from_file(args.segments)
    indices = select_windows(segs, args.max_songs)
    windows = {
        "segments": str(Path(args.segments).resolve()),
        "segments_sha256": hashlib.sha256(Path(args.segments).read_bytes()).hexdigest(),
        "selection": f"select_segments(per_song=1, max_songs={args.max_songs})",
        "windows": [
            {"index": i, "song_id": segs[i].song_id, "start": segs[i].start, "end": segs[i].end} for i in indices
        ],
    }
    (out / "windows.json").write_text(json.dumps(windows, indent=1) + "\n", encoding="utf-8", newline="\n")
    log.info("%d windows from %d songs", len(indices), len({w["song_id"] for w in windows["windows"]}))

    common = [
        "--adapter",
        args.adapter,
        "--config",
        args.config,
        "--segments",
        args.segments,
        "--max-events",
        str(args.max_events),
        "--dtype",
        args.dtype,
    ]
    if args.device:
        common += ["--device", args.device]
    for cond, extra in CONDITIONS.items():
        cdir = out / cond
        if (cdir / "manifest.jsonl").is_file() and n_lines(cdir / "manifest.jsonl") == len(indices):
            log.info("%s: generation complete, skipped", cond)
        else:
            t = time.time()
            amt_generate.main([*common, *extra, "--index", *map(str, indices), "--out", str(cdir)])
            log.info("%s: generated %d windows in %.0fs", cond, len(indices), time.time() - t)
        manifest = convert(cdir, segs)
        run_scorer(evaluate.main, ["--manifest", str(manifest)], cdir / "evaluate.txt")
    run_scorer(
        compare_runs.main,
        [
            str(out / "full_tags" / "metrics.json"),
            str(out / "no_tags" / "metrics.json"),
            "--names",
            "full_tags",
            "no_tags",
        ],
        out / "compare_full_vs_no_tags.txt",
    )

    if not args.skip_nll:
        from drumgen.ar.train import TrainConfig

        cfg = TrainConfig.from_yaml(args.config, {"dtype": args.dtype})
        model = amt_backbone.load_amt_tag_adapter(args.adapter, cfg, args.device)
        summary = delta_nll.run(model, cfg, segs, indices, out / "delta_nll", args.nll_batch_size)
        print(json.dumps({k: summary[k] for k in ("n_windows", "nll_full", "nll_task_only", "d_task_only")}, indent=1))
        for tag, s in summary["tags"].items():
            print(
                f"  {tag:12s} n={s['n_windows']:3d}  d_wrong {s['d_wrong']['mean']:+.4f}  "
                f"win {s['win_rate']['mean']:.3f}  top1 {s['top1']['mean']:.3f} "
                f"(chance {s['chance']:.3f}, majority {s['majority']:.3f})  d_na {s['d_na']['mean']:+.4f}"
            )
    log.info("done in %.0fs: %s", time.time() - t0, out)


if __name__ == "__main__":
    main()
