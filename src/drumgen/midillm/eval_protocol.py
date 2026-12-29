"""Run the MIDI-LLM drum model through the shared, frozen evaluation protocol.

The protocol has two parts; the scorers are the shared ones (``scripts/eval/tag_control.py score|analyze`` and
``scripts/eval/evaluate.py``), this module only makes the generations they read.

``control`` (tag control): one generation per request of the frozen table
``eval_sets/tag_control/requests.jsonl`` (1,250 requests on 60 clean 4-bar windows). The request's ``prompt`` string is
used as is, the window is line ``index`` of the validation JSONL, the sampling seed is the request's ``seed``. Writes
``<out>/gen.jsonl`` with ``{"gen_id", "drums"}`` per line (window-relative AMT drum events, kit ids) plus bookkeeping
fields. Resumable: gen_ids already in the file are skipped, every line is flushed. Score it on CPU with

    python scripts/eval/tag_control.py score   --out <out>
    python scripts/eval/tag_control.py analyze --out <out>

``quality`` (reference match and tag gain): the 150 windows of ``eval_sets/reference_match_val150.json`` under
``full_tags`` (the full prompt: tempo, meter, instruments and every true tag) and ``no_tags`` (task only: "no labels"),
seed ``1000 * index`` (as scripts/amt/generate.py with base seed 0, one sample). Each condition gets a
``manifest.jsonl`` in generate.py's row format without ``tags``, scored with ``scripts/eval/evaluate.py`` (class F1
``onset_f1_class`` is the main metric); ``full_tags - no_tags`` is a paired song-level comparison. For full_tags a
second, tagged manifest is scored with ``--midi-root`` for the ``match_`` metrics.

Sampling in both: top-p 0.98, temperature 1, at most 600 drum events, kit ids, no eos, flag + controls + drums at most
1012 tokens (``max_midi_tokens``; AMT-Tag uses 12 of its 1024 positions for the prefix), and sampling stops half a 16th
before the window end (``drumgen.ar.sampling.stop_ticks``).

``check`` and ``fakegen`` need no model: ``check`` verifies that the prompt builder and the validation file reproduce
the request table; ``fakegen`` writes the windows' reference drums as a fake ``gen.jsonl`` to test the scoring steps.

    python scripts/midillm/eval_protocol.py control --adapter <adapter> --segments <validation.jsonl> --out <out>
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

from drumgen.ar.sampling import SampleConfig, generate_drums, stop_ticks
from drumgen.ar.vocab import TIME_RESOLUTION
from drumgen.data.dataset import LazySegments
from drumgen.data.prompt import TASK_GENERATE, format_prompt
from drumgen.data.segment import Segment
from drumgen.eval.metrics import paired_song_bootstrap
from drumgen.paths import REPO_ROOT

log = logging.getLogger("midillm_protocol")

#: The protocol's frozen sampling settings (the same for both parts).
SAMPLING = {
    "top_p": 0.98,
    "temperature": 1.0,
    "max_events": 600,
    "max_body_tokens": 1012,
    "kit": True,
    "allow_eos": False,
}
STOP_RULE = "half16"  # name of the stop_ticks rule in output rows
CONDITIONS = ("full_tags", "no_tags")  # full prompt with the true tags; task only ("no labels")
#: compare_runs.py's metric list
COMPARE_METRICS = [
    "onset_f1_class",
    "onset_f1_class_macro",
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
]
SUMMARY_METRICS = [
    "onset_f1_class",
    "groove_sim",
    "class_jsd",
    "layer_acc",
    "density_ratio",
    "f1_hh_closed",
    "f1_snare",
    "f1_kick",
    "onset_f1",
]


# ---- io -----------------------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_resumable(path: Path) -> list[dict]:
    """Rows of a JSONL file that may end in a line cut by a crash: that line is dropped from the file and the result."""
    path = Path(path)
    if not path.exists():
        return []
    rows, good = [], 0
    with open(path, "rb") as f:
        data = f.read()
    pos = 0
    for line in data.splitlines(keepends=True):
        try:
            if not line.endswith(b"\n"):
                raise ValueError("unterminated line")
            if line.strip():
                rows.append(json.loads(line))
        except ValueError:
            break
        pos += len(line)
        good = pos
    if good != len(data):
        log.warning("%s: dropping a partial last line (%d bytes)", path, len(data) - good)
        with open(path, "r+b") as f:
            f.truncate(good)
    return rows


# ---- requests -----------------------------------------------------------------------------------------------------
def build_prompt(seg: Segment, set_tags: dict | None = None, drop=(), task_only: bool = False) -> str:
    """The prompt generate.py writes (``--prompt-tags all``), with the protocol's request changes: ``set_tags``
    overrides tag
    values, ``drop`` removes fields; ``task_only`` = the "no labels" condition. Mirrors ``requests.request_prompt``.
    """
    if task_only:
        return format_prompt(tags={"task": TASK_GENERATE})
    tags = {**seg.tags, **(set_tags or {})}
    for k in drop:
        tags.pop(k, None)
    instruments = sorted(seg.controls)
    classes = [seg.instr_classes.get(i, "Unknown") for i in instruments]
    return format_prompt(
        tempo=None if "tempo" in drop else seg.bpm,
        time_signature=None if "time_signature" in drop else seg.time_signature,
        instruments=None if "instruments" in drop else classes,
        tags=tags,
    )


def sample_config(seed: int, max_events: int = SAMPLING["max_events"]) -> SampleConfig:
    return SampleConfig(
        top_p=SAMPLING["top_p"],
        temperature=SAMPLING["temperature"],
        max_events=max_events,
        kit=SAMPLING["kit"],
        allow_eos=SAMPLING["allow_eos"],
        seed=seed,
        max_midi_tokens=SAMPLING["max_body_tokens"],
    )


def sample_window(model, tokenizer, backbone, seg: Segment, prompt: str, seed: int) -> dict:
    """One generation for ``seg``'s accompaniment: window-relative kit-id drum events, why sampling stopped."""
    controls = [t for i in sorted(seg.controls) for t in seg.controls[i]]
    stop = stop_ticks(seg.end_ticks, seg.bpm)
    info: dict = {}
    drums, body = generate_drums(
        model, tokenizer, prompt, controls, stop, sample_config(seed), return_body=True, backbone=backbone, info=info
    )
    return {"drums": [int(x) for x in drums], "body": [int(x) for x in body], "stop": info["stop"], "stop_ticks": stop}


def check_window(seg: Segment, song_id: str, start: float, where: str) -> None:
    if seg.song_id != song_id or abs(seg.start - start) > 1e-3:
        raise AssertionError(
            f"{where}: expects window {song_id} @ {start}s, the segments file has "
            f"{seg.song_id} @ {seg.start}s at that line"
        )


def load_generator(adapter: str, segments: str, dtype: str):
    """(backbone, model, tokenizer) exactly as generate.py loads them for --kit --no-eos --max-midi-tokens 1012."""
    from drumgen.midillm import generate

    args = generate.parse_args(
        [
            "--segments",
            segments,
            "--out",
            "unused",
            "--adapter",
            adapter,
            "--kit",
            "--no-eos",
            "--max-midi-tokens",
            str(SAMPLING["max_body_tokens"]),
            "--dtype",
            dtype,
        ]
    )
    generate.validate_args(args)
    return generate.load_model(args)


# ---- tag control -------------------------------------------------------------------------------------------------
def cmd_control(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reqs = read_jsonl(Path(args.table) / "requests.jsonl")
    if args.limit:
        reqs = reqs[: args.limit]
    gen_path = out / "gen.jsonl"
    done = {r["gen_id"] for r in read_resumable(gen_path)}
    todo = [r for r in reqs if r["gen_id"] not in done]
    log.info("%d requests, %d already generated, %d to go", len(reqs), len(done), len(todo))
    if not todo:
        return
    segs = LazySegments.from_file(args.segments)
    backbone, model, tokenizer = load_generator(args.adapter, args.segments, args.dtype)
    (out / "run_info.json").write_text(
        json.dumps(
            {
                "adapter": args.adapter,
                "segments": args.segments,
                "table": str(args.table),
                "sampling": SAMPLING,
                "stop_rule": STOP_RULE,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    t0 = time.time()
    with open(gen_path, "a", encoding="utf-8", newline="\n") as f:
        for n, r in enumerate(todo):
            seg = segs[r["index"]]
            check_window(seg, r["song_id"], r["start"], r["gen_id"])
            t = time.time()
            res = sample_window(model, tokenizer, backbone, seg, r["prompt"], r["seed"])
            f.write(
                json.dumps(
                    {
                        "gen_id": r["gen_id"],
                        "drums": res["drums"],
                        "n_gen": len(res["drums"]) // 3,
                        "stop": res["stop"],
                        "stop_rule": STOP_RULE,
                        "stop_ticks": res["stop_ticks"],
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
    log.info("done: %s", gen_path)


# ---- quality (150 reference windows) --------------------------------------------------------------------------------
def quality_row(
    seg: Segment, index: int, cond_dir: Path, prompt: str, seed: int, res: dict, seconds: float, with_tags: bool = False
) -> dict:
    """generate.py's manifest row (scripts/midillm/generate.py) without ``tags`` (they would make evaluate.py score
    ``match_*``) unless ``with_tags``.
    """
    row = {
        "dir": str(cond_dir / f"{index:05d}_{seg.song_id}_{int(seg.start)}s"),
        "song_id": seg.song_id,
        "start": seg.start,
        "end": seg.end,
        "bpm": seg.bpm,
        "time_signature": seg.time_signature,
        "prompt": prompt,
        "n_gen": len(res["drums"]) // 3,
        "n_ref": len(seg.drums) // 3,
        "n_controls": sum(len(v) for v in seg.controls.values()) // 3,
        "duration_s": seg.end_ticks / TIME_RESOLUTION,
        "seconds": round(seconds, 1),
        "gen": res["drums"],
        "ref": seg.drums,
        "kit": True,
        "ref_kit": False,
        "stop": res["stop"],
        "midi_tokens": len(res["body"]),
        "index": index,
        "seed": seed,
        "stop_rule": STOP_RULE,
    }
    if with_tags:
        row["tags"] = seg.tags
    return row


def save_sample(row: dict, res: dict) -> None:
    from drumgen.data.midi_io import events_to_midi

    d = Path(row["dir"]) / "sample0"
    d.mkdir(parents=True, exist_ok=True)
    if res["drums"]:
        events_to_midi(res["drums"], kit=True).save(str(d / "gen_drums.mid"))
    (d / "prompt.txt").write_text(row["prompt"])
    (d / "tokens.json").write_text(json.dumps({"body": res["body"], "drums": res["drums"]}))


def write_windows(path: Path, windows: list[dict], segs, segments: str) -> None:
    path.write_text(
        json.dumps(
            {
                "segments": str(Path(segments).resolve()),
                "windows": [
                    {
                        "index": w["index"],
                        "song_id": segs[w["index"]].song_id,
                        "start": segs[w["index"]].start,
                        "end": segs[w["index"]].end,
                    }
                    for w in windows
                ],
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )


def cmd_quality(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(Path(args.windows).read_text(encoding="utf-8"))
    windows = spec["windows"][: args.limit] if args.limit else spec["windows"]
    segs = LazySegments.from_file(args.segments)
    for w in windows:
        seg = segs[w["index"]]
        check_window(seg, w["song_id"], w["start"], f"window {w['index']}")
        if abs(seg.end - w["end"]) > 1e-3:
            raise AssertionError(f"window {w['index']}: end {seg.end} != {w['end']}")
    write_windows(out / "windows.json", windows, segs, args.segments)
    log.info("%d windows from %d songs", len(windows), len({w["song_id"] for w in windows}))

    todo_any = any(len(read_resumable(out / c / "manifest.jsonl")) < len(windows) for c in args.conditions)
    model = tokenizer = backbone = None
    if todo_any:
        backbone, model, tokenizer = load_generator(args.adapter, args.segments, args.dtype)
    for cond in args.conditions:
        cdir = out / cond
        cdir.mkdir(parents=True, exist_ok=True)
        mpath = cdir / "manifest.jsonl"
        tpath = cdir / "manifest_tags.jsonl"  # full_tags with tags: evaluate.py also scores match_*
        done = {r["index"] for r in read_resumable(mpath)}
        done_t = {r["index"] for r in read_resumable(tpath)} if cond == "full_tags" else done
        t0 = time.time()
        with contextlib.ExitStack() as stack:
            f = stack.enter_context(open(mpath, "a", encoding="utf-8", newline="\n"))
            ft = stack.enter_context(open(tpath, "a", encoding="utf-8", newline="\n")) if cond == "full_tags" else None
            for n, w in enumerate(windows):
                if w["index"] in done and w["index"] in done_t:
                    continue
                seg = segs[w["index"]]
                prompt = build_prompt(seg, task_only=(cond == "no_tags"))
                seed = 1000 * w["index"]
                t = time.time()
                res = sample_window(model, tokenizer, backbone, seg, prompt, seed)
                dt = time.time() - t
                row = quality_row(seg, w["index"], cdir, prompt, seed, res, dt)
                save_sample(row, res)
                if w["index"] not in done:
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                if ft is not None and w["index"] not in done_t:
                    ft.write(json.dumps(quality_row(seg, w["index"], cdir, prompt, seed, res, dt, True)) + "\n")
                    ft.flush()
                if (n + 1) % 10 == 0:
                    log.info("%s: %d/%d (%.1f s each)", cond, n + 1, len(windows), (time.time() - t0) / (n + 1))
    if args.generate_only:
        return
    score_quality(out, args.conditions, args.midi_root)


def run_evaluate(manifest: Path, log_path: Path, midi_root: str | None = None, out_json: Path | None = None) -> bool:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "eval" / "evaluate.py"), "--manifest", str(manifest)]
    if midi_root:
        cmd += ["--midi-root", midi_root]
    if out_json:
        cmd += ["--out", str(out_json)]
    p = subprocess.run(cmd, capture_output=True, text=True, check=False)
    log_path.write_text(p.stdout + p.stderr, encoding="utf-8")
    print(p.stdout, end="")
    if p.returncode:
        print(p.stderr, file=sys.stderr)
    return p.returncode == 0


def compare_metrics(a: dict, b: dict, names=("full_tags", "no_tags")) -> str:
    """compare_runs.py on two metrics.json: paired by (song, start), song-level bootstrap of the mean A - B."""
    ra = {(r["song_id"], r["start"]): r for r in a["rows"]}
    rb = {(r["song_id"], r["start"]): r for r in b["rows"]}
    keys = sorted(set(ra) & set(rb))
    lines = [f"{names[0]} - {names[1]}: {len(keys)} paired segments from {len({k[0] for k in keys})} songs"]
    for m in COMPARE_METRICS:
        diffs = [
            (k[0], ra[k][m] - rb[k][m])
            for k in keys
            if m in ra[k] and m in rb[k] and ra[k][m] == ra[k][m] and rb[k][m] == rb[k][m]
        ]
        if diffs:
            mean, lo, hi = paired_song_bootstrap(diffs)
            lines.append(f"  {m:22s} {mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]{' *' if lo > 0 or hi < 0 else ''}")
    return "\n".join(lines) + "\n"


def score_quality(out: Path, conditions, midi_root: str | None) -> None:
    out = Path(out)
    ok = True
    for cond in conditions:
        cdir = out / cond
        ok &= run_evaluate(cdir / "manifest.jsonl", cdir / "evaluate.txt")
        if cond == "full_tags" and (cdir / "manifest_tags.jsonl").exists():
            run_evaluate(
                cdir / "manifest_tags.jsonl", cdir / "evaluate_tags.txt", midi_root, out_json=cdir / "metrics_tags.json"
            )  # extra: failure does not fail the run
    if not ok:
        raise SystemExit("evaluate.py failed")
    metrics = {c: json.loads((out / c / "metrics.json").read_text()) for c in conditions}
    summary = {
        c: {k: metrics[c]["aggregate"][k] for k in SUMMARY_METRICS if k in metrics[c]["aggregate"]} for c in conditions
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if all(c in metrics for c in CONDITIONS):
        text = compare_metrics(metrics["full_tags"], metrics["no_tags"])
        (out / "compare_full_vs_no_tags.txt").write_text(text, encoding="utf-8")
        print(text, end="")


# ---- model-free checks --------------------------------------------------------------------------------------------
def cmd_check(args) -> None:
    """The prompt builder and validation file reproduce every request (prompt string, window)."""
    reqs = read_jsonl(Path(args.table) / "requests.jsonl")
    segs = LazySegments.from_file(args.segments)
    bad = []
    for r in reqs:
        seg = segs[r["index"]]
        check_window(seg, r["song_id"], r["start"], r["gen_id"])
        if build_prompt(seg, r["set"], r["drop"]) != r["prompt"]:
            bad.append(r["gen_id"])
    print(f"{len(reqs)} requests checked, {len(bad)} prompt mismatches" + (f", e.g. {bad[:3]}" if bad else ""))
    if bad:
        raise SystemExit(1)


def cmd_fakegen(args) -> None:
    """gen.jsonl made of each request window's reference drums: tests scoring without a model."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reqs = read_jsonl(Path(args.table) / "requests.jsonl")
    segs = LazySegments.from_file(args.segments)
    with open(out / "gen.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(
            json.dumps({"gen_id": r["gen_id"], "drums": [int(x) for x in segs[r["index"]].drums]}) + "\n" for r in reqs
        )
    print(f"wrote {len(reqs)} fake generations to {out / 'gen.jsonl'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, model: bool = True, out: bool = True) -> None:
        p.add_argument("--segments", required=True, help="validation.jsonl whose line numbers are the table's `index`")
        if model:
            p.add_argument("--adapter", required=True)
            p.add_argument("--dtype", default="bfloat16")
        if out:
            p.add_argument("--out", required=True)

    p = sub.add_parser("control", help="tag-control generation: <out>/gen.jsonl")
    common(p)
    p.add_argument("--table", required=True, help="the eval_sets/tag_control folder (requests.jsonl)")
    p.add_argument("--limit", type=int, default=None, help="first N requests only (tests)")
    p = sub.add_parser("quality", help="150 reference-match windows, full_tags and no_tags: generate and score")
    common(p)
    p.add_argument("--windows", required=True, help="eval_sets/reference_match_val150.json")
    p.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    p.add_argument("--midi-root", default=None, help="raw MIDI folder (val300) for evaluate.py's real beat grid")
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="first N windows only (tests)")
    p = sub.add_parser("check", help="no model: our prompts/windows reproduce the request table")
    common(p, model=False, out=False)
    p.add_argument("--table", required=True)
    p = sub.add_parser("fakegen", help="no model: reference drums as a fake gen.jsonl")
    common(p, model=False)
    p.add_argument("--table", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    {"control": cmd_control, "quality": cmd_quality, "check": cmd_check, "fakegen": cmd_fakegen}[args.cmd](args)


if __name__ == "__main__":
    main()
