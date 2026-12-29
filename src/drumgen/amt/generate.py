"""Generate drums with an AMT-Tag adapter, for a listening check.

The request is the structured JSON prompt fields: by default a window's own tempo, time signature, instruments and tags
(the full prompt); ``--set`` changes a tag, ``--drop`` removes a field (its slot becomes NA), ``--task-only`` keeps only
the task. The prompt is written with ``format_prompt`` and read into the 12 prefix ids by ``PrefixTokenizer``, exactly
as in training. Sampling is ``drumgen.ar.sampling.generate_drums`` with kit ids (always) and the AMT position budget (12
prefix ids + at most 1012 flag/music tokens); it stops at the first onset half a 16th before the window end instead of
at the end (``stop_ticks``). Only the generated body is decoded.

Run from the repository root (GPU):
    python scripts/amt/generate.py --adapter checkpoints/amt_tag \\
        --segments data/processed/gigamidi22k_4bar_v2tags/validation.jsonl \\
        --index 100 2000 --set density=5 --out runs/amt_tag/listen/density5
The sampling seed depends only on the window index and the sample number, so two requests on the same window share their
seeds.

``--text "..."``: drumgen.parser turns a natural-language request into the 8 drum tags; mentioned tags are set and the
other drum tags dropped (NA), tempo / meter / genre stay the window's, and --set / --drop given by hand still apply on
top. The parser runs on the CPU by default (--parser-device) and is freed before the drum model is loaded. Manifest rows
then also hold text, text_tags, text_notes and parser; without --text the rows do not have them.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from pathlib import Path

from anticipation import ops

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import tag_tokens as tt
from drumgen.ar.sampling import SampleConfig, generate_drums
from drumgen.ar.vocab import ANTICIPATE, CONTROL_OFFSET, TIME_OFFSET, TIME_RESOLUTION
from drumgen.data.dataset import LazySegments
from drumgen.data.midi_io import events_to_midi
from drumgen.data.requests import DROPPABLE, request_prompt  # noqa: F401
from drumgen.data.segment import Segment
from drumgen.data.sequence import extract_drum_events
from drumgen.paths import CONFIGS

log = logging.getLogger("amt_generate")
MAX_BODY = amt_backbone.MAX_POSITIONS - tt.N_PREFIX  # 1012: flag + music
STOP_RULE = "half16"  # written to every output row; rows without it stopped at end_ticks


def stop_ticks(seg: Segment) -> int:
    """The first onset (window ticks) at which sampling stops: half a 16th before the window end.

    The shared sampler stops at the first onset >= ``seg.end_ticks``. The window was cut at round(end * 100) -
    round(start * 100) with the bar line kept (inclusive clip), but ``end_ticks`` rounds the difference, so in ~11% of
    windows the bar line is end_ticks - 1. The model puts the next bar's downbeat there, the last event of half the
    training windows; the sampler accepts it, and AMT, with no eos, piles events on that tick until the token budget is
    spent. A hit in the last half 16th belongs to the next bar on the labeller's grid, so sampling stops there. The
    windows are whole bars at the constant ``seg.bpm``: a 16th is 60 / bpm / 4 s.
    """
    if not seg.bpm > 0:
        raise ValueError(f"window {seg.song_id} at {seg.start}s has no tempo")
    return math.ceil(round(seg.end_ticks - TIME_RESOLUTION * 60 / seg.bpm / 8, 6))


def cut_at_stop(body: list[int], stop: int) -> tuple[list[int], bool]:
    """``body`` as a sampler stopping at onset ``stop`` leaves it: cut before the first drum-side triplet (drum or
    REST) at or after ``stop``; the accompaniment injected before it stays. True if anything was cut. Sampling before
    that point does not depend on where it stops, so an output sampled with a later stop and cut here is the output
    of stopping at ``stop`` (tests/amt/test_7_stop.py)."""
    if body[:1] != [ANTICIPATE] or (len(body) - 1) % 3:
        raise ValueError("not an [ANTICIPATE] + triplets body")
    for b in range(1, len(body), 3):
        if body[b] < CONTROL_OFFSET and body[b] - TIME_OFFSET >= stop:
            return body[:b], True
    return body, False


def parse_set(items: list[str]) -> dict:
    out: dict = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--set needs KEY=VALUE, got {item!r}")
        out[key] = int(value) if value.isdigit() else value
        tt.check_value(key, out[key])
    return out


def drop_slots(ids: list[int], slots) -> list[int]:
    """The 12 prefix ids with ``slots`` set to NA: per-tag CFG's uncond, the same request minus those slots (the
    per-tag dropout of training, attr_drop 0.3, makes it a prompt the model has seen)."""
    bad = set(slots) - set(tt.SLOTS[1:])
    if bad or not slots:
        raise ValueError(f"cannot drop {sorted(bad) or 'nothing'}; choose slots from {tt.SLOTS[1:]}")
    return tt.prefix_ids({**tt.ids_to_values(ids), **dict.fromkeys(slots)})


def generate_body(
    model,
    seg: Segment,
    prompt: str,
    scfg: SampleConfig,
    cfg_scale: float | None = None,
    uncond_prompt: str | None = None,
    cfg_drop: tuple[str, ...] = (),
) -> dict:
    """Sample drums for ``seg``'s accompaniment under ``prompt``; decode only the generated body.

    ``cfg_scale`` None = the shared sampler (plain AMT-Tag); a number = classifier-free guidance (cfg_sampling.py)
    against ``uncond_prompt``, by default the task-only prompt; ``cfg_drop`` instead guides against ``prompt`` with
    those slots NA (per-tag CFG). A slot that is already NA in ``prompt`` leaves cond = uncond: plain AMT-Tag for that
    window."""
    if cfg_drop and (cfg_scale is None or uncond_prompt is not None):
        raise ValueError("cfg_drop needs cfg_scale and no uncond_prompt")
    if not scfg.kit:
        raise AssertionError("AMT-Tag was trained on kit ids: SampleConfig.kit must be True")
    if scfg.mode != "anticipate":
        raise AssertionError("AMT-Tag was trained in anticipate mode")
    if scfg.max_midi_tokens is None or scfg.max_midi_tokens > MAX_BODY:
        scfg.max_midi_tokens = MAX_BODY
    controls = [t for i in sorted(seg.controls) for t in seg.controls[i]]
    stop = stop_ticks(seg)  # the samplers' end_ticks argument is used only to stop
    info: dict = {}
    if cfg_scale is None:
        drums, body = generate_drums(
            model,
            amt_backbone.PrefixTokenizer(),
            prompt,
            controls,
            stop,
            scfg,
            return_body=True,
            backbone=amt_backbone.AMT_TAG,
            info=info,
        )
    else:
        from drumgen.amt.cfg_sampling import generate_drums_cfg

        cond = tt.prompt_to_ids(prompt)
        if cfg_drop:
            uncond = drop_slots(cond, cfg_drop)
        else:
            uncond = tt.prompt_to_ids(
                uncond_prompt if uncond_prompt is not None else request_prompt(seg, task_only=True)
            )
        drums, body = generate_drums_cfg(
            model, cond, uncond, controls, stop, scfg, cfg_scale, amt_backbone.AMT_TAG, info=info
        )
    if body[0] != ANTICIPATE or set(body) & set(tt.PREFIX_IDS) or drums != extract_drum_events(body):
        raise AssertionError("the generated body is not a clean [ANTICIPATE] + music sequence")
    return {"prefix": tt.prompt_to_ids(prompt), "drums": drums, "body": body, "stop": info["stop"], "stop_ticks": stop}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="AMT-Tag adapter dir (scripts/amt/train.py output_dir/adapter)")
    ap.add_argument("--config", default=str(CONFIGS / "amt" / "amt_tag.yaml"), help="AMT-Tag training config")
    ap.add_argument("--segments", required=True, help="segment JSONL (e.g. a validation.jsonl)")
    ap.add_argument("--index", type=int, nargs="+", default=[0], help="window indices (0-based lines)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="request a tag value")
    ap.add_argument("--drop", action="append", default=[], metavar="KEY", help="leave a field out (NA)")
    ap.add_argument("--task-only", action="store_true", help="request with the task field only")
    ap.add_argument(
        "--text",
        default=None,
        help="a natural-language request, turned into the 8 drum tags by "
        "parse_text.py (unmentioned tags NA); --set / --drop apply on top",
    )
    ap.add_argument("--parser-device", default="cpu", help="device of the --text parser (default cpu)")
    ap.add_argument(
        "--cfg-scale",
        type=float,
        default=None,
        help="classifier-free guidance against the task-only prompt (cfg_sampling.py); default: none",
    )
    ap.add_argument(
        "--cfg-drop",
        action="append",
        default=[],
        metavar="SLOT",
        help="with --cfg-scale: guide against the request with this slot NA (per-tag CFG) instead",
    )
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--max-events", type=int, default=600, help="stop after this many drum events")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None, help="default: drumgen.ar.train.pick_device()")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cfg_drop and args.cfg_scale is None:
        ap.error("--cfg-drop needs --cfg-scale")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from drumgen.ar.train import TrainConfig

    set_tags = parse_set(args.set)
    drop, text_res = list(args.drop), None
    if args.text is not None:
        if args.task_only:
            ap.error("--text and --task-only do not go together")
        from drumgen import parser as parse_text

        text_res = parse_text.parse([args.text], device=args.parser_device)[0]
        set_tags, drop = parse_text.request_from_text(text_res["tags"], set_tags, drop)
        log.info(
            "--text %r -> %s%s",
            args.text,
            {k: v for k, v in text_res["tags"].items() if v is not None},
            f" (notes: {text_res['notes']})" if text_res["notes"] else "",
        )
    cfg = TrainConfig.from_yaml(args.config, {"dtype": args.dtype})
    model = amt_backbone.load_amt_tag_adapter(args.adapter, cfg, args.device)
    segs = LazySegments.from_file(args.segments)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.jsonl", "w", encoding="utf-8", newline="\n") as mf:
        for idx in args.index:
            seg = segs[idx]
            prompt = request_prompt(seg, set_tags, drop, args.task_only)
            for k in range(args.n_samples):
                scfg = SampleConfig(
                    top_p=args.top_p,
                    temperature=args.temperature,
                    kit=True,
                    max_events=args.max_events,
                    seed=args.seed + 1000 * idx + k,
                    max_midi_tokens=MAX_BODY,
                )
                t0 = time.time()
                res = generate_body(model, seg, prompt, scfg, cfg_scale=args.cfg_scale, cfg_drop=tuple(args.cfg_drop))
                d = out / f"{idx:05d}_{seg.song_id}_{int(seg.start)}s" / f"sample{k}"
                d.mkdir(parents=True, exist_ok=True)
                controls = [t for i in sorted(seg.controls) for t in seg.controls[i]]
                if res["drums"]:
                    events_to_midi(res["drums"], kit=True).save(str(d / "gen_drums.mid"))
                events_to_midi(ops.sort(controls + res["drums"]), kit=True).save(str(d / "mix.mid"))
                if seg.drums:
                    events_to_midi(seg.drums, kit=True).save(str(d / "ref_drums.mid"))
                (d / "prompt.txt").write_text(prompt, encoding="utf-8")
                (d / "tokens.json").write_text(
                    json.dumps({"prefix": res["prefix"], "body": res["body"], "drums": res["drums"]}), encoding="utf-8"
                )
                row = {
                    "dir": str(d),
                    "index": idx,
                    "song_id": seg.song_id,
                    "start": seg.start,
                    "end": seg.end,
                    "prompt": prompt,
                    "slots": tt.ids_to_values(res["prefix"]),
                    "seed": scfg.seed,
                    "n_gen": len(res["drums"]) // 3,
                    "n_ref": len(seg.drums) // 3,
                    "stop": res["stop"],
                    "stop_rule": STOP_RULE,
                    "stop_ticks": res["stop_ticks"],
                    "midi_tokens": len(res["body"]),
                    "duration_s": seg.end_ticks / TIME_RESOLUTION,
                    "cfg_scale": args.cfg_scale,
                    "cfg_drop": args.cfg_drop,
                    "seconds": round(time.time() - t0, 1),
                }
                if text_res is not None:
                    row.update(
                        text=args.text,
                        text_tags=text_res["tags"],
                        text_notes=text_res["notes"],
                        parser=text_res["parser"],
                    )
                mf.write(json.dumps(row) + "\n")
                log.info("%s: %d drum events (%s)", d, row["n_gen"], row["stop"])


if __name__ == "__main__":
    main()
