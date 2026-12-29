"""Generate drum parts conditioned on the non-drum tracks of test segments or a MIDI file.

Examples:
    # 20 validation segments with a trained adapter
    python scripts/midillm/generate.py --adapter checkpoints/midillm --kit \
        --segments data/recut_v0/val/validation_align06.jsonl --n 20 --out outputs/gen_test

    # zero-shot baseline (no adapter)
    python scripts/midillm/generate.py --segments ... --out outputs/gen_zeroshot

    # an AMT-backbone adapter (no text prompt, AMT vocabulary)
    python scripts/midillm/generate.py --backbone amt --adapter outputs/<amt_run>/adapter --kit --segments ... --out ...

    # your own MIDI (existing drums are discarded and regenerated)
    python scripts/midillm/generate.py --adapter ... --midi song.mid --tempo 120 --out outputs/gen_song

Each example gets ``gen_drums.mid``, ``mix.mid`` (controls + generated drums),
``ref_drums.mid`` when a reference exists, and a line in ``manifest.jsonl``
that ``scripts/eval/evaluate.py`` consumes.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from anticipation import ops
from tqdm import tqdm

from drumgen.ar.backbone import get_backbone
from drumgen.ar.sampling import SampleConfig, generate_drums, stop_ticks
from drumgen.ar.train import (
    TrainConfig,
    load_adapter,
    load_base_model,
    load_tokenizer,
    pick_device,
)
from drumgen.ar.vocab import TIME_OFFSET, TIME_RESOLUTION, note_instrument
from drumgen.data.dataset import read_segments, select_segments
from drumgen.data.drum_labels import CONTROL_KEYS
from drumgen.data.generic import gm_family
from drumgen.data.midi_io import events_to_midi, midi_to_events, read_midi_meta, split_drums
from drumgen.data.prompt import format_prompt
from drumgen.data.segment import Segment, segment_events

log = logging.getLogger("generate")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--segments", help="JSONL of segments (from build_dataset.py)")
    src.add_argument("--midi", help="a MIDI file to accompany")
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir; omit for the base model")
    ap.add_argument("--model", default=None, help="base model name/path (default: the backbone's checkpoint)")
    ap.add_argument(
        "--backbone",
        choices=["amt", "midi-llm"],
        default="midi-llm",
        help="model family the adapter was trained on (amt: no text prompt, unshifted AMT ids)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20, help="number of segments to use")
    ap.add_argument("--offset", type=int, default=0, help="skip the first N segments")
    ap.add_argument(
        "--per-song",
        type=int,
        default=None,
        help="evaluation subset spread across songs: this many segments per song (overrides --n/--offset)",
    )
    ap.add_argument("--max-songs", type=int, default=None, help="with --per-song: songs evenly spaced over the file")
    ap.add_argument(
        "--prompt-tags",
        choices=["all", "none", "controls"],
        default="all",
        help="which segment tags go into the prompt: all, none (tempo/meter/instruments only), "
        "or only the drum control tags",
    )
    ap.add_argument("--n-samples", type=int, default=1, help="samples per segment")
    ap.add_argument("--window", type=float, default=20.0, help="window length (s) for --midi")
    ap.add_argument(
        "--bars-per-chunk",
        type=int,
        default=None,
        help="with --midi, split on exact bar boundaries instead of fixed seconds",
    )
    ap.add_argument(
        "--continue-bars",
        type=int,
        default=0,
        help="with --midi/--bars-per-chunk, force this many prior generated bars as prefix",
    )
    ap.add_argument("--tempo", type=float, default=None, help="override tempo in the prompt")
    ap.add_argument("--time-signature", default=None)
    ap.add_argument("--no-instruments", action="store_true", help="omit the instruments field")
    ap.add_argument("--task-only", action="store_true", help="prompt with only the task field")
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--fixed-duration", type=int, default=None, help="force drum duration (ticks)")
    ap.add_argument("--max-events", type=int, default=600)
    ap.add_argument("--no-eos", action="store_true", help="never stop on eos (adapters trained with append_eos=false)")
    ap.add_argument(
        "--max-midi-tokens",
        type=int,
        default=None,
        help="stop once the AMT part (flag + controls + drums) would exceed this (AMT backbone: 1024)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--velocity", type=int, default=120, help="velocity for rendered drum notes (non-kit data)")
    ap.add_argument(
        "--layer-velocities",
        type=int,
        nargs=4,
        metavar=("L0", "L1", "L2", "L3"),
        help="render the four kit velocity layers with these values",
    )
    ap.add_argument(
        "--control",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="structured control for own-MIDI generation; repeat for multiple controls",
    )
    ap.add_argument("--same-seed", action="store_true", help="reuse one sampling seed for every chunk of a song")
    ap.add_argument("--kit", action="store_true", help="data/adapter use kit articulation x velocity-layer ids")
    ap.add_argument(
        "--mode",
        choices=["anticipate", "concat"],
        default="anticipate",
        help="sequence format the adapter was trained with",
    )
    ap.add_argument(
        "--ref-kit",
        action="store_true",
        help="segments use kit ids but the model generates GM pitches (zero-shot base model on kit data)",
    )
    return ap.parse_args(argv)


def segments_from_midi(
    path: str,
    window_s: float,
    tempo: float | None,
    ts: str | None,
    bars_per_chunk: int | None = None,
    continue_bars: int = 0,
    total_s: float | None = None,
) -> list[Segment]:
    events = midi_to_events(path)
    meta = read_midi_meta(path)
    drums, others = split_drums(events)
    # GM family names ("Bass", "Guitar", ...): the same labels the dataset builder writes into training prompts
    classes = {note_instrument(n): gm_family(note_instrument(n)) for n in others[2::3]}
    segs = segment_events(
        ops.sort(drums + others) if drums else others,
        song_id=Path(path).stem,
        split="user",
        bpm=tempo or meta.bpm,
        time_signature=ts or meta.time_signature,
        instr_classes=classes,
        window_s=window_s,
        hop_s=window_s,
        window_bars=bars_per_chunk,
        hop_bars=(bars_per_chunk - continue_bars) if bars_per_chunk else None,
        min_drum_events=0,
        min_control_events=1,
        total_s=total_s,
    )
    return segs


def parse_controls(items: list[str]) -> dict[str, int | str]:
    tags: dict[str, int | str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"control must be KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if key not in CONTROL_KEYS:
            raise ValueError(f"unknown control {key!r}; choose from {', '.join(CONTROL_KEYS)}")
        tags[key] = int(value) if value.isdigit() else value
    return tags


def validate_args(args: argparse.Namespace) -> dict[str, int | str]:
    """Check flag combinations; returns the parsed ``--control`` tags."""
    if args.bars_per_chunk is not None and args.bars_per_chunk <= 0:
        raise ValueError("--bars-per-chunk must be positive")
    if args.continue_bars:
        if not args.midi or args.bars_per_chunk is None:
            raise ValueError("--continue-bars requires --midi and --bars-per-chunk")
        if not 0 < args.continue_bars < args.bars_per_chunk:
            raise ValueError("--continue-bars must be between 1 and bars-per-chunk - 1")
        if args.n_samples != 1:
            raise ValueError("--continue-bars currently requires --n-samples 1; run seeds separately")
    if args.control and not args.midi:
        raise ValueError("--control is only supported with --midi")
    return parse_controls(args.control)


def load_model(args: argparse.Namespace):
    """``(backbone, model, tokenizer)`` for the model / adapter named by ``args``."""
    backbone = get_backbone(args.backbone)
    cfg = TrainConfig(
        dtype=args.dtype, kit_vocab=args.kit, backbone=backbone.name, model_name=args.model or backbone.default_model
    )
    device = pick_device()
    tokenizer = load_tokenizer(cfg.model_name, cfg.model_revision) if backbone.text_prompt else None
    model = load_adapter(args.adapter, cfg, device) if args.adapter else load_base_model(cfg, device).eval()
    log.info("model ready on %s (adapter=%s)", device, args.adapter)
    return backbone, model, tokenizer


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    validate_args(args)
    backbone, model, tokenizer = load_model(args)
    run(args, model, tokenizer, backbone)


def run(args: argparse.Namespace, model, tokenizer, backbone, segs: list[Segment] | None = None) -> list[int]:
    """Generate for the segments selected by ``args``; returns the merged drum events (``--midi`` only).

    ``segs`` overrides the segment selection.
    """
    manual_controls = validate_args(args)
    layer_velocities = tuple(args.layer_velocities) if args.layer_velocities else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if segs is None:
        if args.segments:
            segs = read_segments(args.segments)
            if args.per_song:
                segs = select_segments(segs, args.per_song, args.max_songs)
            else:
                segs = segs[args.offset : args.offset + args.n]
        else:
            segs = segments_from_midi(
                args.midi,
                args.window,
                args.tempo,
                args.time_signature,
                args.bars_per_chunk,
                args.continue_bars,
            )[: args.n]
    log.info("%d segments", len(segs))

    scfg = SampleConfig(
        top_p=args.top_p,
        temperature=args.temperature,
        max_events=args.max_events,
        fixed_duration=args.fixed_duration,
        kit=args.kit,
        mode=args.mode,
        allow_eos=not args.no_eos,
        max_midi_tokens=args.max_midi_tokens,
    )
    manifest = out / "manifest.jsonl"
    merged_drums: list[int] = []
    with open(manifest, "w") as mf:
        for si, seg in enumerate(tqdm(segs)):
            instruments = sorted(seg.controls)
            controls = [t for i in instruments for t in seg.controls[i]]
            classes = [seg.instr_classes.get(i, "Unknown") for i in instruments]
            if args.task_only:
                prompt = format_prompt(tags={"task": seg.tags.get("task", "generate drums")})
            else:
                if manual_controls:
                    seg.tags.update(manual_controls)
                if args.prompt_tags == "all":
                    ptags = seg.tags
                elif args.prompt_tags == "controls":
                    ptags = {k: v for k, v in seg.tags.items() if k in CONTROL_KEYS or k.startswith("_")}
                else:
                    ptags = {k: v for k, v in seg.tags.items() if k in ("task", "edit", "span") or k.startswith("_")}
                prompt = format_prompt(
                    tempo=args.tempo or seg.bpm,
                    time_signature=args.time_signature or seg.time_signature,
                    instruments=None if args.no_instruments else classes,
                    tags=ptags,
                )
            span = seg.tags.get("_span")
            start_ticks, end_ticks = (
                (int(x) for x in span.split("-")) if span else (0, stop_ticks(seg.end_ticks, seg.bpm))
            )
            prefix_drums = None
            if args.continue_bars and si > 0:
                num, den = (int(v) for v in seg.time_signature.split("/"))
                bar_ticks = round(60.0 / seg.bpm * 4 / den * num * TIME_RESOLUTION)
                start_ticks = args.continue_bars * bar_ticks
                global_start = round(seg.start * TIME_RESOLUTION)
                prefix_drums = ops.clip(
                    merged_drums,
                    global_start,
                    global_start + start_ticks,
                    clip_duration=True,
                    seconds=False,
                )
                prefix_drums = ops.translate(prefix_drums, -global_start, seconds=False)
            for k in range(args.n_samples):
                scfg.seed = args.seed + k if args.same_seed else args.seed + 1000 * si + k
                scfg.start_ticks = start_ticks
                d = out / f"{si:04d}_{seg.song_id}_{int(seg.start)}s" / f"sample{k}"
                d.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                info: dict = {}
                drums, body = generate_drums(
                    model,
                    tokenizer,
                    prompt,
                    controls,
                    end_ticks,
                    scfg,
                    prefix_drums=prefix_drums,
                    return_body=True,
                    backbone=backbone,
                    info=info,
                )
                dt = time.time() - t0
                if drums:
                    events_to_midi(
                        drums, drum_velocity=args.velocity, kit=args.kit, kit_layer_velocities=layer_velocities
                    ).save(str(d / "gen_drums.mid"))
                events_to_midi(
                    ops.sort(controls + drums),
                    drum_velocity=args.velocity,
                    kit=args.kit,
                    kit_layer_velocities=layer_velocities,
                ).save(str(d / "mix.mid"))
                if seg.drums:
                    events_to_midi(seg.drums, drum_velocity=args.velocity, kit=args.kit or args.ref_kit).save(
                        str(d / "ref_drums.mid")
                    )
                (d / "prompt.txt").write_text(prompt)
                (d / "tokens.json").write_text(json.dumps({"body": body, "drums": drums, "controls": controls}))
                row = {
                    "dir": str(d),
                    "song_id": seg.song_id,
                    "start": seg.start,
                    "end": seg.end,
                    "bpm": seg.bpm,
                    "time_signature": seg.time_signature,
                    "prompt": prompt,
                    "n_gen": len(drums) // 3,
                    "n_ref": len(seg.drums) // 3,
                    "n_controls": len(controls) // 3,
                    "duration_s": seg.end_ticks / TIME_RESOLUTION,
                    "seconds": round(dt, 1),
                    "gen": drums,
                    "ref": seg.drums,
                    "kit": args.kit,
                    "ref_kit": args.ref_kit,
                    "tags": seg.tags,
                    "stop": info["stop"],
                    "midi_tokens": len(body),
                }
                mf.write(json.dumps(row) + "\n")
                log.info("%s: %d drum events in %.1fs", d.name, len(drums) // 3, dt)
                if args.midi and k == 0:
                    new_drums = []
                    for t, dur, note in zip(drums[0::3], drums[1::3], drums[2::3]):
                        if t - TIME_OFFSET >= start_ticks:
                            new_drums.extend([t, dur, note])
                    merged_drums.extend(
                        ops.translate(
                            new_drums,
                            round(seg.start * TIME_RESOLUTION),
                            seconds=False,
                        )
                    )
    if args.midi and merged_drums:
        events_to_midi(
            ops.sort(merged_drums), drum_velocity=args.velocity, kit=args.kit, kit_layer_velocities=layer_velocities
        ).save(str(out / "song_gen_drums.mid"))
        log.info("wrote merged drums %s", out / "song_gen_drums.mid")
    log.info("wrote %s", manifest)
    return merged_drums


if __name__ == "__main__":
    main()
