"""AMT-Tag drums for a whole song the model has not seen, to listen to. CPU only.

The song is a val300 MIDI file (validation split). Its tracks are cut into 4-bar chunks by the per-song window build
(drumgen.data.build) with a hop of 4 - --continue-bars bars and no minimum of drum or accompaniment events. Each chunk's
prompt has its true values: tempo, meter, genre and the 8 tags drum_labels reads from the song's own drums in that
chunk. By default (--continue-bars 2) the first chunk is sampled whole and every later one gets the last 2 generated
bars as prefix_drums and samples the next 2. With a 2-bar prefix a tag request barely changes what the model plays, even
with per-tag classifier-free guidance, so to hear tag control use --continue-bars 0: every 4-bar chunk is then sampled
on its own, as in the tag-control protocol. Sampling: top-p 0.98, temperature 1, kit ids, at most 600 drum events, body
<= 1012 tokens, no eos, stop rule of drumgen.amt.generate.stop_ticks. ``--set KEY=VALUE`` asks every chunk for that tag
value instead of its true one; ``--cfg-scale W`` samples with classifier-free guidance (cfg_sampling.py) against the
task-only prompt, or with ``--cfg-drop SLOT`` against the request with that slot NA (per-tag CFG), as
scripts/amt/generate.py. ``--drop KEY`` leaves a field out of every chunk's prompt (NA). ``--text "..."`` asks every
chunk for what a natural-language request says: the parser (on the CPU) turns it into the 8 drum tags, the mentioned
ones replace the chunk's true values and the others are NA; tempo, meter and genre stay the chunk's; --set / --drop
apply on top. With --text or --drop, request.json in --out records the request.

Outputs in --out: amt_tag.mid (the song with its drum tracks replaced by the generated ones) and original.mid (the
song's own drums), both with the accompaniment's velocities x 0.6 so that the drums stand out, their MP3 renders,
amt_tag_drums.mid, and chunks.jsonl (per chunk: span, prompt slots, stop, drum events kept).

Rendering needs FluidSynth (``fluidsynth`` on PATH, or DRUMGEN_FLUIDSYNTH) and a General MIDI soundfont such as
GeneralUser GS (DRUMGEN_SOUNDFONT, required).

Run from the repository root:
    DRUMGEN_SOUNDFONT=/path/to/GeneralUser-GS.sf2 python scripts/amt/listen_song.py --song <md5 prefix> \\
        --out runs/amt_tag/listen/<name>
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import pretty_midi  # noqa: E402
import soundfile as sf  # noqa: E402
from anticipation import ops  # noqa: E402

from drumgen.amt import backbone as amt_backbone  # noqa: E402
from drumgen.amt import generate as g  # noqa: E402
from drumgen.amt import tag_tokens as tt  # noqa: E402
from drumgen.amt.cfg_sampling import generate_drums_cfg  # noqa: E402
from drumgen.ar.sampling import SampleConfig, generate_drums  # noqa: E402
from drumgen.ar.vocab import TIME_OFFSET, TIME_RESOLUTION  # noqa: E402
from drumgen.data import build  # noqa: E402
from drumgen.data import drum_labels as dl  # noqa: E402
from drumgen.data.midi_io import events_to_midi  # noqa: E402
from drumgen.paths import CONFIGS, DATA_DIR, REPO_ROOT  # noqa: E402

log = logging.getLogger("listen_song")
VAL300 = DATA_DIR / "raw" / "gigamidi" / "val300"
FLUIDSYNTH = os.environ.get("DRUMGEN_FLUIDSYNTH") or "fluidsynth"
SOUNDFONT = os.environ.get("DRUMGEN_SOUNDFONT")
CHUNK_BARS = 4
ACCOMP_VELOCITY = 0.6


def song_chunks(path: Path, continue_bars: int) -> list:
    """The window build of one song, hop 4 - continue_bars bars, no event minimum; tags = drum_labels' 8 + genre."""
    args = build.repo_args(str(VAL300), "validation", str(VAL300 / "meta.jsonl"))
    args.hop_bars, args.min_drum_events, args.min_control_events = CHUNK_BARS - continue_bars, 0, 1
    build._init(args, build.load_meta(VAL300 / "meta.jsonl"))
    res = build._process_song(("validation", str(path)))
    if res["status"] != "ok":
        raise SystemExit(f"{path.name}: the window build says {res['status']}")
    sl = dl.song_labels(dl.load_song(str(path)))
    segs = sorted(res["segments"], key=lambda s: s.start)
    for seg in segs:
        tags = {k: v for k, v in dl.window_labels_at(sl, seg.start, seg.end).items() if v is not None}
        if seg.tags.get("genre"):
            tags["genre"] = seg.tags["genre"]
        seg.tags = dict(sorted(tags.items()))
    return segs


def bar_ticks(seg) -> int:
    num, den = (int(v) for v in seg.time_signature.split("/"))
    return round(60.0 / seg.bpm * 4 / den * num * TIME_RESOLUTION)  # same bar length as generate.py's continuation


def render(mid: Path) -> Path:
    """FluidSynth -> WAV (temporary) -> MP3."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "x.wav"
        subprocess.run(
            [FLUIDSYNTH, "-ni", "-q", "-F", str(wav), "-r", "44100", SOUNDFONT, str(mid)],
            check=True,
            capture_output=True,
        )
        data, sr = sf.read(str(wav))
        mp3 = mid.with_suffix(".mp3")
        sf.write(str(mp3), data, sr, format="MP3")
    return mp3


def check_synth() -> None:
    """Fail before any generation if the audio renderer is not set up."""
    if shutil.which(FLUIDSYNTH) is None:
        raise SystemExit(f"FluidSynth not found ({FLUIDSYNTH!r}): install it or set DRUMGEN_FLUIDSYNTH")
    if not SOUNDFONT or not Path(SOUNDFONT).is_file():
        raise SystemExit("set DRUMGEN_SOUNDFONT to a General MIDI soundfont file (.sf2)")


def song_midi(song: Path, drums_mid: Path | None, out: Path) -> None:
    """The song with its accompaniment velocities x 0.6 and its drum tracks kept, or replaced by ``drums_mid``'s."""
    pm = pretty_midi.PrettyMIDI(str(song))
    for inst in pm.instruments:
        if not inst.is_drum:
            for n in inst.notes:
                n.velocity = max(1, int(n.velocity * ACCOMP_VELOCITY))
    if drums_mid is not None:
        pm.instruments = [i for i in pm.instruments if not i.is_drum]
        pm.instruments += [i for i in pretty_midi.PrettyMIDI(str(drums_mid)).instruments if i.is_drum]
    pm.write(str(out))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--song", required=True, help="val300 md5 (or its first characters)")
    ap.add_argument("--adapter", default=str(REPO_ROOT / "checkpoints" / "amt_tag"))
    ap.add_argument("--config", default=str(CONFIGS / "amt" / "amt_tag.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="request a tag value everywhere")
    ap.add_argument("--drop", action="append", default=[], metavar="KEY", help="leave a field out everywhere (NA)")
    ap.add_argument(
        "--text",
        default=None,
        help="a natural-language request for every chunk (parse_text.py): "
        "mentioned drum tags are set, the others NA; --set / --drop apply on top",
    )
    ap.add_argument("--cfg-scale", type=float, default=None, help="CFG against the task-only prompt; default: none")
    ap.add_argument(
        "--cfg-drop",
        action="append",
        default=[],
        metavar="SLOT",
        help="with --cfg-scale: guide against the request with this slot NA (per-tag CFG) instead",
    )
    ap.add_argument(
        "--continue-bars",
        type=int,
        default=2,
        help="bars of generated drums each chunk continues from (0: every 4-bar chunk on its own)",
    )
    ap.add_argument("--max-chunks", type=int, default=None, help="first N chunks only (a quick check)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cfg_drop and args.cfg_scale is None:
        ap.error("--cfg-drop needs --cfg-scale")
    set_tags = g.parse_set(args.set)
    check_synth()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    drop, text_res = list(args.drop), None
    if args.text is not None:
        from drumgen import parser as parse_text

        text_res = parse_text.parse([args.text])[0]  # on the CPU: this script hides the GPU
        set_tags, drop = parse_text.request_from_text(text_res["tags"], set_tags, drop)
        log.info(
            "--text %r -> %s%s",
            args.text,
            {k: v for k, v in text_res["tags"].items() if v is not None},
            f" (notes: {text_res['notes']})" if text_res["notes"] else "",
        )
    matches = sorted(VAL300.glob(f"{args.song}*.mid"))
    if len(matches) != 1:
        raise SystemExit(f"{len(matches)} val300 files start with {args.song!r}")
    song = matches[0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if text_res is not None or args.drop:
        request = {
            "text": args.text,
            "set": set_tags,
            "drop": drop,
            "cfg_scale": args.cfg_scale,
            "cfg_drop": args.cfg_drop,
            "continue_bars": args.continue_bars,
        }
        if text_res is not None:
            request.update(text_tags=text_res["tags"], text_notes=text_res["notes"], parser=text_res["parser"])
        (out / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")

    if not 0 <= args.continue_bars < CHUNK_BARS:
        ap.error(f"--continue-bars must be 0 to {CHUNK_BARS - 1}")
    hop = CHUNK_BARS - args.continue_bars
    segs = song_chunks(song, args.continue_bars)[: args.max_chunks]
    for prev, seg in zip(segs, segs[1:]):
        if abs(seg.start - (prev.start + hop * bar_ticks(prev) / TIME_RESOLUTION)) > 0.02:
            raise SystemExit(f"chunks are not {hop} bars apart at {prev.start}s -> {seg.start}s")
    log.info(
        "%s: %d chunks of %d bars, %.1f bpm %s, %.1fs to %.1fs",
        song.stem,
        len(segs),
        CHUNK_BARS,
        segs[0].bpm,
        segs[0].time_signature,
        segs[0].start,
        segs[-1].end,
    )

    from drumgen.ar.train import TrainConfig

    model = amt_backbone.load_amt_tag_adapter(
        args.adapter, TrainConfig.from_yaml(args.config, {"dtype": "float32"}), "cpu"
    ).eval()
    merged: list[int] = []
    rows = []
    t_all = time.time()
    for k, seg in enumerate(segs):
        t0 = time.time()
        prompt = g.request_prompt(seg, set_tags, drop)
        controls = [t for i in sorted(seg.controls) for t in seg.controls[i]]
        scfg = SampleConfig(
            top_p=0.98,
            temperature=1.0,
            kit=True,
            allow_eos=False,
            max_events=600,
            seed=args.seed + 1000 * k,
            max_midi_tokens=g.MAX_BODY,
        )
        gs = round(seg.start * TIME_RESOLUTION)
        prefix = None
        if k > 0 and args.continue_bars:
            scfg.start_ticks = args.continue_bars * bar_ticks(seg)
            prefix = [
                x
                for t, d, n in zip(merged[0::3], merged[1::3], merged[2::3])
                if gs <= t - TIME_OFFSET < gs + scfg.start_ticks
                for x in (t - gs, d, n)
            ] or None
        info: dict = {}
        if args.cfg_scale is None:
            drums = generate_drums(
                model,
                amt_backbone.PrefixTokenizer(),
                prompt,
                controls,
                g.stop_ticks(seg),
                scfg,
                prefix_drums=prefix,
                backbone=amt_backbone.AMT_TAG,
                info=info,
            )
        else:
            cond = tt.prompt_to_ids(prompt)
            uncond = (
                g.drop_slots(cond, args.cfg_drop)
                if args.cfg_drop
                else tt.prompt_to_ids(g.request_prompt(seg, task_only=True))
            )
            drums, _ = generate_drums_cfg(
                model,
                cond,
                uncond,
                controls,
                g.stop_ticks(seg),
                scfg,
                args.cfg_scale,
                amt_backbone.AMT_TAG,
                info=info,
                prefix_drums=prefix,
            )
        new = [
            x
            for t, d, n in zip(drums[0::3], drums[1::3], drums[2::3])
            if t - TIME_OFFSET >= scfg.start_ticks
            for x in (t + gs, d, n)
        ]
        merged = ops.sort(merged + new)
        rows.append(
            {
                "chunk": k,
                "start": seg.start,
                "end": seg.end,
                "new_from_s": seg.start + scfg.start_ticks / 100,
                "slots": tt.ids_to_values(tt.prompt_to_ids(prompt)),
                "cfg_scale": args.cfg_scale,
                "cfg_drop": args.cfg_drop,
                "stop": info["stop"],
                "new_events": len(new) // 3,
                "prefix_events": len(prefix or []) // 3,
                "seconds": round(time.time() - t0, 1),
            }
        )
        log.info(
            "chunk %d/%d (%.1fs-%.1fs): %d new drum events, stop %s, %.0fs",
            k + 1,
            len(segs),
            seg.start,
            seg.end,
            len(new) // 3,
            info["stop"],
            time.time() - t0,
        )
    with open(out / "chunks.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    events_to_midi(merged, kit=True).save(str(out / "amt_tag_drums.mid"))
    song_midi(song, out / "amt_tag_drums.mid", out / "amt_tag.mid")
    song_midi(song, None, out / "original.mid")
    for name in ("amt_tag.mid", "original.mid"):
        log.info("rendered %s", render(out / name))
    log.info("done: %d chunks, %d drum events, %.1f min", len(segs), len(merged) // 3, (time.time() - t_all) / 60)


if __name__ == "__main__":
    main()
