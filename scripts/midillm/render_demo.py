#!/usr/bin/env python
"""Counterfactual listening demo: one accompaniment, several prompts.

For a few song-spread test segments, drums are generated with the same seed
under each prompt variant and written as ``<variant>/mix.mid`` (accompaniment +
drums) and ``drums.mid``; the reference drums are written as ``reference``.
With FluidSynth and a General MIDI soundfont available, every mix is also
rendered to audio (MP3 if ffmpeg exists, else WAV).

Usage:
    python scripts/midillm/render_demo.py --adapter checkpoints/midillm \
        --segments data/recut_v0/val/validation_align06.jsonl --max-songs 4 --out outputs/demo \
        --soundfont soundfonts/FluidR3_GM.sf2
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from pathlib import Path

from anticipation import ops

from drumgen.ar.sampling import SampleConfig, generate_drums, stop_ticks
from drumgen.ar.train import TrainConfig, load_adapter, load_tokenizer, pick_device
from drumgen.data.dataset import read_segments, select_segments
from drumgen.data.drum_labels import CONTROL_KEYS
from drumgen.data.midi_io import events_to_midi
from drumgen.data.prompt import format_prompt

log = logging.getLogger("render_demo")
VARIANTS = {
    "as-reference": None,  # the segment's own control tags
    "normal-8th-hihat": {"feel": "normal", "timekeeper": "hihat", "subdivision": "8th", "density": 3, "fills": 1},
    "half-time": {"feel": "half-time", "density": 2, "fills": 1},
    "ride-busy": {"timekeeper": "ride", "density": 5, "intensity": 4},
    "fill-heavy": {"fills": 3, "crashes": 3, "intensity": 5},
}


def render(mid: Path, soundfont: str | None) -> None:
    if not soundfont or shutil.which("fluidsynth") is None:
        return
    wav = mid.with_suffix(".wav")
    subprocess.run(
        ["fluidsynth", "-ni", "-q", "-F", str(wav), "-r", "44100", soundfont, str(mid)],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if wav.is_file() and shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-q:a", "2", str(wav.with_suffix(".mp3"))],
            check=False,
        )
        wav.unlink(missing_ok=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--max-songs", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--soundfont", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = TrainConfig(kit_vocab=True)
    tok = load_tokenizer(cfg.model_name, cfg.model_revision)
    model = load_adapter(args.adapter, cfg, pick_device())
    segs = select_segments(read_segments(args.segments), 1, args.max_songs)
    out = Path(args.out)
    index = []
    for si, seg in enumerate(segs):
        instruments = sorted(seg.controls)
        controls = [t for i in instruments for t in seg.controls[i]]
        classes = [seg.instr_classes.get(i, "Unknown") for i in instruments]
        base = {k: v for k, v in seg.tags.items() if k in CONTROL_KEYS}
        sdir = out / f"{si:02d}_{seg.song_id}_{int(seg.start)}s"
        (sdir / "reference").mkdir(parents=True, exist_ok=True)
        events_to_midi(ops.sort(controls + seg.drums), kit=True).save(str(sdir / "reference" / "mix.mid"))
        render(sdir / "reference" / "mix.mid", args.soundfont)
        entry = {"song_id": seg.song_id, "start": seg.start, "bpm": seg.bpm, "reference_tags": base, "variants": {}}
        for name, override in VARIANTS.items():
            tags = dict(base) if override is None else {**base, **override}
            prompt = format_prompt(tempo=seg.bpm, time_signature=seg.time_signature, instruments=classes, tags=tags)
            drums = generate_drums(
                model,
                tok,
                prompt,
                controls,
                stop_ticks(seg.end_ticks, seg.bpm),
                SampleConfig(seed=args.seed + si, kit=True),
            )
            vdir = sdir / name
            vdir.mkdir(parents=True, exist_ok=True)
            events_to_midi(ops.sort(controls + drums), kit=True).save(str(vdir / "mix.mid"))
            events_to_midi(drums, kit=True).save(str(vdir / "drums.mid"))
            (vdir / "prompt.txt").write_text(prompt)
            render(vdir / "mix.mid", args.soundfont)
            entry["variants"][name] = {"tags": tags, "n_hits": len(drums) // 3}
            log.info("%s / %s: %d hits", sdir.name, name, len(drums) // 3)
        index.append(entry)
    (out / "index.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    main()
