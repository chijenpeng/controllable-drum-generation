"""Audio demos from the tag-control outputs: AMT-Tag (tags as ids) and AMT-CLaMP (tags as a CLaMP 3 sentence vector) on
the same window, the same request and the same sampling seed. Nothing is generated here; the drums are read from
gen.jsonl under <res>/ctl_amt_tag (AMT-Tag) and <res>/ctl_amt_clamp (AMT-CLaMP).

Both models' drums are mixed with the window's own accompaniment (accompaniment velocities x ACC_GAIN in every clip, so
that the drums can be heard) and each pair is joined into one file before one common peak normalisation, so loudness
differences inside a pair are real.

    python scripts/amt/make_clamp_demo.py --res <results> --val validation.jsonl --sf2 GeneralUser-GS.sf2 \\
        --table eval_sets/tag_control --windows <w1> <w2> <w3> --out demo
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pretty_midi
from anticipation import ops
from scipy.io import wavfile

from drumgen.data.midi_io import events_to_midi

ACC_GAIN, GAP, TAIL, SR = 0.65, 0.8, 0.6, 44100
#: name, window, [(model, gen_id suffix, label)]
CLIPS = [
    ("1_tom_timekeeper", 0, [("amt_tag", "timekeeper_tom"), ("amt_clamp", "timekeeper_tom")]),
    ("2_intensity_1_vs_5", 0, [("amt_clamp", "intensity_1"), ("amt_clamp", "intensity_5")]),
    ("3_many_crashes", 0, [("amt_tag", "crashes_3"), ("amt_clamp", "crashes_3")]),
]


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def mix(seg, drums, path):
    ctrl = [t for i in sorted(seg["controls"]) for t in seg["controls"][i]]
    events_to_midi(ops.sort(ctrl + drums), kit=True).save(str(path))
    pm = pretty_midi.PrettyMIDI(str(path))
    for inst in pm.instruments:
        if not inst.is_drum:
            for n in inst.notes:
                n.velocity = max(1, round(n.velocity * ACC_GAIN))
    pm.write(str(path))


def render(mid, sf2, dur):
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "x.wav"
        subprocess.run(
            ["fluidsynth", "-ni", "-g", "0.5", "-r", str(SR), "-F", str(wav), sf2, str(mid)],
            check=True,
            capture_output=True,
        )
        x = wavfile.read(str(wav))[1].astype(np.float32).reshape(-1, 2) / 32768
    n = int((dur + TAIL) * SR)
    x = np.pad(x[:n], ((0, max(0, n - len(x))), (0, 0)))
    f = int(0.3 * SR)
    x[-f:] *= np.linspace(1, 0, f)[:, None]
    return x


def mp3(x, path):
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "x.wav"
        wavfile.write(str(wav), SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "192k", str(path)], check=True)


def main():
    ap = argparse.ArgumentParser()
    for a in ("--res", "--val", "--sf2", "--out", "--table"):
        ap.add_argument(a, required=True)
    ap.add_argument("--windows", type=int, nargs=3, required=True, help="window numbers for the three clips")
    a = ap.parse_args()
    reqs = {r["gen_id"]: r for r in jl(Path(a.table) / "requests.jsonl")}
    wins = json.load(open(Path(a.table) / "windows.json"))
    gens = {
        m: {r["gen_id"]: r["drums"] for r in jl(Path(a.res) / f"ctl_{m}" / "gen.jsonl")}
        for m in ("amt_tag", "amt_clamp")
    }
    segs, out = jl(a.val), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for (name, _, parts), w in zip(CLIPS, a.windows):
        win = wins[w]
        seg, xs = segs[win["index"]], []
        for k, (m, suffix) in enumerate(parts):
            tag, v = suffix.rsplit("_", 1)
            gid = f"w{w:03d}_{suffix}"
            if gid not in reqs:  # the request equals the window's own value: served by the full-prompt request
                gid = f"w{w:03d}_r0"
                assert str(win["tags"][tag]) == v
            mid = out / f"{name}_{'AB'[k]}_{'AMT-Tag' if m == 'amt_tag' else 'AMT-CLaMP'}_{suffix}.mid"
            mix(seg, gens[m][gid], mid)
            xs.append(render(mid, a.sf2, win["end"] - win["start"]))
        x = np.concatenate([xs[0], np.zeros((int(GAP * SR), 2), np.float32), xs[1]])
        mp3(x * 0.89 / np.abs(x).max(), out / f"{name}.mp3")
        print(name, "window", w, win["song_id"], win["tags"], f"{len(x) / SR:.1f}s")


if __name__ == "__main__":
    main()
