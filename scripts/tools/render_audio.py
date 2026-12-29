#!/usr/bin/env python
"""Render the MIDI files of a folder tree to loudness-normalised MP3 (FluidSynth + a GM soundfont + ffmpeg).

Every file goes through the same chain, so A/B comparisons are fair: FluidSynth (44.1 kHz, float WAV, fixed
gain/reverb/chorus) -> 0.5 s of silence appended -> ffmpeg gain to the same integrated
loudness (EBU R128) behind a limiter at the same peak ceiling -> MP3.  Only the Python standard library is
needed (put fluidsynth and ffmpeg on PATH, or pass --fluidsynth / --ffmpeg).

    python scripts/tools/render_audio.py outputs/poc                       # every mix.mid and original_mix.mid
    python scripts/tools/render_audio.py outputs/poc --pattern '*.mid'     # every MIDI file
    python scripts/tools/render_audio.py outputs/poc --out-dir audio       # write the MP3s elsewhere (same sub-folders)

``render_report.json`` (next to the audio) lists duration, integrated LUFS and true peak of every rendered file.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOUNDFONT_DIRS = [Path.cwd() / "soundfonts", ROOT / "soundfonts", Path.home() / "soundfonts"]
SOUNDFONT_PREFERENCE = ("GeneralUser", "MuseScore_General")
HOMEBREW = Path("/opt/homebrew/bin")


def find_tool(name: str, explicit: str | None) -> str:
    for cand in (explicit, shutil.which(name), str(HOMEBREW / name)):
        if cand and Path(cand).is_file():
            return cand
    raise SystemExit(f"{name} not found: install it or pass --{name}")


def find_soundfont(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise SystemExit(f"soundfont {p} not found")
        return p
    found = [
        p for d in SOUNDFONT_DIRS if d.is_dir() for p in sorted(d.iterdir()) if p.suffix.lower() in (".sf2", ".sf3")
    ]
    for pref in SOUNDFONT_PREFERENCE:
        for p in found:
            if p.name.startswith(pref):
                return p
    if found:
        return found[0]
    raise SystemExit(
        "no soundfont found: put GeneralUser-GS.sf2 into ./soundfonts or ~/soundfonts, or pass --soundfont"
    )


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def loudnorm_stats(ffmpeg: str, wav: Path, target: float, peak: float) -> dict:
    """Run loudnorm in measuring mode; returns ffmpeg's JSON (input_i, input_tp, ...)."""
    flt = f"loudnorm=I={target}:TP={peak}:LRA=11:print_format=json"
    r = run([ffmpeg, "-hide_banner", "-nostats", "-i", str(wav), "-af", flt, "-f", "null", "-"])
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr, re.DOTALL)
    if not m:
        raise RuntimeError(f"loudnorm gave no statistics: {r.stderr[-400:]}")
    return json.loads(m.group(0))


def measure(ffmpeg: str, path: Path) -> tuple[float, float, float]:
    """(duration s, integrated LUFS, true peak dBTP) of an audio file."""
    st = loudnorm_stats(ffmpeg, path, -16, -1.5)
    r = run([ffmpeg, "-hide_banner", "-i", str(path)])
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    dur = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else float("nan")
    return dur, float(st["input_i"]), float(st["input_tp"])


def render_one(mid: Path, dest: Path, tools: dict, args: argparse.Namespace) -> dict:
    row = {"midi": str(mid), "audio": str(dest)}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw, padded = Path(tmp) / "raw.wav", Path(tmp) / "padded.wav"
        r = run(
            [
                tools["fluidsynth"],
                "-ni",
                "-q",
                "-g",
                str(args.gain),
                "-r",
                str(args.sample_rate),
                "-O",
                "float",
                "-T",
                "wav",
                "-F",
                str(raw),
                str(tools["soundfont"]),
                str(mid),
            ]
        )
        if not raw.is_file() or raw.stat().st_size < 1000:
            return {**row, "error": f"fluidsynth produced no audio: {r.stderr[-300:]}"}
        r = run(
            [
                tools["ffmpeg"],
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw),
                "-af",
                # FluidSynth keeps rendering while a looped voice decays far below hearing: cut that silent tail first
                "areverse,silenceremove=start_periods=1:start_threshold=-70dB:start_silence=0.1,areverse,"
                f"apad=pad_dur={args.tail}",
                "-c:a",
                "pcm_f32le",
                str(padded),
            ]
        )
        if r.returncode:
            return {**row, "error": r.stderr[-300:]}
        pre = loudnorm_stats(tools["ffmpeg"], padded, args.lufs, args.peak)
        if pre["input_i"] in ("-inf", "inf"):
            return {**row, "error": "silent render"}
        # linear gain to the target loudness, then a brick-wall limiter at the peak ceiling.  Peaky drum renders
        # lose loudness in the limiter, so the gain is raised until the limited result measures on target.
        ceiling = 10 ** (args.peak / 20)
        gain = args.lufs - float(pre["input_i"])
        final = Path(tmp) / "final.wav"
        for _ in range(5):
            flt = f"volume={gain:.2f}dB,alimiter=limit={ceiling:.4f}:attack=3:release=60:level=disabled"
            r = run(
                [
                    tools["ffmpeg"],
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(padded),
                    "-af",
                    flt,
                    "-c:a",
                    "pcm_f32le",
                    str(final),
                ]
            )
            if r.returncode:
                return {**row, "error": r.stderr[-300:]}
            got = float(loudnorm_stats(tools["ffmpeg"], final, args.lufs, args.peak)["input_i"])
            if abs(got - args.lufs) < 0.15:
                break
            gain += args.lufs - got
        r = run(
            [
                tools["ffmpeg"],
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(final),
                "-ar",
                str(args.sample_rate),
                "-c:a",
                "libmp3lame",
                "-b:a",
                args.bitrate,
                str(dest),
            ]
        )
        if r.returncode:
            return {**row, "error": r.stderr[-300:]}
        if args.keep_wav:
            run(
                [
                    tools["ffmpeg"],
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(final),
                    "-ar",
                    str(args.sample_rate),
                    "-c:a",
                    "pcm_s16le",
                    str(dest.with_suffix(".wav")),
                ]
            )
    dur, lufs, tp = measure(tools["ffmpeg"], dest)
    return {
        **row,
        "duration_s": round(dur, 2),
        "lufs": round(lufs, 1),
        "true_peak_dbtp": round(tp, 1),
        "lufs_before": float(pre["input_i"]),
        "peak_before_dbtp": float(pre["input_tp"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="folder to walk")
    ap.add_argument("--pattern", default="mix.mid,original_mix.mid", help="comma-separated file-name globs")
    ap.add_argument(
        "--out-dir", default=None, help="write audio here (mirrors the sub-folders) instead of next to the MIDI"
    )
    ap.add_argument("--soundfont", default=None)
    ap.add_argument("--fluidsynth", default=None)
    ap.add_argument("--ffmpeg", default=None)
    ap.add_argument("--sample-rate", type=int, default=44100)
    ap.add_argument("--gain", type=float, default=0.6, help="FluidSynth master gain (float render, so no clipping)")
    ap.add_argument("--lufs", type=float, default=-16.0, help="target integrated loudness")
    ap.add_argument("--peak", type=float, default=-2.0, help="peak ceiling (dBFS) of the limiter")
    ap.add_argument("--tail", type=float, default=0.5, help="seconds of silence appended for the release tail")
    ap.add_argument("--bitrate", default="192k")
    ap.add_argument("--keep-wav", action="store_true", help="also keep a 16-bit WAV of the normalised audio")
    ap.add_argument("--force", action="store_true", help="re-render files whose audio already exists")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = ap.parse_args()

    root = Path(args.root)
    tools = {
        "fluidsynth": find_tool("fluidsynth", args.fluidsynth),
        "ffmpeg": find_tool("ffmpeg", args.ffmpeg),
        "soundfont": find_soundfont(args.soundfont),
    }
    out_root = Path(args.out_dir) if args.out_dir else root
    files = sorted({p for pat in args.pattern.split(",") for p in root.rglob(pat.strip())})
    if not files:
        raise SystemExit(f"no files matching {args.pattern} under {root}")
    print(
        f"{len(files)} MIDI files, soundfont {tools['soundfont'].name}, {args.lufs} LUFS / {args.peak} dBTP",
        file=sys.stderr,
    )

    def job(mid: Path) -> dict:
        dest = (out_root / mid.relative_to(root)).with_suffix(".mp3")
        if dest.is_file() and not args.force:
            dur, lufs, tp = measure(tools["ffmpeg"], dest)
            return {
                "midi": str(mid),
                "audio": str(dest),
                "duration_s": round(dur, 2),
                "lufs": round(lufs, 1),
                "true_peak_dbtp": round(tp, 1),
                "skipped": True,
            }
        return render_one(mid, dest, tools, args)

    with ThreadPoolExecutor(args.jobs) as ex:
        rows = list(ex.map(job, files))
    for r in rows:
        name = Path(r["midi"]).relative_to(root)
        if "error" in r:
            print(f"FAIL {name}: {r['error']}")
        else:
            print(f"{name!s:60s} {r['duration_s']:7.1f} s  {r['lufs']:6.1f} LUFS  {r['true_peak_dbtp']:5.1f} dBTP")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "render_report.json").write_text(
        json.dumps(
            {
                "soundfont": tools["soundfont"].name,
                "target_lufs": args.lufs,
                "true_peak_ceiling_dbtp": args.peak,
                "sample_rate": args.sample_rate,
                "files": rows,
            },
            indent=2,
        )
    )
    if any("error" in r for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
