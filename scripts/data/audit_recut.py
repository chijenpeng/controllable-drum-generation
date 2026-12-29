"""Audit one re-cut AR jsonl for AMT-Tag training (CPU only, reads the file, writes one JSON summary).

Checks, per window, with the same code the AMT-Tag training uses (shared code + drumgen.amt.tag_tokens):
  * field set == the Segment fields (Segment.from_dict calls cls(**d): an extra key would crash training)
  * time signature, bpm vs window length (bpm = 16 beats * 60 / duration)
  * tags: unknown keys / values; full prompt (no dropout) -> 12 prefix ids, NA exactly where a tag is absent
  * drum tokens in the kit range (instrument 128, pitch 0..87); no instrument 128 in the accompaniment
  * build_midi_tokens(..., "anticipate") length (AMT-Tag caps the AMT part at max_midi_tokens 1012) and prefix_id_hits
    (borrowed ids inside the music; must be 0, as for the old build)

Usage (from the repository root): python scripts/data/audit_recut.py . data/recut_v0/train/train_align06.jsonl
runs/data_prep/recut_audit_train.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_root", help="accepted and not used")
    ap.add_argument("jsonl")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # the first positional argument is not used; the package module is used
    from drumgen.amt import tag_tokens as tt
    from drumgen.ar.vocab import DRUM_INSTR, MAX_PITCH, NOTE_OFFSET
    from drumgen.data.prompt import format_prompt
    from drumgen.data.segment import Segment
    from drumgen.data.sequence import build_midi_tokens

    fields = {"song_id", "split", "start", "end", "bpm", "time_signature", "drums", "controls", "instr_classes", "tags"}
    kit_lo = NOTE_OFFSET + DRUM_INSTR * MAX_PITCH
    kit_hi = kit_lo + 88
    prefix = set(tt.PREFIX_IDS)
    na_ids = tt.NA_IDS

    c = Counter()
    keysets, ts, tempo_bins, split_vals = Counter(), Counter(), Counter(), Counter()
    tag_vals = {k: Counter() for k in tt.TAGS}
    unknown_tag_keys, prompt_errors = Counter(), Counter()
    lens, drum_ev, ctrl_ev = [], [], []
    bpm_dev_max, songs = 0.0, set()
    examples = {}
    t0 = time.perf_counter()

    with open(args.jsonl, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if args.limit and n >= args.limit:
                break
            if not line.strip():
                c["blank_lines"] += 1
                continue
            d = json.loads(line)
            ks = frozenset(d)
            keysets[tuple(sorted(ks))] += 1
            if ks != fields:
                c["field_mismatch"] += 1
                continue
            seg = Segment.from_dict(d)
            c["windows"] += 1
            songs.add(seg.song_id)
            split_vals[seg.split] += 1
            ts[seg.time_signature] += 1
            dur = seg.end - seg.start
            bpm_dev_max = max(bpm_dev_max, abs(seg.bpm - 16 * 60 / dur) if dur > 0 else float("inf"))

            for k, v in seg.tags.items():
                if k in tag_vals:
                    tag_vals[k][str(v)] += 1
                else:
                    unknown_tag_keys[k] += 1

            # full prompt, no dropout: every present tag must map to a non-NA id, every absent one to NA
            instruments = sorted(seg.controls)
            classes = [seg.instr_classes.get(i, "Unknown") for i in instruments]
            prompt = format_prompt(tempo=seg.bpm, time_signature=seg.time_signature, instruments=classes, tags=seg.tags)
            try:
                ids = tt.prompt_to_ids(prompt)
            except Exception as e:  # noqa: BLE001
                prompt_errors[f"{type(e).__name__}: {e}"[:160]] += 1
                ids = None
            if ids is not None:
                if len(ids) != tt.N_PREFIX or any(i not in prefix for i in ids):
                    c["prefix_shape_error"] += 1
                slot_of = dict(zip(tt.SLOTS, ids))
                tempo_bins[tt.ID_TO_SLOT[slot_of["tempo"]][1]] += 1
                for k in tt.TAGS:
                    is_na = slot_of[k] == na_ids[k]
                    if (k in seg.tags) == is_na:
                        c[f"slot_mismatch_{k}"] += 1
                if slot_of["genre"] != na_ids["genre"]:
                    c["genre_given"] += 1
                if "example" not in examples:
                    examples["example"] = {"prompt": prompt, "ids": ids}

            # tokens
            if len(seg.drums) % 3:
                c["drums_not_triplets"] += 1
            notes = seg.drums[2::3]
            if any(not (kit_lo <= t < kit_hi) for t in notes):
                c["drum_note_outside_kit"] += 1
            if any(t >= 10000 for t in seg.drums[0::3]):
                c["drum_time_ge_10000"] += 1
            for i, ev in seg.controls.items():
                if i == DRUM_INSTR:
                    c["controls_key_128"] += 1
                if any((t - NOTE_OFFSET) // MAX_PITCH == DRUM_INSTR for t in ev[2::3]):
                    c["controls_drum_notes"] += 1
            ctrl = [t for i in sorted(seg.controls) for t in seg.controls[i]]  # as build_v2tags.py
            midi = build_midi_tokens(seg.drums, ctrl, seg.end_ticks, "anticipate")
            lens.append(len(midi))
            c["prefix_id_hits"] += sum(t in prefix for t in midi)
            drum_ev.append(seg.n_drum_events)
            ctrl_ev.append(seg.n_control_events)
            if n and n % 50000 == 0:
                print(f"{n} windows, {time.perf_counter() - t0:.0f} s", flush=True)

    def q(xs, p):
        s = sorted(xs)
        return s[min(len(s) - 1, int(p * len(s)))] if s else None

    out = {
        "file": Path(args.jsonl).name,
        "windows": c["windows"],
        "songs": len(songs),
        "counts": dict(sorted(c.items())),
        "field_sets": {",".join(k): v for k, v in keysets.items()},
        "split_values": dict(split_vals),
        "time_signatures": dict(ts),
        "bpm_vs_length_max_abs_dev": round(bpm_dev_max, 4),
        "tempo_bins": dict(
            sorted(tempo_bins.items(), key=lambda kv: tt.TEMPO_BINS.index(kv[0]) if kv[0] in tt.TEMPO_BINS else -1)
        ),
        "tag_values": {k: dict(sorted(v.items())) for k, v in tag_vals.items()},
        "tag_null_rate": {k: round(1 - sum(v.values()) / max(c["windows"], 1), 4) for k, v in tag_vals.items()},
        "unknown_tag_keys": dict(unknown_tag_keys),
        "prompt_errors": dict(prompt_errors),
        "midi_len": {
            "max": max(lens) if lens else None,
            "p50": q(lens, 0.5),
            "p99": q(lens, 0.99),
            "over_1012": sum(x > 1012 for x in lens),
        },
        "drum_events": {"min": min(drum_ev) if drum_ev else None, "max": max(drum_ev) if drum_ev else None},
        "total_events_max": max((a + b for a, b in zip(drum_ev, ctrl_ev)), default=None),
        "example": examples.get("example"),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "file",
                    "windows",
                    "songs",
                    "counts",
                    "midi_len",
                    "prompt_errors",
                    "unknown_tag_keys",
                    "seconds",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
