"""Tag control of AMT-Tag: does the model play the tag value it is asked for? drumgen.eval.control_eval and
analyze_controls, with the drum_labels rules.

Steps (each writes under its --out; generate and score resume where they stopped):
  freeze    the request table, model-independent -> eval_sets/tag_control/{windows.json, requests.jsonl,
            freeze_info.json}
  ceiling   no model: how well the two scorers read real drums (own drums, and drums moved in from another song)
  generate  an AMT-Tag adapter's drums for every request              -> <run>/gen.jsonl (+ midi/)
  score     re-label every output with drum_labels: splice and loop   -> <run>/scored.jsonl
  analyze   per scorer and tag, rows.jsonl in control_eval.py's format, then analyze_controls.py

Windows (clean windows only, about 60 songs): val300 songs with a clean window (exactly 4 real bars and a start within
30 ms of a bar line; runs/data_prep/val_clean_windows.json), minus the 7 songs whose artist and title match a training
song; per song the clean window nearest the middle of the song's windows; 60 songs evenly spaced over the file.

Requests: per tag, every value; the other fields keep the window's true values: tempo, time signature, instruments, the
other tags and genre. Values: crashes 1-3, density 1-5, intensity 1-5, feel normal / half-time, subdivision quarter /
8th / 16th, timekeeper all 6, fills {1, 3} (binary); groove is not requested. timekeeper=none also leaves subdivision
out. The request for a tag's true value is the window's full prompt (gen_id suffix r0), shared by all tags. One sampling
seed per window, 1000 x window number, for all its requests. Sampling: top-p 0.98, temperature 1, at most 600 drum
events, kit ids, body <= 1012 tokens; it stops half a 16th before the window end (generate.stop_ticks).

Scorers: splice = the output replaces the window's drums in the raw song, the whole song is labelled and the window read
with window_labels_at (main); loop = the output alone on the window's tempo / meter grid, played twice, the second copy
labelled (alongside). Ordinal tags also get the raw value the level is cut from (analyze_controls needs it for Spearman
/ ordering): mean groove-bar density, hit-weighted mean velocity layer, crash accents per bar, share of fill bars; a
value that does not exist (no groove bar, no hit) is 0.0 and flagged.

Run from the repository root; generate needs the GPU. The other steps are drumgen.eval.tag_control
(scripts/eval/tag_control.py) and are also accepted here:
    python scripts/amt/eval_tag_control.py freeze
    python scripts/amt/eval_tag_control.py ceiling
    python scripts/amt/eval_tag_control.py generate --adapter checkpoints/amt_tag --out runs/amt_tag/tag_control
    python scripts/amt/eval_tag_control.py score --out runs/amt_tag/tag_control
    python scripts/amt/eval_tag_control.py analyze --out runs/amt_tag/tag_control
generate --cfg-scale W samples with classifier-free guidance against the task-only prompt (cfg_sampling.py; one scale
per --out), or with --cfg-drop SLOT ... against the request with those slots NA (per-tag CFG); generate / analyze
--tags T ... restrict the run to the requests of those tags (the full-prompt request serves every tag).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import tag_tokens as tt
from drumgen.amt.generate import STOP_RULE, generate_body
from drumgen.data.dataset import LazySegments
from drumgen.data.midi_io import events_to_midi
from drumgen.eval import tag_control as protocol
from drumgen.paths import CONFIGS

log = logging.getLogger("tag_control")


def cmd_generate(args) -> None:
    from drumgen.ar.sampling import SampleConfig
    from drumgen.ar.train import TrainConfig

    out = Path(args.out)
    (out / "midi").mkdir(parents=True, exist_ok=True)
    reqs = protocol.read_jsonl(Path(args.table) / "requests.jsonl")
    if args.tags:
        reqs = [r for r in reqs if any(tag in args.tags for tag, _ in r["serves"])]
    if args.limit:
        reqs = reqs[: args.limit]
    gen_path = out / "gen.jsonl"
    prev = protocol.read_jsonl(gen_path) if gen_path.exists() else []
    if args.cfg_drop and args.cfg_scale is None:
        raise SystemExit("--cfg-drop needs --cfg-scale")
    if any(g.get("cfg_scale") != args.cfg_scale or g.get("cfg_drop") != args.cfg_drop for g in prev):
        raise SystemExit(f"{gen_path} holds outputs of another --cfg-scale / --cfg-drop: use another --out")
    if any(g.get("stop_rule") != STOP_RULE for g in prev):
        raise SystemExit(f"{gen_path} holds outputs sampled with an older stop rule: use another --out")
    done = {r["gen_id"] for r in prev}
    cfg = TrainConfig.from_yaml(args.config, {"dtype": args.dtype})
    model = amt_backbone.load_amt_tag_adapter(args.adapter, cfg, args.device)
    segs = LazySegments.from_file(protocol.VAL)
    t0 = time.time()
    todo = [r for r in reqs if r["gen_id"] not in done]
    log.info("%d requests, %d already generated, %d to go", len(reqs), len(done), len(todo))
    with open(gen_path, "a", encoding="utf-8", newline="\n") as f:
        for n, r in enumerate(todo):
            seg = segs[r["index"]]
            if seg.song_id != r["song_id"] or seg.start != r["start"]:
                raise AssertionError(f"{r['gen_id']}: the table's window is not line {r['index']} of {protocol.VAL}")
            scfg = SampleConfig(
                top_p=protocol.SAMPLING["top_p"],
                temperature=protocol.SAMPLING["temperature"],
                kit=protocol.SAMPLING["kit"],
                allow_eos=protocol.SAMPLING["allow_eos"],
                max_events=args.max_events,
                seed=r["seed"],
                max_midi_tokens=protocol.SAMPLING["max_body_tokens"],
            )
            t = time.time()
            res = generate_body(
                model, seg, r["prompt"], scfg, cfg_scale=args.cfg_scale, cfg_drop=tuple(args.cfg_drop or ())
            )
            if res["drums"]:
                events_to_midi(res["drums"], kit=True).save(str(out / "midi" / f"{r['gen_id']}.mid"))
            row = {
                "gen_id": r["gen_id"],
                "drums": res["drums"],
                "n_gen": len(res["drums"]) // 3,
                "stop": res["stop"],
                "stop_rule": STOP_RULE,
                "stop_ticks": res["stop_ticks"],
                "midi_tokens": len(res["body"]),
                "seconds": round(time.time() - t, 2),
            }
            if args.cfg_scale is not None:
                row["cfg_scale"] = args.cfg_scale
            if args.cfg_drop:
                row["cfg_drop"] = args.cfg_drop
            f.write(json.dumps(row) + "\n")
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


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    protocol.add_freeze_parsers(sub)
    p = sub.add_parser("generate")
    p.add_argument("--adapter", required=True)
    p.add_argument("--config", default=str(CONFIGS / "amt" / "amt_tag.yaml"))
    p.add_argument("--table", default=str(protocol.TABLE))
    p.add_argument("--max-events", type=int, default=protocol.SAMPLING["max_events"])
    p.add_argument("--limit", type=int, default=None, help="first N requests only (tests)")
    p.add_argument("--cfg-scale", type=float, default=None, help="CFG against the task-only prompt; default: none")
    p.add_argument(
        "--cfg-drop",
        nargs="+",
        choices=list(tt.SLOTS[1:]),
        default=None,
        help="with --cfg-scale: CFG against the request with these slots NA (per-tag CFG)",
    )
    p.add_argument(
        "--tags", nargs="+", choices=list(protocol.TAG_REQUESTS), default=None, help="these tags' requests only"
    )
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default=None)
    p.add_argument("--out", required=True)
    protocol.add_scoring_parsers(sub)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    {**protocol.COMMANDS, "generate": cmd_generate}[args.cmd](args)
