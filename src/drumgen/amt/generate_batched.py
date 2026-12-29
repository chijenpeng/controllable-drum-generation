"""Batched equivalent of drumgen.ar.sampling.generate_drums (anticipate mode, kit ids, no eos) for AMT-Tag, used for the
reported AMT-Tag evaluation: the tag-control requests and the 150 reference-match windows.

Same prompts, same per-request CPU torch.Generator seeds, same masks, top-p and stop rule as the unbatched sampler;
every row feeds one token per forward step. Token-for-token identity with the unbatched sampler is not guaranteed on a
GPU (bf16 batched arithmetic differs). Writes the files of scripts/amt/eval_tag_control.py generate under
<out>/tag_control and of scripts/amt/eval_quality.py under <out>/reference_match, so the usual scoring steps follow.

    python scripts/amt/generate_batched.py --adapter checkpoints/amt_tag --out runs/amt_tag
    python scripts/eval/tag_control.py score --out runs/amt_tag/tag_control
    python scripts/eval/tag_control.py analyze --out runs/amt_tag/tag_control
    python scripts/amt/eval_quality.py --adapter checkpoints/amt_tag --out runs/amt_tag/reference_match --skip-nll
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from anticipation import ops

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import eval_quality
from drumgen.amt import generate as amt_generate
from drumgen.amt import tag_tokens as tt
from drumgen.ar import sampling as S
from drumgen.ar.train import TrainConfig
from drumgen.data.dataset import LazySegments
from drumgen.data.midi_io import events_to_midi
from drumgen.data.sequence import extract_drum_events
from drumgen.eval import tag_control as protocol
from drumgen.paths import CONFIGS

log = logging.getLogger("generate_batched")
SAMPLING = dict(top_p=0.98, temperature=1.0, kit=True, allow_eos=False, max_events=600, max_midi_tokens=1012)


def row(prompt, seg, scfg):
    """generate_drums' control flow as a generator: ``yield ids`` replaces stepper.feed(ids)."""
    ids = amt_backbone.PrefixTokenizer()(prompt)["input_ids"]
    off = amt_backbone.AMT_TAG.offset
    end_ticks = amt_generate.stop_ticks(seg)
    yield S.build_inference_prefix(ids, "anticipate", off)
    ctrl = ops.sort([t + S.CONTROL_OFFSET for i in sorted(seg.controls) for t in seg.controls[i]])
    trips = [ctrl[i : i + 3] for i in range(0, len(ctrl), 3)]
    body = [S.ANTICIPATE]
    ci = 0
    now = 0
    n = 0
    reason = None
    gen = torch.Generator(device="cpu")
    gen.manual_seed(scfg.seed)
    while reason is None and n < scfg.max_events:
        pending = []
        while ci < len(trips) and (trips[ci][0] - S.CONTROL_OFFSET) - scfg.delta_ticks <= now:
            pending.extend(trips[ci])
            ci += 1
        if scfg.max_midi_tokens is not None and len(body) + len(pending) + 3 > scfg.max_midi_tokens:
            reason = "max_midi_tokens"
            break
        if pending:
            body.extend(pending)
            yield [t + off for t in pending]
        trip = []
        stop = False
        for pos in range(3):
            tok = yield ("sample", pos, now, gen)
            if pos == 0 and tok - S.TIME_OFFSET >= end_ticks:
                stop, reason = True, "end"
                break
            trip.append(tok)
            yield [tok + off]
        if stop:
            break
        body.extend(trip)
        now = trip[0] - S.TIME_OFFSET
        if trip[2] != S.REST:
            n += 1
    drums = extract_drum_events(body)
    return {
        "drums": drums,
        "body": body,
        "stop": reason or "max_events",
        "stop_ticks": end_ticks,
        "prefix": tt.prompt_to_ids(prompt),
    }


@torch.no_grad()
def run_batch(model, items, sampling: dict) -> list[dict]:
    """items: [(prompt, segment, seed)] -> results in order."""
    device = next(model.parameters()).device
    off = amt_backbone.AMT_TAG.offset
    gens, queue, out = [], [], [None] * len(items)
    for prompt, seg, seed in items:
        g = row(prompt, seg, S.SampleConfig(**{**sampling, "seed": seed}))
        gens.append(g)
        queue.append(list(next(g)))
    cfg = S.SampleConfig(**sampling)
    alive = list(range(len(items)))
    x = torch.tensor([queue[i] for i in alive], device=device)  # the prompt ids
    for i in alive:
        queue[i] = []
    cache = None
    while True:
        o = model(input_ids=x, past_key_values=cache, use_cache=True)
        cache = o.past_key_values
        logits = o.logits[:, -1].float()
        # advance every row until it has a token to feed
        want = []
        nxt = {}
        for k, i in enumerate(alive):
            if queue[i]:
                nxt[i] = queue[i].pop(0)
                continue
            try:
                r = gens[i].send(True)
                if isinstance(r, tuple):
                    want.append((k, i, r))
                else:
                    queue[i] = list(r)
                    nxt[i] = queue[i].pop(0)
            except StopIteration as e:
                out[i] = e.value
        if want:
            sel = logits[[k for k, _, _ in want], off : off + S.VOCAB_SIZE] / max(cfg.temperature, 1e-5)
            masked = torch.stack([S._mask_for_position(sel[j], r[1], r[2], cfg) for j, (_, _, r) in enumerate(want)])
            sorted_logits, idx = torch.sort(masked, descending=True, dim=-1)
            cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove = cum > cfg.top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            masked = masked.masked_fill(torch.zeros_like(remove).scatter_(1, idx, remove), float("-inf"))
            probs = F.softmax(masked, dim=-1).cpu()
            for j, (k, i, r) in enumerate(want):
                tok = int(torch.multinomial(probs[j], 1, generator=r[3]))
                try:
                    queue[i] = list(gens[i].send(tok))
                    nxt[i] = queue[i].pop(0)
                except StopIteration as e:
                    out[i] = e.value
        keep = [k for k, i in enumerate(alive) if i in nxt]
        if not keep:
            return out
        if len(keep) < len(alive):
            cache.batch_select_indices(torch.tensor(keep, device=device))
        alive = [alive[k] for k in keep]
        x = torch.tensor([[nxt[i]] for i in alive], device=device)


def generate_tag_control(model, segs, reqs: list[dict], out: Path, batch_size: int) -> None:
    (out / "midi").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = 0
    with open(out / "gen.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for b in range(0, len(reqs), batch_size):
            chunk = reqs[b : b + batch_size]
            t = time.time()
            res = run_batch(model, [(r["prompt"], segs[r["index"]], r["seed"]) for r in chunk], SAMPLING)
            sec = (time.time() - t) / len(chunk)
            for r, x in zip(chunk, res):
                if x["drums"]:
                    events_to_midi(x["drums"], kit=True).save(str(out / "midi" / f"{r['gen_id']}.mid"))
                f.write(
                    json.dumps(
                        {
                            "gen_id": r["gen_id"],
                            "drums": x["drums"],
                            "n_gen": len(x["drums"]) // 3,
                            "stop": x["stop"],
                            "stop_rule": amt_generate.STOP_RULE,
                            "stop_ticks": x["stop_ticks"],
                            "midi_tokens": len(x["body"]),
                            "seconds": round(sec, 3),
                        }
                    )
                    + "\n"
                )
            f.flush()
            done += len(chunk)
            log.info(
                "tag control %d/%d  %.2f s/gen (batch %d), elapsed %.0f s",
                done,
                len(reqs),
                sec,
                len(chunk),
                time.time() - t0,
            )


def generate_reference_match(model, segs, indices: list[int], out: Path, batch_size: int) -> None:
    """full_tags and no_tags for every window, seed 1000 * index (amt.generate with --seed 0)."""
    for cond, task_only in (("full_tags", False), ("no_tags", True)):
        cdir = out / cond
        cdir.mkdir(parents=True, exist_ok=True)
        rows = []
        for b in range(0, len(indices), batch_size):
            chunk = indices[b : b + batch_size]
            t = time.time()
            prompts = [amt_generate.request_prompt(segs[i], {}, [], task_only) for i in chunk]
            res = run_batch(model, [(p, segs[i], 1000 * i) for p, i in zip(prompts, chunk)], SAMPLING)
            sec = (time.time() - t) / len(chunk)
            for idx, prompt, x in zip(chunk, prompts, res):
                seg = segs[idx]
                d = cdir / f"{idx:05d}_{seg.song_id}_{int(seg.start)}s" / "sample0"
                d.mkdir(parents=True, exist_ok=True)
                controls = [t_ for i in sorted(seg.controls) for t_ in seg.controls[i]]
                if x["drums"]:
                    events_to_midi(x["drums"], kit=True).save(str(d / "gen_drums.mid"))
                events_to_midi(ops.sort(controls + x["drums"]), kit=True).save(str(d / "mix.mid"))
                if seg.drums:
                    events_to_midi(seg.drums, kit=True).save(str(d / "ref_drums.mid"))
                (d / "prompt.txt").write_text(prompt, encoding="utf-8")
                (d / "tokens.json").write_text(
                    json.dumps({"prefix": x["prefix"], "body": x["body"], "drums": x["drums"]}), encoding="utf-8"
                )
                rows.append(
                    {
                        "dir": str(d),
                        "index": idx,
                        "song_id": seg.song_id,
                        "start": seg.start,
                        "end": seg.end,
                        "prompt": prompt,
                        "slots": tt.ids_to_values(x["prefix"]),
                        "seed": 1000 * idx,
                        "n_gen": len(x["drums"]) // 3,
                        "n_ref": len(seg.drums) // 3,
                        "stop": x["stop"],
                        "stop_rule": amt_generate.STOP_RULE,
                        "stop_ticks": x["stop_ticks"],
                        "midi_tokens": len(x["body"]),
                        "duration_s": seg.end_ticks / 100,
                        "cfg_scale": None,
                        "cfg_drop": [],
                        "seconds": round(sec, 3),
                    }
                )
            log.info("%s %d/%d %.2f s/gen", cond, len(rows), len(indices), sec)
        (cdir / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="AMT-Tag adapter folder")
    ap.add_argument("--config", default=str(CONFIGS / "amt" / "amt_tag.yaml"))
    ap.add_argument("--segments", default=str(protocol.VAL))
    ap.add_argument("--table", default=str(protocol.TABLE), help="tag-control request table")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None, help="only the first N tag-control requests (a check run)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    cfg = TrainConfig.from_yaml(args.config, {"dtype": args.dtype})
    model = amt_backbone.load_amt_tag_adapter(args.adapter, cfg, args.device)
    segs = LazySegments.from_file(args.segments)
    reqs = protocol.read_jsonl(Path(args.table) / "requests.jsonl")
    if args.limit is not None:
        reqs = reqs[: args.limit]
    t0 = time.time()
    generate_tag_control(model, segs, reqs, args.out / "tag_control", args.batch_size)
    if args.limit is not None:
        return
    indices = eval_quality.select_windows(segs, 150)
    generate_reference_match(model, segs, indices, args.out / "reference_match", args.batch_size)
    log.info("generation done in %.0f s", time.time() - t0)
