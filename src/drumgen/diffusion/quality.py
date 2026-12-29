"""Reference-match evaluation of the masked model on a uniform-frame shard (drumgen.diffusion.uniform_shard): generate
with and without tags, then score exactly like the MIDI-LLM rows.

    python scripts/diffusion/quality_generate.py --ckpt checkpoints/masked_diffusion/model.pt \\
        --logit-bias checkpoints/masked_diffusion/logit_bias.json --data-dir <shard> --out <run>
    python scripts/diffusion/quality_score.py <run> --segments <validation.jsonl>

Generation uses the reported sampler settings (balanced, K = 8, guidance 1.0, logit bias, seed 0) and writes
<run>/gen.json: {condition: [{"index", "song_id", "start", "drums": events relative to the window start}]}. Scoring
writes <run>/{full_tags,no_tags}/manifest.jsonl and metrics.json with scripts/eval/evaluate.py, and the paired
comparison <run>/compare_full_vs_no_tags.txt.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from drumgen.data.dataset import LazySegments
from drumgen.data.drum_kit import ARTICULATIONS
from drumgen.diffusion.data import ShardDataset, to_device
from drumgen.diffusion.export import grid_to_events
from drumgen.diffusion.model import load_checkpoint
from drumgen.diffusion.sample import SampleConfig, sample
from drumgen.midillm import eval_protocol

CONDITIONS = ("full_tags", "no_tags")


def generate(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--logit-bias", required=True)
    ap.add_argument("--data-dir", required=True, help="uniform-frame shard of the 150 reference windows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if device.type == "cuda" and os.environ.get("MASKED_MEM_CAP_GB"):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(float(os.environ["MASKED_MEM_CAP_GB"]) * 2**30 / total)
    model, cfg = load_checkpoint(a.ckpt, device)
    ds = ShardDataset(a.data_dir, "validation")
    with open(next(Path(a.data_dir).glob("*.jsonl"))) as f:
        side = [json.loads(line) for line in f]
    if len(side) != len(ds):
        raise SystemExit("the shard and its sidecar have different lengths")
    items = [ds[i] for i in range(len(ds))]
    w = to_device({k: torch.stack([it[k] for it in items]) for k in items[0]}, device)
    lb = json.loads(Path(a.logit_bias).read_text())
    bias = tuple(float(lb.get(x.name, 0.0)) for x in ARTICULATIONS) if isinstance(lb, dict) else tuple(lb)
    sc = SampleConfig(
        **{
            **cfg["sample"],
            "sampler": "balanced",
            "steps": 8,
            "guidance_scale": 1.0,
            "seed": a.seed,
            "logit_bias": bias,
        }
    )
    step_s = w["step_s"].cpu().numpy()
    res = {"sample_cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(sc).items()}}
    for cond in CONDITIONS:
        tags = ds.tags.astype(np.int64) if cond == "full_tags" else np.zeros_like(ds.tags, dtype=np.int64)
        out = []
        for lo in range(0, len(ds), a.batch_size):
            sl = slice(lo, lo + a.batch_size)
            batch = {"acc": w["acc"][sl], "beat_s": w["beat_s"][sl], "tags": torch.from_numpy(tags[sl]).to(device)}
            gen = sample(model, batch, sc)
            hit, vel, off = (gen[k].cpu().numpy().astype(np.uint8) for k in ("hit", "vel", "off"))
            for j in range(hit.shape[0]):
                i = lo + j
                out.append(
                    {
                        "index": side[i]["ar_line"],
                        "song_id": side[i]["song_id"],
                        "start": side[i]["start_s"],
                        "drums": [int(x) for x in grid_to_events(hit[j], vel[j], off[j], step_s[i], 0.5)],
                    }
                )
        res[cond] = out
        print(cond, len(out), "windows; mean hits", np.mean([len(o["drums"]) // 3 for o in out]), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "gen.json").write_text(json.dumps(res))


def score(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, help="folder holding gen.json")
    ap.add_argument("--segments", required=True, help="validation.jsonl of the earlier cut")
    a = ap.parse_args(argv)
    segs = LazySegments.from_file(a.segments)
    gen = json.loads((a.out / "gen.json").read_text())
    for cond in CONDITIONS:
        cdir = a.out / cond
        cdir.mkdir(exist_ok=True)
        with open(cdir / "manifest.jsonl", "w") as f:
            for g in gen[cond]:
                seg = segs[g["index"]]
                if seg.song_id != g["song_id"] or abs(seg.start - g["start"]) >= 1e-3:
                    raise SystemExit(f"generation {g['index']} does not match the segments file")
                prompt = eval_protocol.build_prompt(seg, task_only=(cond == "no_tags"))
                row = eval_protocol.quality_row(
                    seg, g["index"], cdir, prompt, 0, {"drums": g["drums"], "body": [], "stop": "diffusion"}, 0.0
                )
                f.write(json.dumps(row) + "\n")
        if not eval_protocol.run_evaluate(cdir / "manifest.jsonl", cdir / "evaluate.txt"):
            raise SystemExit(f"evaluate.py failed for {cond}")
    metrics = {c: json.loads((a.out / c / "metrics.json").read_text()) for c in CONDITIONS}
    text = eval_protocol.compare_metrics(metrics["full_tags"], metrics["no_tags"])
    (a.out / "compare_full_vs_no_tags.txt").write_text(text)
    print(text)
