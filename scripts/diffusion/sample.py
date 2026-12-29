#!/usr/bin/env python
"""Generate drums for windows of a split with a trained masked model; write generated and gold MIDI.

    python scripts/diffusion/sample.py --ckpt outputs/masked_v0/best.pt --data-dir data/grid --split validation \
        --n 8 --sampler balanced --steps 8 --out outputs/masked_v0/samples
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from drumgen.data.drum_kit import ARTICULATIONS
from drumgen.diffusion.data import ShardDataset, to_device
from drumgen.diffusion.export import grid_to_midi
from drumgen.diffusion.model import load_checkpoint
from drumgen.diffusion.sample import SAMPLERS, SampleConfig, parse_field_guidance, sample


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--n", type=int, default=8, help="first n windows of the split")
    ap.add_argument("--sampler", choices=SAMPLERS, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--hit-rule", choices=("sample", "threshold"), default=None)
    ap.add_argument("--guidance", type=float, default=None, help="classifier-free guidance scale (1 = off)")
    ap.add_argument("--field-guidance", default=None, help="e.g. crashes=0.5,fills=1.0 (diffusion/sample.py)")
    ap.add_argument(
        "--logit-bias",
        default=None,
        help="json: list of 22 floats or {articulation: bias} (the v2 release needs its logit_bias.json)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tags", action="store_true", help="all tags NULL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model, cfg = load_checkpoint(args.ckpt, device)
    shift = cfg.get("grid_shift", 0.0)
    sc = SampleConfig(**{**cfg["sample"], "seed": args.seed})
    for field, val in (
        ("sampler", args.sampler),
        ("steps", args.steps),
        ("hit_rule", args.hit_rule),
        ("guidance_scale", args.guidance),
    ):
        if val is not None:
            setattr(sc, field, val)
    if args.field_guidance:
        sc.field_guidance = parse_field_guidance(args.field_guidance)
    if args.logit_bias:
        lb = json.load(open(args.logit_bias))
        sc.logit_bias = tuple(float(lb.get(a.name, 0.0)) for a in ARTICULATIONS) if isinstance(lb, dict) else tuple(lb)
    ds = Subset(ShardDataset(args.data_dir, args.split), range(args.n))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    i = 0
    for raw in DataLoader(ds, batch_size=min(args.n, 16)):
        batch = to_device(raw, device)
        if args.no_tags:
            batch["tags"] = torch.zeros_like(batch["tags"])
        gen = sample(model, batch, sc)
        for b in range(batch["acc"].shape[0]):
            step_s = raw["step_s"][b].numpy()
            grid_to_midi(
                gen["hit"][b].cpu().numpy(), gen["vel"][b].cpu().numpy(), gen["off"][b].cpu().numpy(), step_s, shift
            ).save(out / f"{i:03d}_gen.mid")
            grid_to_midi(raw["hit"][b].numpy(), raw["vel"][b].numpy(), raw["off"][b].numpy(), step_s, shift).save(
                out / f"{i:03d}_gold.mid"
            )
            i += 1
    print(f"wrote {i} generated / gold MIDI pairs to {out}  ({sc})")


if __name__ == "__main__":
    main()
