#!/usr/bin/env python
"""Masked validation losses of checkpoints on the tune (or holdout) windows, exactly as scripts/diffusion/train.py
evaluates them (fixed masks seed 1234, no tag dropout, bf16 off on CPU). Prints one json line per checkpoint.

    python scripts/diffusion/val_loss.py --split-file S.json --which tune \\
        --ckpt outputs/masked_v0_real/best.pt runs/cont/last.pt
"""

import argparse
import json

import torch
from torch.utils.data import DataLoader, Subset

from drumgen.diffusion import train as mt
from drumgen.diffusion.data import ShardDataset  # noqa: E402
from drumgen.diffusion.eval_split import load_split  # noqa: E402
from drumgen.diffusion.model import load_checkpoint  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", nargs="+", required=True)
ap.add_argument("--data-dir", default="data/recut_v0/grid_centred_mmap/val")
ap.add_argument("--split-file", required=True)
ap.add_argument("--which", default="tune")
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
torch.set_num_threads(a.threads)
ds = Subset(ShardDataset(a.data_dir, "validation"), load_split(a.split_file, a.which)["windows"])
dl = DataLoader(ds, 128, shuffle=False, num_workers=0)
for ck in a.ckpt:
    model, cfg = load_checkpoint(ck, torch.device("cpu"))
    ev = mt.evaluate(model, dl, cfg, torch.device("cpu"), False)
    print(
        json.dumps({"ckpt": ck, "which": a.which, **{k: v for k, v in ev.items() if not isinstance(v, list)}}),
        flush=True,
    )
