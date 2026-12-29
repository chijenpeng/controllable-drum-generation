"""Helpers for the test_masked_* tests: tiny model, tiny config, synthetic shards (CPU only)."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from drumgen.diffusion.data import ShardDataset, make_synthetic_shard, to_device
from drumgen.diffusion.model import MaskedDrumModel, ModelConfig

TINY = ModelConfig(n_layers=2, d_model=32, n_heads=2, ffn_mult=2, dropout=0.0)
CFG = {
    "masking": {"p_full": 0.1, "ratio_jitter": 0.1},
    "tags": {"p_drop_all": 0.1, "p_drop_field": 0.05},
    "loss": {"pos_weight": 1.0, "w_vel": 1.0, "w_off": 1.0},
}


def tiny_model(seed: int = 0) -> MaskedDrumModel:
    torch.manual_seed(seed)
    return MaskedDrumModel(TINY).eval()


def make_dir(root: Path, n: int = 16, n_val: int = 8) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    make_synthetic_shard(root / "train_000", n, seed=0, split="train")
    make_synthetic_shard(root / "val_000", n_val, seed=1, split="validation")
    return root


def batch(root: Path, n: int = 4, split: str = "train") -> dict:
    ds = ShardDataset(root, split)
    items = [ds[i] for i in range(n)]
    return to_device({k: torch.stack([it[k] for it in items]) for k in items[0]}, "cpu")


def tiny_yaml(path: Path, data_dir: Path, out_dir: Path, steps: int = 4) -> Path:
    cfg = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "diffusion" / "masked_v0.yaml"))
    cfg.update(data_dir=str(data_dir), output_dir=str(out_dir))
    cfg["model"] = {"n_layers": 2, "d_model": 32, "n_heads": 2, "ffn_mult": 2, "dropout": 0.0}
    cfg["train"].update(
        batch_size=4, steps=steps, warmup=2, eval_every=2, save_every=2, log_every=1, num_workers=0, eval_windows=8
    )
    path.write_text(yaml.safe_dump(cfg))
    return path
