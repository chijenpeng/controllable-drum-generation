#!/usr/bin/env python
"""Train a LoRA drum-accompaniment adapter on top of MIDI-LLM.

Usage:
    python scripts/midillm/train.py --config configs/midillm/gigamidi20k_4bar_recut_1gpu.yaml
    python scripts/midillm/train.py --config configs/midillm/gigamidi20k_4bar_recut_1gpu.yaml \\
        --set lora.r=16 max_steps=100

Any key of ``TrainConfig`` (nested keys with dots) can be overridden with --set.
Two GPUs: ``torchrun --standalone --nproc_per_node=2 scripts/midillm/train.py --config ...``.
"""

import argparse

from drumgen.ar.train import TrainConfig, parse_overrides, run_training


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="YAML config")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = ap.parse_args()
    cfg = TrainConfig.from_yaml(args.config, parse_overrides(args.set))
    run_training(cfg)


if __name__ == "__main__":
    main()
