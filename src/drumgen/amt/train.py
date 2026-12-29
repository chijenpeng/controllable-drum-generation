"""Train the AMT-Tag adapter (tag prefix) with the shared training entry point (``drumgen.ar.train.run_training``).

Run from the repository root (GPU):
    python scripts/amt/train.py --config configs/amt/amt_tag.yaml
    python scripts/amt/train.py --config configs/amt/amt_tag_earlier.yaml   (to convergence, with early stopping)
    python scripts/amt/train.py --config configs/amt/amt_tag.yaml --set max_steps=20 output_dir=...
``--set`` overrides any TrainConfig key, as in scripts/midillm/train.py.

Importing ``backbone`` registers ``amt-tag`` at module top level (spawned DataLoader workers re-import it);
``prepare_config`` checks the config and pins the AMT base to revision 93b6eb7; ``install`` points the shared tokenizer
loader and LoRA wrapper at the AMT-Tag versions in this process.

``early_stopping_patience: N`` (a TrainConfig key): run_training adds one ``EarlyStoppingCallback(N, threshold 0.0)``,
so training stops after N evaluations in a row without a lower eval_loss and ``load_best_model_at_end`` saves the best
checkpoint as adapter/. For AMT-Tag the patience counter is also restored on resume (``restore_patience_on_resume``).

``main`` seeds torch with the config's seed before run_training. The init noise of the kit rows
(``init_kit_embeddings``) is drawn before the Trainer seeds, from torch's default generator, whose seed here changes
with every process; checkpoints do not store lm_head's base rows. With the seed, a run resumed from a checkpoint
rebuilds the same base rows (and two runs start from the same weights).
"""

from __future__ import annotations

import argparse

from drumgen.amt import backbone as amt_backbone
from drumgen.ar.train import TrainConfig, parse_overrides, run_training


def restore_patience_on_resume() -> None:
    """Make run_training's Trainer set ``restore_callback_states_from_checkpoint``.

    A run resumed with resume_from_checkpoint then takes the patience counter back from the checkpoint's
    trainer_state.json, so a resume does not move the stopping point. The callback itself is the one run_training
    adds. run_training looks ``Trainer`` up in drumgen.ar.train when it runs, so a subclass is assigned there, in this
    process only (as ``backbone.install`` does for the tokenizer and the LoRA wrapper).
    """
    from transformers import Trainer

    import drumgen.ar.train as T

    class ResumablePatienceTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.restore_callback_states_from_checkpoint = True

    T.Trainer = ResumablePatienceTrainer


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="YAML config (configs/amt/amt_tag.yaml or amt_tag_earlier.yaml)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = ap.parse_args(argv)
    cfg = amt_backbone.prepare_config(TrainConfig.from_yaml(args.config, parse_overrides(args.set)))
    amt_backbone.install()
    if cfg.early_stopping_patience is not None:
        restore_patience_on_resume()
    import torch

    torch.manual_seed(cfg.seed)  # the kit-row init noise, drawn before the Trainer seeds (see the module docstring)
    return run_training(cfg)


if __name__ == "__main__":
    main()
