# Masked diffusion (report §3.3)

A drum model trained from scratch that fills a grid of 192 time steps (4 bars × 48) by 22 drum sounds over eight
rounds. Each cell holds hit / no hit, a velocity layer (4) and a timing offset within the step (8 bins). An eight-layer
bidirectional Transformer encoder (d = 384, 6 heads, 20.6M parameters) reads one token per step, formed from the step's
22 cells and 56 accompaniment features (onsets and sounding notes for 16 instrument families and 12 pitch classes); a
tempo token and eight tag tokens precede the grid, and the tags also modulate every layer through FiLM. It receives no
genre, meter or instrument list. Code: `src/drumgen/diffusion/`; full description: `../../docs/masked_diffusion.md`;
grid format: `../../docs/grid_format.md`.

## Checkpoint

`checkpoints/masked_diffusion/` (`../../checkpoints/README.md`): `model.pt` (the final checkpoint of the last block) and
`logit_bias.json`. **The logit bias is required at sampling** (`--logit-bias logit_bias.json`): the last block
up-weights rare sounds (toms, ride bell, ...) in the hit loss, and the bias removes that shift. Sampler: balanced,
8 rounds; hits are sampled, velocity and offset take their most likely value.

## Training (78,000 cumulative steps)

1. From scratch without FiLM: `configs/diffusion/masked_v0_real.yaml`, 22,664 steps, batch 128, learning rate
   3e-4 cosine; the best checkpoint is step 22,000.
2. Four continuation blocks of 14,000 steps each with `configs/diffusion/masked_v1_cont.yaml` (fresh optimizer,
   learning rate 1e-4): the first starts from that run's best checkpoint and adds FiLM; each later block starts from the
   previous `last.pt`; the last block adds the rare-sound weighting (`loss.pos_weight_art=true`) and is the release.

```bash
python scripts/diffusion/train.py --config configs/diffusion/masked_v0_real.yaml
python scripts/diffusion/train.py --config configs/diffusion/masked_v1_cont.yaml --resume \
  --set output_dir=runs/masked_diffusion/logitadj init_from=runs/masked_diffusion/film3/last.pt train.steps=14000 \
        model.film=true train.film_lr_mult=3 train.grad_accum=8 loss.pos_weight_art=true    # the last block
```

`../../docs/masked_diffusion.md` ("Train and evaluate") lists the arguments of the earlier blocks. Training took about
4.5 h in total on one RTX 4070 SUPER.

## Sampling and evaluation

```bash
CK=checkpoints/masked_diffusion
# listen: generated and reference MIDI for a few validation windows
python scripts/diffusion/sample.py --ckpt $CK/model.pt --data-dir data/recut_v0/grid_centred_mmap/val \
  --n 8 --steps 8 --logit-bias $CK/logit_bias.json --out runs/masked_diffusion/samples
# class F1 on a window subset (balanced sampler, K = 8)
python scripts/diffusion/eval.py --ckpt $CK/model.pt --data-dir data/recut_v0/grid_centred_mmap/test --split test \
  --subset-file data/recut_v0/test/eval_subset_1000.json --ks 8 --samplers balanced --seeds 0 1 2 3 4 --no-swap --decoded \
  --logit-bias $CK/logit_bias.json --out f1.json
```

For Table 3, masked diffusion is evaluated on the shared windows of the earlier cut. Each window is read as four bars of
4/4 on 192 equal steps (the "uniform frame" of `build_uniform_shard.py`).

```bash
V=data/processed/gigamidi22k_4bar_v2tags/validation.jsonl
R=runs/masked_diffusion
# tag control on the 60 frozen windows
python scripts/diffusion/build_uniform_shard.py --segments $V --out $R/shard_tag_control \
  --tag-control-windows eval_sets/tag_control/windows.json
python scripts/diffusion/control_eval.py generate --ckpt $CK/model.pt --data-dir $R/shard_tag_control \
  --out $R/tag_control --sampler balanced --steps 8 --seed 0 --guidance 1.0 --logit-bias $CK/logit_bias.json \
  --tag-control-windows eval_sets/tag_control/windows.json
python scripts/diffusion/control_eval.py score --out $R/tag_control --midi-root data/raw/gigamidi/val300 \
  --analyze-controls scripts/eval/analyze_controls.py
# class F1 on the 150 reference-match windows
python scripts/diffusion/build_uniform_shard.py --segments $V --out $R/shard_reference_match \
  --reference-windows eval_sets/reference_match_val150.json
python scripts/diffusion/quality_generate.py --ckpt $CK/model.pt --logit-bias $CK/logit_bias.json \
  --data-dir $R/shard_reference_match --out $R/reference_match
python scripts/diffusion/quality_score.py $R/reference_match --segments $V
```

The saved outputs are in `../../results/main_comparison/midillm_diffusion/`.

Diagnostics and ablations kept with their tests: `fit_bias.py`, `tag_sweep.py`, `val_loss.py`,
`train_remask.py` (a remask head that did not help), `eval_subset.py`, `split_val.py`,
`pair_stats.py`.
