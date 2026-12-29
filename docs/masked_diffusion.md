# Masked-diffusion drum model

A small non-autoregressive model that generates a 4-bar drum part on a fixed grid, conditioned on the accompaniment
(all other tracks) and on eight drum-label tags. It is trained with absorbing-state masked diffusion and sampled in
8 parallel rounds. It is an alternative to the autoregressive MIDI-LLM.

- Code: `src/drumgen/diffusion/` (model, loss, sampler, data, export, decoded metrics)
- Data pipeline (re-cut on true bar lines): `src/drumgen/data/{barlines,grid,recut,label_eval}.py`,
  `scripts/data/recut_*.py`; the shard format is specified in [`grid_format.md`](grid_format.md)
- Scripts: `scripts/diffusion/`; configs: `configs/diffusion/`; tests: `tests/test_masked_*.py`, `tests/test_recut.py`
- Released checkpoint (logit adjustment, "v2"): `checkpoints/masked_diffusion/` (`model.pt`, `logit_bias.json`; see
  [`../checkpoints/README.md`](../checkpoints/README.md)). CC BY-NC 4.0 because the training data is GigaMIDI.

## Architecture

| | |
|---|---|
| Grid | 4 bars x 48 steps/bar = 192 steps, x 22 drum articulations (`data/drum_kit.py`); window = 4 true 4/4 bars |
| Targets per cell | `hit` (binary), `velocity` (4 layers), `offset` (8 micro-timing bins within the step) |
| Input per step | one-hot cell state (MASK / OFF / ON) + velocity + offset for all 22 articulations (one linear layer), 56-dim accompaniment feature vector, step / bar / beat-in-bar embeddings |
| Prefix tokens | 1 tempo token (log of the 4 per-bar beat durations) + 8 tag tokens (`groove, density, intensity, fills, crashes, timekeeper, subdivision, feel`; index 0 = NULL) |
| Conditioning | tags enter as prefix tokens **and** through FiLM: the concatenated tag embeddings -> `cond` vector -> scale/shift of both LayerNorms in every block (zero-initialised, so a FiLM model starts as the FiLM-less one) |
| Backbone | 8 pre-LN transformer layers, d = 384, 6 heads, FFN x4, dropout 0.1, full bidirectional attention over prefix + 192 steps; 20.6 M parameters |
| Heads | linear `hit` [22], `velocity` [22 x 4], `offset` [22 x 8] logits per step |

Tag values come from `data/drum_labels.py`, computed on the song's real bars. Optional features in the code that did **not** help and are off in the release: self-conditioning
(`model.self_cond`), a PRISM-style remask head (`model.remask`, `--remask-n`), label smoothing.

## Training

- **Absorbing masking.** Each window draws one corruption level `t ~ U(0,1)`; the mask ratio is the cosine schedule
  `cos(pi/2 * t)`, jittered per articulation (std 0.1); with probability 0.10 the whole window is masked (what inference
  starts from). Masked cells carry the absorbing MASK state; the loss is computed on masked cells only: BCE on `hit`,
  CE on `velocity` / `offset` at masked gold hits (D3PM absorbing state; MDLM-style masked objective).
- **Tag dropout** for classifier-free guidance: all tags -> NULL with p = 0.10, each field with p = 0.05
  (the accompaniment is never dropped).
- **Logit adjustment (v2).** Drum hits are very sparse and very unbalanced across articulations. Each articulation gets a
  positive weight `w_a = clip((max_rate / rate_a)^0.5, 1, 8)` in the hit BCE (rates from the first ~30k training
  windows). This shifts the optimal hit logit of articulation `a` by `+log w_a`, so the sampler adds
  `-log w_a` (`logit_bias.json`) to get calibrated hit probabilities back. `scripts/diffusion/train.py` writes
  `logit_bias.json` into the output directory when `loss.pos_weight_art=true`.
- **Recipe.** AdamW, effective batch 128 (micro-batch 16 x accumulation 8), bf16, lr 1e-4 cosine to 5 %, 300 warmup steps,
  FiLM parameters at 3x lr, seed 1000. Chain: v0 (22.7k steps, `masked_v0_real.yaml`) -> FiLM (+14k) -> FiLM2 (+14k) ->
  FiLM3 (+14k) -> **v2 = +14k with `loss.pos_weight_art=true`**. Every block restarts the optimizer and the schedule from
  the previous `last.pt`. Data: GigaMIDI drums re-cut on true bar lines (`recut_build.py`), songs with drum-to-grid
  alignment score < 0.6 removed; 362,695 train windows.

## Sampling

All samplers start from an all-MASK window and reveal cells over K rounds; after round k of K a fraction
`cos(pi/2 * k/K)` of the initially masked cells is still masked (MaskGIT-style cosine schedule). Revealed cells are never
changed.

- **Balanced sampler (used for every number below), K = 8.** For each articulation separately, the round's reveal budget
  is split into positives and negatives in the proportion of the model's predicted positive share among that
  articulation's masked cells; the most confident cells of each group are then revealed. Without it the sampler either
  floods or empties the sparse hit rows. The idea (per-channel budget split by predicted positive/negative mass) is taken
  from "Masked diffusion enables coherent beat tracking" (ISMIR 2026, arXiv 2608.04624); hits are drawn from the Bernoulli posterior
  of the chosen cells.
- **Logit bias**: `--logit-bias logit_bias.json` (required for the v2 weights; without it the model over-predicts rare
  articulations).
- **Guidance** (optional): classifier-free guidance per tag field, `logits += g * (l_full - l_{field=NULL})`
  (`--field-guidance crashes=0.5,fills=1.0`). It makes `crashes` / `fills` tags noticeably more controllable and costs
  F1 (see below), so it is off by default.

## Train and evaluate

Data is not in the repo. Build shards with `scripts/data/recut_build.py` -> `recut_repack.py --min-align 0.6` (see
`grid_format.md`), then:

```bash
# first run (from scratch), single GPU
CUDA_VISIBLE_DEVICES=0 python scripts/diffusion/train.py --config configs/diffusion/masked_v0_real.yaml

# one continuation block; repeat with init_from = previous last.pt (film -> film2 -> film3), then the logit-adjustment block:
CUDA_VISIBLE_DEVICES=0 python scripts/diffusion/train.py --config configs/diffusion/masked_v1_cont.yaml --resume \
  --set output_dir=runs/masked_diffusion/logitadj init_from=runs/masked_diffusion/film3/last.pt train.steps=14000 \
        model.film=true train.film_lr_mult=3 train.grad_accum=8 loss.pos_weight_art=true
#   first block: init_from=outputs/masked_v0_real/best.pt, no loss.pos_weight_art
#   -> runs/masked_diffusion/logitadj/{last.pt,logit_bias.json,summary.json,train_log.jsonl}

# tune / holdout split of the validation songs (tuning uses `tune` only)
python scripts/diffusion/split_val.py --data-dir <grid>/val --out val_song_split.json

# F1 on the tune windows (balanced, K = 8, 3 seeds)
python scripts/diffusion/eval.py --ckpt runs/masked_diffusion/logitadj/last.pt --data-dir <grid>/val --split validation \
  --windows-from val_song_split.json:tune:1000 --ks 8 --samplers balanced --seeds 0 1 2 --no-swap --decoded \
  --logit-bias runs/masked_diffusion/logitadj/logit_bias.json --dump-rows rows.npz --out f1.json

# clean test (official GigaMIDI test, de-duplicated against train/val; 1000 windows / 272 songs; seeds 0-4)
python scripts/data/recut_subset.py --ar-jsonl <test AR jsonl> --grid-dir <test grid> --n 1000 --seed 0 --out eval_subset_1000.json
python scripts/diffusion/eval.py --ckpt runs/masked_diffusion/logitadj/last.pt --data-dir <test grid> --split test \
  --subset-file eval_subset_1000.json --ks 8 --samplers balanced --seeds 0 1 2 3 4 --no-swap --decoded \
  --logit-bias runs/masked_diffusion/logitadj/logit_bias.json --dump-rows rows.npz --out f1.json
# + guidance: add  --field-guidance crashes=0.5,fills=1.0

# paired song-level bootstrap between two --dump-rows files (same windows and seeds)
python scripts/diffusion/pair_stats.py --a rows_a.npz --b rows_b.npz --data-dir <grid>/val --windows-from val_song_split.json:tune:1000

# tag control (requested tag vs tag realised by the generated drums; needs the source MIDI files)
python scripts/diffusion/control_eval.py --help

# listen: write generated + gold MIDI
python scripts/diffusion/sample.py --ckpt checkpoints/masked_diffusion/model.pt --data-dir <grid>/val --n 8 --steps 8 \
  --logit-bias checkpoints/masked_diffusion/logit_bias.json --out runs/masked_diffusion/samples/
```

The metric is the **class-matched onset F1** (`metrics.evaluate_pair`): generated and gold hits must be the same
articulation class and within the onset tolerance; the per-window F1 is averaged over windows (`mean F1`), and
`micro` pools hits. Seeds are sampling seeds; CIs are song-level paired bootstrap (10k resamples).

Tests (tiny synthetic models, CPU): `PYTHONPATH=src pytest -q`.

## Results (clean test split, balanced K = 8, 5 sampling seeds)

1000 windows from 272 songs of the official GigaMIDI test split, de-duplicated against train and validation by file hash;
nothing was tuned on this split and each checkpoint was evaluated once. "Step-matched control" = the same recipe
without logit adjustment and with the same number of training steps (film4).

| model | mean F1 | micro F1 | P | R | delta vs v0 | delta vs step-matched control (film4) |
|---|---|---|---|---|---|---|
| v0 (no FiLM, 22.7k steps) | 0.5838 | 0.5887 | 0.594 | 0.601 | - | -0.0391 [-0.0492, -0.0288] |
| v1 (FiLM, 28k steps) | 0.6121 | 0.6159 | 0.614 | 0.634 | +0.0283 [+0.0194, +0.0370] | -0.0108 [-0.0171, -0.0047] |
| film4 (step-matched control, 56k, no logit adj.) | 0.6229 | 0.6292 | 0.617 | 0.650 | +0.0391 [+0.0288, +0.0492] | - |
| **v2 (logit adjustment, 56k)** | **0.6268** | 0.6330 | 0.627 | 0.648 | **+0.0430 [+0.0328, +0.0531]** | **+0.0039 [+0.0020, +0.0058]** |
| v2 + guidance (crashes 0.5, fills 1.0) | 0.6126 | 0.6134 | 0.599 | 0.651 | +0.0289 [+0.0184, +0.0392] | -0.0102 [-0.0144, -0.0062] |

How to read it:

- v2 beats v1 by +0.0147 [+0.0086, +0.0210] and v0 by +0.0430, but **most of that gain is more training**: the
  step-matched control already gives +0.0391 over v0. Logit adjustment itself is worth about +0.004 F1 (CI excludes 0,
  small, single training seed); it raises precision of rare articulations, but ride bell, toms and china stay near 0 F1.
- Guidance trades F1 for control: on the tune split it raised the `fills` control score from +0.13 to +0.38 and `crashes`
  from +0.37 to +0.55 (null-corrected match gain, one window per song, wide CIs), and on the test split it costs
  -0.0141 F1 relative to v2 without guidance (guided v2 is on par with unguided v1).
- Decoded velocity / offset accuracy on matched hits did not improve with training on the test split (0.833 -> 0.814).
  These numbers have no CIs.
- Things tried that did not help (all reported in the experiment notes): self-conditioning (-0.0010 [-0.0050, +0.0033]),
  a remask / correctness head (AUROC 0.988, but every remask budget lowered F1), velocity/offset label smoothing
  (-0.0079 [-0.0123, -0.0035]).

## Credits

- Masked generative decoding with a cosine schedule: MaskGIT, arXiv [2202.04200](https://arxiv.org/abs/2202.04200)
- Absorbing-state discrete diffusion: D3PM, arXiv [2107.03006](https://arxiv.org/abs/2107.03006)
- Masked diffusion objective: MDLM, arXiv [2406.07524](https://arxiv.org/abs/2406.07524)
- FiLM conditioning: arXiv [1709.07871](https://arxiv.org/abs/1709.07871)
- Classifier-free guidance: arXiv [2207.12598](https://arxiv.org/abs/2207.12598)
- Logit adjustment for long-tailed classes: arXiv [2007.07314](https://arxiv.org/abs/2007.07314)
- "MaskBeat: Loopable Drum Beat Generation", arXiv [2507.03395](https://arxiv.org/abs/2507.03395)
- Per-channel balanced reveal budget (balanced sampler): "Masked diffusion enables coherent beat tracking" (ISMIR 2026),
  arXiv [2608.04624](https://arxiv.org/abs/2608.04624)
- Data: GigaMIDI (CC BY-NC 4.0), re-cut with `scripts/data/recut_build.py`
