# Model card: masked diffusion (`checkpoints/masked_diffusion`)

Conditional 4-bar drum generator: given the accompaniment tracks (56-dim per-step features), the tempo and eight drum
tags, it fills a 192-step x 22-articulation grid (hit / velocity / micro-timing offset) by iterative masked decoding.
Architecture and training: `docs/masked_diffusion.md`.

## Files

| File | Contents |
|---|---|
| `model.pt` | `{"model": state_dict, "cfg": training config}`, fp32, 20,624,542 parameters; load with `drumgen.diffusion.model.load_checkpoint` |
| `logit_bias.json` | 22 floats `-log w_a`, **must** be added to the hit logits at sampling (`--logit-bias`) |

With the first run (best checkpoint at step 22,000) and four continuation blocks of 14,000 steps the model has 78,000
cumulative steps (report, Table 2). The file holds no optimizer state: it serves inference and `init_from`, not
`--resume`.

## Data and license
**License: CC BY-NC 4.0, non-commercial use only.** Trained from scratch on drum tracks and accompaniment of
**GigaMIDI** (CC BY-NC 4.0; access terms: non-commercial research or education), re-cut on true 4/4 bar lines
("recut v0": 362,695 training windows, songs with drum-to-grid alignment score below 0.6 removed). The training data is
not redistributed here (`data/README.md` rebuilds it).

## Results (clean test, official GigaMIDI test split de-duplicated against train/val: 1000 windows, 272 songs; balanced sampler, K = 8, 5 seeds; class-matched onset F1)
| model | mean F1 | delta vs step-matched control without logit adjustment (95% song-bootstrap CI) |
|---|---|---|
| v0 | 0.5838 | -0.0391 [-0.0492, -0.0288] |
| v1 (FiLM) | 0.6121 | -0.0108 [-0.0171, -0.0047] |
| step-matched control | 0.6229 | - |
| **v2 (this model)** | **0.6268** | **+0.0039 [+0.0020, +0.0058]** |
| v2 + guidance crashes 0.5, fills 1.0 | 0.6126 | -0.0102 [-0.0144, -0.0062] |

Most of the gain over v0 (+0.0430) comes from longer training; logit adjustment itself adds about +0.004 (one training
seed). Rare articulations (ride bell, toms, china) remain near 0 F1.

## Required sampler settings
- sampler `balanced`, `steps` (K) = 8, `hit_rule` sample, `vel_rule` argmax (the defaults stored in `cfg["sample"]`)
- `--logit-bias logit_bias.json` (always)
- optional guidance: `--field-guidance crashes=0.5,fills=1.0` (more crashes / fills control, about -0.014 F1)
- grid shift 0.5 is stored in the config (`grid_shift`) and read by `eval.py` / `sample.py`

```bash
python scripts/diffusion/sample.py --ckpt checkpoints/masked_diffusion/model.pt --data-dir <grid>/val --n 8 --steps 8 \
    --logit-bias checkpoints/masked_diffusion/logit_bias.json --out runs/masked_diffusion/samples
```

## Limitations
Fixed 4 bars of true 4/4, 22 articulations; rare drum parts are poorly placed; decoded velocity / offset accuracy
does not improve with training on the test split; tag control was measured only on the tune split (one window per song).
