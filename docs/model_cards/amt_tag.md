# Model card: AMT-Tag (`checkpoints/amt_tag`)

LoRA adapter on the Anticipatory Music Transformer (`stanford-crfm/music-medium-800k`, revision
`93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6`) with a 12-id tag prefix for 4-bar drum accompaniment. Used for Table 3 and
the parser route.

**License:** trained on GigaMIDI (CC BY-NC 4.0): non-commercial use only. The base model is under Apache-2.0.

## Training

- Data: re-cut `train_align06`, 362,695 windows from 17,903 songs (songs with `align_score < 0.6` dropped), with the drum
  tags that come with the data. Evaluation: the 1,000 `validation_align06` windows (225 songs) cut by
  `scripts/data/recut_eval_windows.py`.
- Batch 2 x gradient accumulation 16, learning rate 3e-4 cosine over 1 epoch (11,335 steps), warm-up 3 %, LoRA r 32 /
  alpha 64 / dropout 0.05 on `c_attn`, `c_proj`, `c_fc` and `lm_head`, plus the 88 kit rows and 82 prefix rows of the
  input embedding; bf16, seed 0. One RTX 5070 Ti (16 GB), 10.6 h, train loss 0.3224.
- Released weights: step 11,000 of 11,335 (epoch 0.97), best eval loss 0.33560; early stopping (patience 6) did not
  trigger.
- `adapter_model.safetensors` sha256: `fdf36f1ec701bec8c940c2f90b2091c1cf012a8f93cd471e3911a7abe428f660`
- Configuration: `configs/amt/amt_tag_recut.yaml`, trained with `scripts/amt/train.py`.

## Use

```bash
python scripts/amt/generate.py --adapter checkpoints/amt_tag --segments <segments.jsonl> --index 0 --out runs/amt_tag/gen
```

The generation and evaluation scripts read `configs/amt/amt_tag.yaml`, whose model settings this run shares. Evaluation
results: `results/README.md`.
