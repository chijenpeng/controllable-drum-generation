# Model card: earlier AMT-Tag (`checkpoints/amt_tag_earlier`)

The AMT-Tag model trained on the earlier data cut. It is the reference of the AMT-CLaMP comparison (Table 4) and is not
used elsewhere in the report.

**License:** trained on GigaMIDI (CC BY-NC 4.0): non-commercial use only. The base model is under Apache-2.0.

- Data: GigaMIDI 22k train (468,207 4-bar windows), `gigamidi22k_4bar_v2tags` built with `scripts/data/build_v2tags.py`;
  val300 for evaluation.
- Training: 3-epoch cosine schedule (43,896 steps), evaluation every 500 steps on the first 1,000 val300 windows,
  early stopping with patience 6; batch 2 x gradient accumulation 16, learning rate 3e-4, warm-up 3 %, LoRA r 32 /
  alpha 64 / dropout 0.05, bf16, seed 0; 7.1 h on one GPU.
- Released weights: step 4,000 (epoch 0.27), best eval loss 0.41927; training stopped at step 7,000.
- `adapter_model.safetensors` sha256: `cbe78ba60d5322b4d48599536d1f7bbb719bbb6acb8a5b0bbd747c8db02c4d9c`
- Configuration: `configs/amt/amt_tag_earlier.yaml`, trained with `scripts/amt/train.py`.

Use it like AMT-Tag, with `--adapter checkpoints/amt_tag_earlier`.
