# Model card: AMT-CLaMP (`checkpoints/amt_clamp`)

AMT-Tag with the eight drum tags given as a CLaMP 3 text vector of an English sentence instead of one id per tag value
(`src/drumgen/amt/clamp.py`). The folder holds the LoRA adapter, the text projection `text_proj.pt` and the prefix id
map `amt_tag_prefix.json`.

**Requirements:** the CLaMP 3 text encoder is not included. Clone <https://github.com/sanderwood/clamp3>, download its
C2 weights into `clamp3/code` and follow the license of those weights (see `scripts/amt/README.md`).

**License:** trained on GigaMIDI (CC BY-NC 4.0): non-commercial use only. The base model
`stanford-crfm/music-medium-800k` is under Apache-2.0.

## Training

- Base model: `stanford-crfm/music-medium-800k`, revision `93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6`.
- Data: the earlier data cut (468,207 four-bar GigaMIDI windows); dropout, schedule and stopping rule are those of the
  earlier AMT-Tag (`configs/amt/amt_clamp.yaml`, trained with `scripts/amt/train_clamp.py`). Sentence vectors are
  standardised with `src/drumgen/amt/clamp3_std.npz`.
- Released weights: step 9,000, validation loss 0.4145.
- Comparison with the earlier AMT-Tag: `results/amt_clamp/README.md`.

## Use

```bash
CLAMP3=<clamp3 clone>/code python scripts/amt/eval_clamp.py generate --adapter checkpoints/amt_clamp \
    --segments <segments.jsonl> --index 0 --out runs/amt_clamp/gen
```
