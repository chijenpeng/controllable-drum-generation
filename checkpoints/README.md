# Checkpoints

Weights are assets of the GitHub release `checkpoints-v1` of this repository, not files in git.

```bash
python scripts/download_checkpoints.py                   # every checkpoint into checkpoints/<name>/
python scripts/download_checkpoints.py --only amt_tag    # one of them (repeatable)
```

While the repository is private, plain HTTPS downloads are refused. Download the archives with the GitHub CLI and unpack
them with the same sha256 check:

```bash
gh release download checkpoints-v1 -R chijenpeng/controllable-drum-generation -D <dir>
python scripts/download_checkpoints.py --from-dir <dir>
```

**The weights are not covered by the MIT license of the code.** All models were trained on GigaMIDI (CC BY-NC 4.0; its
access terms limit use to non-commercial research or education): **non-commercial use only**. The MIDI-LLM adapter is
also under the Llama 3.2 Community License (Built with Llama).

| Model | Report | Release asset | Size (bytes) | Archive sha256 | Unpacks to | License |
|---|---|---|---|---|---|---|
| MIDI-LLM (released as Llama-MIDI-LLM-Drums) | Table 3 | `midillm.tar.gz` | 106,276,166 | `ff55aa0917eae111da986b820527a160e655ea6a409c3f00db14c1bc3e932d9c` | `checkpoints/midillm/` | Llama 3.2 Community License; non-commercial |
| Masked diffusion | Table 3 | `masked_diffusion.tar.gz` | 76,596,809 | `c4bef61d313b93f33766cd1d0542783db21f1c6cb269632ac91f4145e9276568` | `checkpoints/masked_diffusion/` | CC BY-NC 4.0 |
| AMT-Tag | Table 3, §5.3 | `amt_tag.tar.gz` | 53,924,736 | `a872494453382db53fce4514fb9b35ce6f30c089522e7fe85c8ddb048b8c3d4b` | `checkpoints/amt_tag/` | non-commercial (base model: Apache-2.0) |
| Earlier AMT-Tag | Table 4 | `amt_tag_earlier.tar.gz` | 53,893,248 | `b82e3a4d30f9f401ad7cc80e631f01b0350ae3b63a5f52d01a7cd46eda4d6fc9` | `checkpoints/amt_tag_earlier/` | non-commercial (base model: Apache-2.0) |
| AMT-CLaMP | Table 4 | `amt_clamp.tar.gz` | 77,236,452 | `31ab80326ff847526a763dd1eaa7462e11c90c6e43c8ab1bc2d7acdeddc55855` | `checkpoints/amt_clamp/` | non-commercial (base model: Apache-2.0) |

## Which weights

| Model | Contents | Training state |
|---|---|---|
| MIDI-LLM | LoRA adapter on `slseanwu/MIDI-LLM_Llama-3.2-1B` | best validation checkpoint, step 11,000 of 11,335 (eval_loss 0.3788); `adapter_model.safetensors` sha256 `4a23f839703759762262fcdea59ff1a2e3c9d1f8100eeef8f32bff30620304b3` |
| Masked diffusion | `model.pt` (weights and config, 20,624,542 parameters) and `logit_bias.json`, which is required at sampling | 78,000 cumulative steps; `model.pt` sha256 `93222afc069bf3610bb944ca829c6ed38820f4745d9fa89b43793e79df5ac97e`. It holds no optimizer state: use it for inference or as `init_from`, not with `--resume` |
| AMT-Tag | LoRA adapter on `stanford-crfm/music-medium-800k` @ `93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6` | re-cut windows, step 11,000 of 11,335 (eval_loss 0.3356); adapter sha256 `fdf36f1ec701bec8c940c2f90b2091c1cf012a8f93cd471e3911a7abe428f660` |
| Earlier AMT-Tag | the same model | earlier data cut (468,207 windows), step 4,000 (eval_loss 0.4193); the reference AMT-CLaMP is compared with; adapter sha256 `cbe78ba60d5322b4d48599536d1f7bbb719bbb6acb8a5b0bbd747c8db02c4d9c` |
| AMT-CLaMP | LoRA adapter and text projection `text_proj.pt` | earlier data cut, step 9,000 (eval_loss 0.4145). Needs the [CLaMP 3](https://github.com/sanderwood/clamp3) text encoder code and weights, downloaded separately |

Model cards: [`docs/model_cards/`](../docs/model_cards/).

## Paths to pass to the scripts

| Model | Arguments |
|---|---|
| MIDI-LLM | `--adapter checkpoints/midillm` |
| Masked diffusion | `--ckpt checkpoints/masked_diffusion/model.pt --logit-bias checkpoints/masked_diffusion/logit_bias.json` |
| AMT-Tag | `--adapter checkpoints/amt_tag` |
| Earlier AMT-Tag | `--adapter checkpoints/amt_tag_earlier` |
| AMT-CLaMP | `--adapter checkpoints/amt_clamp` (`scripts/amt/eval_clamp.py`, with `CLAMP3=<clamp3 clone>/code`) |
