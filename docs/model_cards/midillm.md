# Model card: Llama-MIDI-LLM-Drums (MIDI-LLM, `checkpoints/midillm`)

**Built with Llama.**

LoRA adapter on MIDI-LLM that writes a 4-bar drum part (AMT kit tokens) for a given accompaniment and a drum-tag prompt.
It is the autoregressive system of the report, trained on the same re-cut windows as masked diffusion.

**License:** the adapter is a derivative of `slseanwu/MIDI-LLM_Llama-3.2-1B` and is distributed under the
[Llama 3.2 Community License](https://www.llama.com/llama3_2/license/), including its
[Acceptable Use Policy](https://www.llama.com/llama3_2/use-policy); the archive holds the license copy (`LICENSE`) and
`NOTICE`. It was trained on GigaMIDI (CC BY-NC 4.0, gated): **non-commercial use only**.

Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.

## Model

| | |
|---|---|
| Base model | `slseanwu/MIDI-LLM_Llama-3.2-1B`, revision `8b82ab9ec144348900e9ea4623b123e0b12f60b3` (pinned by the loading code) |
| Adapter | PEFT LoRA, r = 32, alpha = 64, dropout = 0.05, no bias |
| LoRA targets | `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` plus `lm_head` |
| Kit vocabulary | 88 AMT kit token rows (ids 155640-155727) trained through `trainable_token_indices` on `embed_tokens`, initialised from the GM drum embeddings |
| Trainable parameters | 28,655,296 of 1,752,540,864 (1.64 %) |
| Task | 4 bars of 4/4, anticipation mode, `max_length` 2048, prompt = JSON tags (tempo, time signature, instruments, drum tags) |

## Training

- Data: re-cut `train_align06` (windows on true bar lines, songs with `align_score < 0.6` dropped), 362,695 windows;
  evaluation on 1,000 evenly spaced `validation_align06` windows.
- Batch 1 x gradient accumulation 32, learning rate 2e-4 cosine, warm-up 3 %, bf16, gradient checkpointing, seed 0;
  1 epoch = 11,335 optimizer steps on one RTX 4070 (12 GB), about 23.6 h, train loss 0.3336.
- The released weights are the best validation checkpoint, step 11,000 (`load_best_model_at_end`), eval loss 0.3788.
- Configuration: `configs/midillm/gigamidi20k_4bar_recut_1gpu.yaml`.

## Evaluation on the re-cut windows

`scripts/midillm/eval_recut.py`: one sample per window, full prompt with the window's gold tags, top-p 0.98, temperature
1.0, at most 600 events / 1,012 AMT tokens, kit ids, stop half a 16th before the window end, seed 0; class-matched onset
F1 (tolerance 50 ms) against the grid gold, the scorer and windows of the masked model.

| Subset | Windows / songs | Class F1 | Precision | Recall | Hits per window: generated vs gold |
|---|---|---|---|---|---|
| Validation subset | 1,000 / 212 | 0.5616 | 0.5550 | 0.5994 | 58.97 vs 52.78 |
| Test, strict subset | 1,000 / 272 | 0.5757 | 0.5644 | 0.6157 | 60.84 vs 54.71 |

Macro class F1 0.443 (validation) / 0.430 (test). Rare articulations (toms, china, splash, ride bell / edge) score close
to zero.

## Use

```bash
python scripts/midillm/generate.py --adapter checkpoints/midillm --kit --segments <segments.jsonl> --out runs/midillm/gen
```
