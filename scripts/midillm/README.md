# MIDI-LLM (report §3.2)

LoRA fine-tuning of `slseanwu/MIDI-LLM_Llama-3.2-1B` (Llama 3.2 1B with AMT's MIDI tokens). The song metadata and the
requested drum tags are written as a JSON prompt (`src/drumgen/data/prompt.py`; full format in Appendix C of the
report); tags that are not given are left out. The music follows in AMT's anticipation format: each accompaniment note
is a control placed 5 s before its onset, interleaved with the drum notes the model generates. The 88 drum tokens
(22 sounds × 4 velocity layers, `src/drumgen/data/drum_kit.py`) are initialised from the pretrained tokens of
the same drum sounds, and the loss covers only the drum tokens.

The base model, tokenizer and config are loaded at the pinned Hub revision
`8b82ab9ec144348900e9ea4623b123e0b12f60b3` (the one used for training); the TrainConfig key `model_revision`
overrides it.

## Checkpoint

`checkpoints/midillm` (`../../checkpoints/README.md`), released as **Llama-MIDI-LLM-Drums** (Built with Llama;
Llama 3.2 Community License, non-commercial): the best validation checkpoint, **step 11,000** of 11,335
(eval_loss 0.3788 on 1,000 validation windows).

## Training

```bash
python scripts/midillm/train.py --config configs/midillm/gigamidi20k_4bar_recut_1gpu.yaml
python scripts/midillm/train.py --config configs/midillm/gigamidi20k_4bar_recut_1gpu.yaml --set max_steps=20   # smoke test
```

`configs/midillm/gigamidi20k_4bar_recut_1gpu.yaml`: re-cut windows `data/recut_v0/train/train_align06.jsonl`
(362,695), evaluation on 1,000 windows spread over `data/recut_v0/val/validation_align06.jsonl` every 500 steps,
1 epoch = 11,335 steps, batch 1 × 32, learning rate 2e-4 cosine with 3 % warm-up, LoRA r 32 / α 64 / dropout 0.05,
bf16, seed 0, prompt dropout 0.5 (instrument subset) / 0.3 (each field) / 0.15 (all fields). The run took 23.6 h on
one RTX 4070 SUPER (12 GB).

## Generation

```bash
# windows from a segments file
python scripts/midillm/generate.py --adapter <adapter> --kit --segments data/recut_v0/val/validation_align06.jsonl --n 20 --out outputs/gen_test
# a whole MIDI file with requested tags
python scripts/midillm/generate.py --adapter <adapter> --kit --midi song.mid --out outputs/song --control timekeeper=ride --control intensity=3
# demos with audio (needs a GM soundfont)
python scripts/midillm/render_demo.py --adapter <adapter> --segments <segments> --max-songs 4 --out outputs/demo --soundfont <sf2>
```

## Evaluation (report §4.3, Table 3)

MIDI-LLM is run through the shared frozen protocol with `scripts/midillm/eval_protocol.py`; the scorers are
the same as for AMT-Tag. The
`--segments` file is the earlier-cut validation file whose line numbers the frozen tables use
(`data/processed/gigamidi22k_4bar_v2tags/validation.jsonl`, built as in `../../data/README.md`).

```bash
V=data/processed/gigamidi22k_4bar_v2tags/validation.jsonl
# tag control: one generation per frozen request (1,250 generations cover the 1,560 requests), then the shared scorer
python scripts/midillm/eval_protocol.py control --adapter <adapter> --segments $V --table eval_sets/tag_control --out <run>/tag_control
python scripts/eval/tag_control.py score --out <run>/tag_control
python scripts/eval/tag_control.py analyze --out <run>/tag_control
# reference match: 150 windows, full tags and no tags, class F1 with scripts/eval/evaluate.py
python scripts/midillm/eval_protocol.py quality --adapter <adapter> --segments $V --windows eval_sets/reference_match_val150.json --out <run>/reference_match
```

The outputs behind Table 3 are in `../../results/main_comparison/midillm_diffusion/`; the comparison tables are
made with `scripts/eval/compare_tag_control.py` and `scripts/eval/compare_quality.py`.

`scripts/midillm/eval_recut.py` scores MIDI-LLM on a subset of the re-cut validation windows in the same way as masked
diffusion. Library code: `src/drumgen/midillm/`, `src/drumgen/ar/`.
