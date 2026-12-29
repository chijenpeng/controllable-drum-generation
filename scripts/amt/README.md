# AMT systems: AMT-Tag and AMT-CLaMP (report §3.4, §5.2)

Both add LoRA to the Anticipatory Music Transformer `stanford-crfm/music-medium-800k` (revision
`93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6`) and condition it on the drum tags.

- **AMT-Tag** puts a prefix of 12 token ids before the music: start, tempo bin, meter class, genre and one slot for each
  of the eight drum tags, in the key order of the JSON prompt that MIDI-LLM reads. The ids are borrowed from AMT's
  unused drum slots, so the vocabulary does not change. A field that is not given holds its "NA" id. Trainable: LoRA
  (r 32, alpha 64) and 170 embedding rows (88 drum-kit rows and 82 prefix rows). The prefix takes 12 of AMT's 1,024
  positions, so the music part is capped at 1,012 tokens.
- **AMT-CLaMP** is the same model, except that each drum-tag slot holds its NA embedding plus a learned projection of
  the CLaMP 3 text vector of an English sentence describing the given tags.
- The **parser** (AMT-Tag with free-form requests) is described in [`../parser/`](../parser/README.md).

Library code: `src/drumgen/amt/`, on top of the shared `src/drumgen/{data,ar,eval}`. Run every command from the
repository root after `pip install -e .`.

## Configurations and checkpoints

| Model | Config | Data | Checkpoint |
|---|---|---|---|
| AMT-Tag (report Table 3, §5.3) | `configs/amt/amt_tag_recut.yaml` | re-cut windows (`../../data/README.md`) | `checkpoints/amt_tag`, step 11,000 |
| Earlier AMT-Tag (Table 4 only) | `configs/amt/amt_tag_earlier.yaml` | earlier cut, `gigamidi22k_4bar_v2tags` | `checkpoints/amt_tag_earlier`, step 4,000 |
| AMT-CLaMP (Table 4) | `configs/amt/amt_clamp.yaml` | earlier cut | `checkpoints/amt_clamp`, step 9,000 |
| First AMT-Tag run (not in the report) | `configs/amt/amt_tag.yaml` | earlier cut | not released; the evaluation scripts read this file for the shared model settings |
| Text-free AMT baseline | `configs/amt/amt_baseline.yaml` | earlier cut, 20k songs | not released |

AMT-CLaMP also needs the CLaMP 3 text encoder: clone <https://github.com/sanderwood/clamp3>, put its C2 weights (from
the Hugging Face repository `sander-wood/clamp3`, under their own license) into `clamp3/code`, and
`pip install -e ".[clamp]"`.

See `../../checkpoints/README.md` for the download and `../../docs/model_cards/` for the model cards. The AMT base model
is read from the local Hugging Face cache only; download it once:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('stanford-crfm/music-medium-800k', revision='93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6')"
```

## Data

```bash
# earlier cut: the evaluation windows (drop --splits val300 to also build the training split)
# first fetch the listed songs into data/raw/gigamidi/{val300,train20k} (../../data/README.md)
python scripts/data/build_v2tags.py --raw data/raw/gigamidi --out data/processed --splits val300
python scripts/data/check_v2tags.py --data data/processed
# re-cut data (../../data/README.md): cut the 1,000 windows AMT-Tag evaluates on during training
python scripts/data/recut_eval_windows.py data/recut_v0
```

## Training

```bash
python scripts/amt/train.py --config configs/amt/amt_tag_recut.yaml           # one RTX 5070 Ti: 10.6 h
# AMT-CLaMP needs CLaMP 3: git clone https://github.com/sanderwood/clamp3, its C2 weights in clamp3/code,
# and pip install -e ".[clamp]"
python scripts/amt/train_clamp.py --config configs/amt/amt_clamp.yaml --clamp3 <clamp3 clone>/code
```

`--set KEY=VALUE` overrides any config key. [`../../notebooks/amt_clamp_colab.ipynb`](../../notebooks/amt_clamp_colab.ipynb)
is the Colab notebook of the AMT-CLaMP run.

## Generation

```bash
python scripts/amt/generate.py --adapter <adapter> --segments data/processed/gigamidi22k_4bar_v2tags/validation.jsonl \
  --index 100 --set density=5 --out <dir>
# from a sentence, through the parser
python scripts/amt/generate.py --adapter <adapter> --segments <jsonl> --index 100 --text "softer, no crash" --out <dir>
# a whole validation song, to listen to (CPU; needs soundfile, FluidSynth on PATH or DRUMGEN_FLUIDSYNTH, and a GM soundfont in DRUMGEN_SOUNDFONT)
python scripts/amt/listen_song.py --adapter <adapter> --song <md5> --out <dir>
```

`--cfg-scale W` samples with classifier-free guidance against the prompt with every slot NA; adding
`--cfg-drop SLOT` guides against the same request with only that slot NA.

## Evaluation

```bash
# class F1 and tag gain on the 150 reference-match windows
python scripts/amt/eval_quality.py --adapter <adapter> --out <run>/reference_match --skip-nll
# the likelihood check (delta-NLL) is run separately in float32
python scripts/amt/delta_nll.py --adapter <adapter> --windows <run>/reference_match/windows.json --out <run>/delta_nll --dtype float32
# tag control on the 60 frozen windows (eval_sets/tag_control)
python scripts/amt/eval_tag_control.py generate --adapter <adapter> --out <run>/tag_control
python scripts/eval/tag_control.py score --out <run>/tag_control
python scripts/eval/tag_control.py analyze --out <run>/tag_control
# AMT-CLaMP: the same programs on its adapter (environment: CLAMP3 = clamp3/code, VEC_CACHE optional)
export CLAMP3=<clamp3 clone>/code     # CLaMP 3 code with its C2 weights (see Training)
python scripts/amt/eval_clamp.py tag_control generate --adapter checkpoints/amt_clamp --out <out>
python scripts/amt/eval_clamp.py quality --adapter checkpoints/amt_clamp --out <out> --skip-nll
```

`scripts/amt/paired_control.py` computes AMT-CLaMP minus AMT-Tag per window (run it inside a folder holding
`ctl_amt_tag/analysis` and `ctl_amt_clamp/analysis`); `scripts/amt/make_clamp_demo.py` renders paired audio demos from the
tag-control outputs.

Sampling for every evaluation: top-p 0.98, temperature 1, at most 600 drum events and 1,012 body tokens, no end token,
stop at the first onset within half a sixteenth note of the window end.

For the reported AMT-Tag numbers the tag-control and reference-match generations were made with the batched sampler,
which uses the same prompts, seeds, masks and stop rule (token-identical output to the unbatched sampler is not
guaranteed on a GPU):

```bash
python scripts/amt/generate_batched.py --adapter checkpoints/amt_tag --out runs/amt_tag
```

## Tests

`pytest -q` (from the repository root) includes `tests/amt/`. Tests that need data or weights are skipped with the
reason: set `AMT_TAG_VAL` to a validation JSONL of the earlier cut, have the AMT base in the Hugging Face cache, and
set `AMT_TAG_PARSER=1` to load the parser model.
