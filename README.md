# Controllable Drum Generation for Multitrack MIDI

Code, configurations, checkpoints (as download links) and result tables for the DeepMIR 2026 final project report
*Controllable Drum Generation for Multitrack MIDI* by Yen-Chung Chen, Hsiao-Tsung Chung, Min Lai and Chi-Jen Peng
(National Taiwan University).

**Built with Llama.** The code is MIT-licensed; the model weights are for non-commercial use only ([License](#license)).

Given the other tracks of a four-bar 4/4 excerpt and any subset of eight drum tags (timekeeper, subdivision, feel,
groove, intensity, density, fills, crashes), each system generates the drum track.

| System | Report | Instructions | Checkpoint |
|---|---|---|---|
| **MIDI-LLM**: LoRA on `slseanwu/MIDI-LLM_Llama-3.2-1B`, tags as a JSON prompt | §3.2 | [`scripts/midillm/`](scripts/midillm/README.md), `src/drumgen/midillm/`, `configs/midillm/` | `midillm` (step 11,000) |
| **Masked diffusion** on a 192 × 22 drum grid, trained from scratch | §3.3 | [`scripts/diffusion/`](scripts/diffusion/README.md), `src/drumgen/diffusion/`, `configs/diffusion/` | `masked_diffusion` (`model.pt` + `logit_bias.json`) |
| **AMT-Tag**: LoRA on AMT `music-medium-800k`, tags as a 12-slot token prefix | §3.4 | [`scripts/amt/`](scripts/amt/README.md), `src/drumgen/amt/`, `configs/amt/` | `amt_tag` (step 11,000) |
| **AMT-CLaMP**: the drum tags as a CLaMP 3 sentence embedding | §3.4, §5.2 | [`scripts/amt/`](scripts/amt/README.md), `src/drumgen/amt/`, `configs/amt/amt_clamp.yaml` | `amt_clamp` (step 9,000) |
| **AMT-Tag + parser** (Qwen3-4B-Instruct) for free-form requests | §3.4, §5.3 | [`scripts/parser/`](scripts/parser/README.md), `src/drumgen/parser.py` | uses AMT-Tag |

## Results (report Table 3)

150 reference-match windows (class-matched onset F1) and 60 tag-control windows × 26 requested values (hit rate,
mean over seven tags). Every number traces to a file in [`results/`](results/README.md).

| Model | Class F1, no tags | Class F1, full tags | Gain | Mean hit rate |
|---|---|---|---|---|
| AMT-Tag | **.474** | **.587** | +.113 | 54.3 % |
| MIDI-LLM | .342 | .502 | **+.160** | 57.1 % |
| Masked diffusion | .401 | .529 | +.128 | **61.7 %** |

AMT-Tag matches the reference best (paired differences in class F1 all significant); masked diffusion follows single-tag
requests best (significant against AMT-Tag; against MIDI-LLM only before the chance correction). See report §5.

## Repository layout

```
src/drumgen/           the Python package
  data/                data pipeline and bar-aligned re-cut, drum tag labeller, 88-token drum kit, dataset builders
  ar/                  shared autoregressive core: vocabulary, backbone registry, sampler, trainer
  midillm/             MIDI-LLM
  amt/                 AMT-Tag and AMT-CLaMP
  diffusion/           masked diffusion
  parser.py            text request -> drum tags
  eval/                class-matched onset F1, tag control, control analysis, paired comparison
scripts/               command-line entry points
  data/                GigaMIDI fetch, re-cut, window builds and checks
  midillm/             MIDI-LLM training, generation, demos, evaluation      (README)
  amt/                 AMT-Tag and AMT-CLaMP                                 (README)
  parser/              the parser and its evaluation                         (README)
  diffusion/           masked-diffusion training, sampling, evaluation       (README)
  eval/                scorers shared by all systems
  tools/               audio rendering
  download_checkpoints.py
configs/               data/ (pinned inputs and song lists), midillm/, amt/, diffusion/
eval_sets/             frozen evaluation windows, requests and sentences     (README)
notebooks/             the AMT-CLaMP Colab notebook
tests/                 CPU tests (amt/ holds the AMT and parser tests)
analysis/              confidence intervals and paired tests, reproducible from results/per_window   (README)
results/               the tables behind the report, and per-window outputs                          (README)
checkpoints/           checksums and download instructions; weights are not in git                   (README)
data/                  how to rebuild the data from GigaMIDI; data are not in git                    (README)
docs/                  tag rules, data and grid formats, data card, model cards, file provenance
```

A few names in frozen inputs and data files differ from the ones above:

| Name | Where | Meaning |
|---|---|---|
| `r0` | `gen_id` suffix in the frozen request tables | the request with the window's own tags (full tags) |
| `AR` | names and fields of the data files (`ar_line`, "AR jsonl") | autoregressive (MIDI-LLM) token windows |
| `gateb` | keys in `results/earlier_cut_data/*.json` | the untagged baseline data |

## Installation

Python 3.10 or newer, and git (one dependency, `anticipation`, is installed from GitHub).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                  # choose the build for your platform (CUDA or CPU) first
pip install -e ".[dev]"            # extras: data (GigaMIDI streaming), clamp (AMT-CLaMP), synth (audio)
pytest -q                          # CPU; tests that need data or model weights are skipped
```

Run every command from the repository root. Paths default to this checkout (`data/`, `configs/`, `eval_sets/`);
`DRUMGEN_ROOT` and `DRUMGEN_DATA` override the repository root and the data folder. `requirements-tested.txt` lists the
exact versions the tests passed with (Python 3.12, torch 2.14.1, transformers 4.57.6, peft 0.21.2). The floors in
`pyproject.toml` are real requirements: `peft>=0.15` (the adapters use `trainable_token_indices`),
`transformers>=4.56` (the `dtype` argument of `from_pretrained`) and `torch>=2.6` (below it, transformers refuses to
load the optimizer state, so training cannot be resumed).

## Data and checkpoints

Checkpoints are assets of the `checkpoints-v1` release of this repository:

```bash
python scripts/download_checkpoints.py                   # into checkpoints/<name>/, sha256-checked
```

While the repository is private, use `gh release download` and `--from-dir`
([`checkpoints/README.md`](checkpoints/README.md), which also says which checkpoint each result uses).

The data are not redistributed. They are rebuilt from [GigaMIDI](https://huggingface.co/datasets/Metacreation/GigaMIDI)
(gated: accept its terms on Hugging Face): [`data/README.md`](data/README.md) fetches the listed songs, re-cuts them
(362,695 train, 4,548 validation and 9,915 test windows) and checks the result by sha256.

## Reproducing the report

| Report | Command (details in the linked READMEs) |
|---|---|
| §4.1 data | `scripts/data/fetch_gigamidi.py --md5-list ...`, `recut_build.py`, `recut_filter_ar.py`, `recut_repack.py` (`data/README.md`) |
| Table 2, MIDI-LLM | `python scripts/midillm/train.py --config configs/midillm/gigamidi20k_4bar_recut_1gpu.yaml` |
| Table 2, masked diffusion | `python scripts/diffusion/train.py --config configs/diffusion/masked_v0_real.yaml`, then four continuation blocks (`scripts/diffusion/README.md`) |
| Table 2, AMT-Tag | `python scripts/amt/train.py --config configs/amt/amt_tag_recut.yaml` |
| Table 3, AMT-Tag | `scripts/amt/generate_batched.py` (or `eval_quality.py` + `eval_tag_control.py generate`), then `scripts/eval/tag_control.py score/analyze` (`scripts/amt/README.md`) |
| Table 3, MIDI-LLM | `python scripts/midillm/eval_protocol.py control\|quality ...` and the shared scorers (`scripts/midillm/README.md`) |
| Table 3, masked diffusion | `scripts/diffusion/build_uniform_shard.py`, `control_eval.py generate/score`, `quality_generate.py`, `quality_score.py` (`scripts/diffusion/README.md`) |
| Table 3, comparison tables | `python scripts/eval/compare_tag_control.py --out <dir>`, `python scripts/eval/compare_quality.py --out <dir>` (from `results/per_window/`) |
| §5.1 paired tests | `python analysis/paired_stats.py`, `python analysis/amt_tag_rerun_stats.py` |
| Table 4, AMT-CLaMP | `scripts/amt/train_clamp.py`, `scripts/amt/eval_clamp.py` |
| §5.3 parser | `scripts/parser/eval_text_route.py` (`scripts/parser/README.md`) |

Each model was trained on one consumer GPU (RTX 5070 Ti or RTX 4070 SUPER): MIDI-LLM 23.6 h, AMT-Tag 10.6 h,
masked diffusion about 4.5 h.

For the autoregressive models, the prompt-field dropout during training draws from an unseeded per-example RNG
(`src/drumgen/data/dataset.py`), so retraining reproduces the training procedure but not a bit-identical run;
evaluation-time prompts are seeded.

## Provenance

The code was assembled from the team's development repositories into one package (`drumgen`) with thin command-line
scripts, scripts grouped by stage, one data layout (`data/`), a `limit_eval_mode` option so the AMT runs select
checkpoints on the same windows as originally (`scripts/amt/README.md`), and names in code, configurations and saved
outputs changed to the names used in the report. [`docs/provenance_files.md`](docs/provenance_files.md) lists the source
of every file.

## Authors

- Yen-Chung Chen: drum tag labeller, AMT-Tag, the shared tag-control evaluation, the parser.
- Hsiao-Tsung Chung: AMT-CLaMP, the Slakh pilot.
- Min Lai: MIDI-LLM experiments.
- Chi-Jen Peng (team lead): data pipeline and re-cut, drum kit vocabulary, MIDI-LLM, masked diffusion.

## License

| What | License |
|---|---|
| Code in this repository | MIT ([`LICENSE`](LICENSE)) |
| Model weights (all checkpoints) | **not MIT**: non-commercial use only, because they were trained on GigaMIDI (CC BY-NC 4.0; its access terms limit use to non-commercial research or education) |
| MIDI-LLM adapter, released as **Llama-MIDI-LLM-Drums** | additionally the [Llama 3.2 Community License](https://www.llama.com/llama3_2/license/) and the [Acceptable Use Policy](https://www.llama.com/llama3_2/use-policy); **Built with Llama** |
| Data rebuilt from GigaMIDI | CC BY-NC 4.0; do not redistribute |

The MIDI-LLM archive contains the license copy and `NOTICE`. Llama 3.2 is licensed under the Llama 3.2 Community
License, Copyright © Meta Platforms, Inc. All Rights Reserved.

## Acknowledgements and third-party components

| Component | Used for | License | Reference |
|---|---|---|---|
| [GigaMIDI](https://huggingface.co/datasets/Metacreation/GigaMIDI) | training and evaluation data | CC BY-NC 4.0, gated | Lee et al., TISMIR 2025, [doi:10.5334/tismir.203](https://doi.org/10.5334/tismir.203) |
| [Anticipatory Music Transformer](https://huggingface.co/stanford-crfm/music-medium-800k) (`music-medium-800k`) | base model of AMT-Tag and AMT-CLaMP | Apache-2.0 | Thickstun et al., TMLR, [arXiv:2306.08620](https://arxiv.org/abs/2306.08620) |
| [`anticipation`](https://github.com/jthickstun/anticipation) library | event vocabulary and anticipation format | Apache-2.0 | same paper |
| [MIDI-LLM](https://huggingface.co/slseanwu/MIDI-LLM_Llama-3.2-1B) | base model of MIDI-LLM | Llama 3.2 Community License | Wu et al., [arXiv:2511.03942](https://arxiv.org/abs/2511.03942) |
| [Llama 3.2](https://www.llama.com/llama3_2/license/) | underlying language model of MIDI-LLM | Llama 3.2 Community License | Meta; [arXiv:2407.21783](https://arxiv.org/abs/2407.21783) |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | the request parser (downloaded by the user) | Apache-2.0 | Qwen Team, [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) |
| [CLaMP 3](https://github.com/sanderwood/clamp3) | text encoder of AMT-CLaMP (cloned and downloaded by the user) | code: MIT. Its weights come from Hugging Face; their license was not verified here: follow the weights' own license | Wu et al., ACL 2025 Findings, [arXiv:2502.10362](https://arxiv.org/abs/2502.10362) |

## Citation

See [`CITATION.cff`](CITATION.cff).
