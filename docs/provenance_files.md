# File provenance

Where every file taken from another repository or working folder came from. The development repositories are private;
the source repository (main = data pipeline, MIDI-LLM and masked diffusion; AMT = AMT systems and parser) and commit are
listed for each file. `local` = a working folder outside those repositories.

| File in this repository | Source repository | Ref (commit) |
|---|---|---|
| `scripts/amt/README.md` | AMT repository | origin/main (9dc815e) |
| `notebooks/amt_clamp_colab.ipynb` | AMT repository | origin/main (9dc815e) |
| `configs/amt/amt_clamp.yaml` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/clamp3_std.npz` | AMT repository | origin/main (9dc815e) |
| `scripts/amt/eval_clamp.py` | AMT repository | origin/main (9dc815e) |
| `scripts/amt/make_clamp_demo.py` | AMT repository | origin/main (9dc815e) |
| `scripts/amt/paired_control.py` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/clamp.py` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/train_clamp.py`, `scripts/amt/train_clamp.py` | AMT repository | origin/main (9dc815e) |
| `scripts/amt/README.md`, `scripts/parser/README.md` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/backbone.py` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/cfg_sampling.py` | AMT repository | origin/main (9dc815e) |
| `configs/amt/amt_tag.yaml` | AMT repository | origin/main (9dc815e) |
| `configs/amt/amt_tag_earlier.yaml` | AMT repository | origin/main (9dc815e) |
| `configs/amt/amt_tag_recut.yaml` | AMT repository | origin/main (9dc815e) |
| `scripts/data/audit_recut.py` | AMT repository | origin/main (9dc815e) |
| `scripts/data/build_v2tags.py` | AMT repository | origin/main (9dc815e) |
| `scripts/data/check_v2tags.py` | AMT repository | origin/main (9dc815e) |
| `scripts/data/clean_windows.py` | AMT repository | origin/main (9dc815e) |
| `scripts/data/recut_eval_windows.py` | AMT repository | origin/main (9dc815e) |
| `scripts/data/val_window_ids.py` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/delta_nll.py`, `scripts/amt/delta_nll.py` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/eval/tag_control.py`, `src/drumgen/amt/tag_control.py`, `scripts/eval/tag_control.py`, `scripts/amt/eval_tag_control.py` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control/ceiling.txt` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control/freeze_info.json` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control/requests.jsonl` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control/windows.json` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control_oracle/freeze_info.json` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control_oracle/requests.jsonl` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control_oracle/windows.json` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/text_route.py`, `scripts/parser/eval_text_route.py` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control_text/freeze_info.json` | AMT repository | origin/main (9dc815e) |
| `results/parser/parse_report.txt` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control_text/requests.jsonl` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control_text/windows.json` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/cymbal_names.py`, `scripts/parser/eval_cymbal_names.py` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control_text_cymbals/requests.jsonl` | AMT repository | origin/main (9dc815e) |
| `eval_sets/tag_control_text_cymbals/windows.json` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/eval_quality.py`, `scripts/amt/eval_quality.py` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/generate.py`, `src/drumgen/data/requests.py`, `scripts/amt/generate.py` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/parser.py`, `scripts/parser/parse_text.py` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/tag_tokens.py`, `src/drumgen/data/tags.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/amt_common.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_10_early_stopping.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_11_recut.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_1_no_prefix_is_the_repo.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_2_dropout_parity.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_3_safety.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_4_training_mechanics.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_5_tag_tokens.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_6_cfg.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_7_stop.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_8_text.py` | AMT repository | origin/main (9dc815e) |
| `tests/amt/test_9_eval_text.py` | AMT repository | origin/main (9dc815e) |
| `eval_sets/text_requests/eval_requests.json` | AMT repository | origin/main (9dc815e) |
| `eval_sets/text_requests/eval_requests_cymbals_en_parsed_p6.jsonl` | AMT repository | origin/main (9dc815e) |
| `eval_sets/text_requests/eval_requests_dev.json` | AMT repository | origin/main (9dc815e) |
| `eval_sets/text_requests/eval_requests_parsed_p6.jsonl` | AMT repository | origin/main (9dc815e) |
| `results/parser/eval_requests_report_p5.txt` | AMT repository | origin/main (9dc815e) |
| `results/parser/eval_requests_report_p6.txt` | AMT repository | origin/main (9dc815e) |
| `eval_sets/text_requests/parser_check_sentences.csv` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/train.py`, `scripts/amt/train.py` | AMT repository | origin/main (9dc815e) |
| `configs/diffusion/masked_v0.yaml` | main repository | feat/masked-diffusion (e3e2ce9) |
| `configs/diffusion/masked_v0_real.yaml` | main repository | feat/masked-diffusion (e3e2ce9) |
| `configs/diffusion/masked_v1_cont.yaml` | main repository | feat/masked-diffusion (e3e2ce9) |
| `configs/midillm/gigamidi20k_4bar_recut_1gpu.yaml` | main repository | feat/drum-labels (9a8fee4) |
| `docs/data_card.md` | local | - |
| `docs/data_format.md` | main repository | feat/drum-labels (9a8fee4) |
| `docs/drum_labels.md` | main repository | feat/drum-labels (9a8fee4) |
| `docs/grid_format.md` | main repository | feat/masked-diffusion (e3e2ce9) |
| `docs/masked_diffusion.md` | main repository | feat/masked-diffusion (e3e2ce9) |
| `docs/model_cards/masked_diffusion.md` | local | - |
| `docs/model_cards/midillm.md` | local | - |
| `analysis/amt_tag_rerun_stats.py` | local | - |
| `analysis/paired_stats.py` | local | - |
| `configs/data/amt_baseline_inputs.json` | main repository | main (cd05958) |
| `results/amt_clamp/README.md` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/amt_clamp_control_loop.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/amt_clamp_control_splice.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/amt_clamp_quality_no_tags.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/amt_clamp_quality_tags_vs_none.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/amt_clamp_quality_with_tags.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/amt_tag_control_loop.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/amt_tag_control_splice.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/amt_tag_quality_no_tags.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/amt_tag_quality_tags_vs_none.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/amt_tag_quality_with_tags.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/control_amt_clamp_minus_amt_tag_paired.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/eval/quality_amt_clamp_minus_amt_tag.txt` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/slakh_pilot/clamp3_intensity_summary.json` | AMT repository | origin/main (9dc815e) |
| `results/amt_clamp/slakh_pilot/clamp3std_intensity_summary.json` | AMT repository | origin/main (9dc815e) |
| `results/earlier_cut_data/data_check_summary.json` | AMT repository | origin/main (9dc815e) |
| `results/earlier_cut_data/data_train20k_summary.json` | AMT repository | origin/main (9dc815e) |
| `results/earlier_cut_data/data_val300_summary.json` | AMT repository | origin/main (9dc815e) |
| `eval_sets/reference_match_val150.json` | AMT repository | origin/main (9dc815e) |
| `results/main_comparison/amt_tag/stopfix_report.txt` | AMT repository | origin/main (9dc815e) |
| `results/main_comparison/amt_tag/control_loop_report.txt` | AMT repository | origin/main (9dc815e) |
| `results/main_comparison/amt_tag/control_splice_report.txt` | AMT repository | origin/main (9dc815e) |
| `results/main_comparison/amt_tag/quality_metrics.txt` | AMT repository | origin/main (9dc815e) |
| `results/main_comparison/amt_tag/quality_full_vs_no_tags.txt` | AMT repository | origin/main (9dc815e) |
| `results/main_comparison/midillm_diffusion/README.md` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/tag_control_midillm_run_info.json` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/tag_control_diffusion_report_g1.0.json` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/tag_control_summary.json` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/tag_control_tables.txt` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/reference_match_midillm_compare_full_vs_no_tags.txt` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/reference_match_midillm_run_summary.json` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/reference_match_diffusion_compare_full_vs_no_tags.txt` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/reference_match_diffusion_window_beat_compare_full_vs_no_tags.txt` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/reference_match_summary.json` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/reference_match_tables.txt` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/midillm_loop_report.txt` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/midillm_splice_report.txt` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/midillm_diffusion/uniform_check.txt` | main repository | evaluation branch (ab72741) |
| `results/main_comparison/paired_stats/stats_output.txt` | local | - |
| `results/parser/parser_cymbal_names.txt` | AMT repository | origin/main (9dc815e) |
| `results/parser/parser_route_oracle_splice_report.txt` | AMT repository | origin/main (9dc815e) |
| `results/parser/parser_route_summary.txt` | AMT repository | origin/main (9dc815e) |
| `results/parser/parser_route_text_splice_report.txt` | AMT repository | origin/main (9dc815e) |
| `results/per_window/amt_tag_rerun` | local | - |
| `results/per_window/shared_protocol` | local | - |
| `src/drumgen/data/build.py`, `scripts/data/build_dataset.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/data/fetch_gigamidi.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/data/recut_build.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/data/recut_eval.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/data/recut_filter_ar.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/data/recut_repack.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/data/recut_subset.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/diffusion/control_eval.py` | main repository | evaluation branch (ab72741) |
| `src/drumgen/diffusion/evaluation.py`, `scripts/diffusion/eval.py` | main repository | evaluation branch (ab72741) |
| `scripts/diffusion/eval_subset.py` | main repository | evaluation branch (ab72741) |
| `scripts/diffusion/fit_bias.py` | main repository | evaluation branch (ab72741) |
| `scripts/diffusion/pair_stats.py` | main repository | evaluation branch (ab72741) |
| `scripts/diffusion/sample.py` | main repository | evaluation branch (ab72741) |
| `scripts/diffusion/split_val.py` | main repository | evaluation branch (ab72741) |
| `src/drumgen/diffusion/train.py`, `scripts/diffusion/train.py` | main repository | evaluation branch (ab72741) |
| `scripts/diffusion/val_loss.py` | main repository | evaluation branch (ab72741) |
| `src/drumgen/eval/analyze_controls.py`, `scripts/eval/analyze_controls.py` | main repository | evaluation branch (ab72741) |
| `scripts/midillm/eval_recut.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/eval/compare_runs.py`, `scripts/eval/compare_runs.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `src/drumgen/eval/control_eval.py`, `scripts/eval/control_eval.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/midillm/eval_protocol.py`, `scripts/midillm/eval_protocol.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/eval/evaluate.py`, `scripts/eval/evaluate.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/midillm/generate.py`, `scripts/midillm/generate.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/midillm/render_demo.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/midillm/train.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/tools/render_audio.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/__init__.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/ar/backbone.py`, `src/drumgen/midillm/backbone.py`, `src/drumgen/amt/backbone.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/__init__.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/barlines.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/controls.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/dataset.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/drum_kit.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/drum_labels.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/drum_map.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/generic.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/grid.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/label_eval.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/midi_io.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/prompt.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/recut.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/segment.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/sequence.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/data/slakh.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/diffusion/__init__.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `src/drumgen/diffusion/data.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `src/drumgen/diffusion/decoded.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `src/drumgen/diffusion/eval_split.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `src/drumgen/diffusion/export.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `src/drumgen/diffusion/loss.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `src/drumgen/diffusion/model.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `src/drumgen/diffusion/sample.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `src/drumgen/eval/metrics.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/ar/sampling.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/ar/train.py` | main repository | feat/drum-labels (9a8fee4) |
| `src/drumgen/ar/vocab.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/_masked_util.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `tests/conftest.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_backbone.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_controls.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_data_pipeline.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_drum_kit.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_drum_labels.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_drum_map.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_eval_protocol.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_midillm_protocol.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_generic.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_label_eval.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_lazy_segments.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_masked_data.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `tests/test_masked_decoded.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `tests/test_masked_export.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `tests/test_masked_model.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `tests/test_masked_sample.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `tests/test_masked_scripts.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `tests/test_masked_v1.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `tests/test_masked_v2.py` | main repository | feat/masked-diffusion (e3e2ce9) |
| `tests/test_metrics_sampling.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_recut.py` | main repository | feat/drum-labels (9a8fee4) |
| `tests/test_train_config.py` | main repository | feat/drum-labels (9a8fee4) |
| `scripts/diffusion/tag_sweep.py` | main repository | evaluation branch (ab72741) |
| `scripts/diffusion/train_remask.py` | main repository | evaluation branch (ab72741) |
| `configs/amt/amt_baseline.yaml` | main repository | feat/masked-diffusion (e3e2ce9) |
| `scripts/amt/listen_song.py` | AMT repository | origin/main (9dc815e) |
| `src/drumgen/amt/generate_batched.py`, `scripts/amt/generate_batched.py` | local | - |
| `src/drumgen/eval/compare_tag_control.py`, `src/drumgen/eval/compare_quality.py` and their scripts | main repository | evaluation branch (ab72741) |
| `src/drumgen/diffusion/uniform_shard.py`, `src/drumgen/diffusion/quality.py` and their scripts | main repository | evaluation branch (ab72741) |

## Written for this repository

READMEs, `docs/model_cards/amt_*.md` (from the release pages), `scripts/download_checkpoints.py`,
`src/drumgen/paths.py`, the song lists in `configs/data/splits/`, `tests/test_fetch_gigamidi.py`, the `__init__.py` files of `ar/`, `amt/`, `eval/` and `midillm/`, and the thin command-line
scripts in `scripts/` whose code is in `src/drumgen/`.

## Original files not carried over

- Shell launchers of the server and Colab runs: machine-specific paths; the commands are in the script READMEs.
- A watcher that merged the output of two parallel MIDI-LLM generation processes: one process gives the same result.
- A token-identity check of the batched sampler against the unbatched one: its result is in `results/README.md`.
- A sanity check of the uniform-frame shard against the re-cut grid: its output is `uniform_check.txt` in
  `results/main_comparison/midillm_diffusion/`.
- A script that prepared listening demos: no reported number depends on it.
- The run log of the shared-protocol evaluation: machine paths and working notes; the settings are in
  `results/main_comparison/midillm_diffusion/`.
- `requirements.txt`: the dependencies are in `pyproject.toml`.
- The downloader of the team's private data releases: the data are rebuilt from GigaMIDI (`data/README.md`).

## Changes of layout and names

The code is one package (`drumgen`) with thin command-line scripts; the autoregressive, AMT and masked diffusion code
of the original repositories are its subpackages. Names of code, configurations, result files and fields were changed to
the names used in the report (results were renamed by a fixed name map; no number changed). The environment variables
for the repository root and data folder are `DRUMGEN_ROOT` and `DRUMGEN_DATA`.
