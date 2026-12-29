# Results behind the report

Every number in the report's results traces to a file here. [`amt_clamp/README.md`](amt_clamp/README.md) summarises
the AMT-CLaMP run.

## Table 3 and §5.1: main comparison (150 reference-match windows, 60 tag-control windows)

| Number in the report | File |
|---|---|
| AMT-Tag class F1 .474 (no tags) / .587 (full), gain +.113 [+.081, +.144] | `main_comparison/amt_tag/quality_metrics.txt`, `main_comparison/amt_tag/quality_full_vs_no_tags.txt` |
| AMT-Tag mean hit rate 54.3 % | `main_comparison/amt_tag/control_splice_report.txt` (mean of the seven per-tag splice hit rates; the file lists them, not their mean) |
| MIDI-LLM class F1 .342 / .502, gain +.160; masked diffusion .401 / .529, gain +.128 | `main_comparison/midillm_diffusion/reference_match_tables.txt`, `reference_match_summary.json` |
| MIDI-LLM mean hit rate 57.1 %, masked diffusion 61.7 %; per-tag rates (timekeeper 61.4 / 76.9 %, crashes 72.2 / 60.0 %) | `main_comparison/midillm_diffusion/tag_control_tables.txt`, `tag_control_summary.json` |
| Diffusion − MIDI-LLM mean hit rate +4.7 [+1.0, +8.4]; after correcting for requests the original drums already satisfy, +4.5 [−1.3, +10.4] | `main_comparison/midillm_diffusion/tag_control_tables.txt` (`mean7` rows), `main_comparison/paired_stats/stats_output.txt` |
| No two gains differ significantly (MIDI-LLM − diffusion +.032 [−.009, +.071]) | `main_comparison/paired_stats/stats_output.txt` |
| AMT-Tag re-run: class F1 .590 / .468, mean hit rate 54.1 %, density 35.7 %; AMT-Tag − MIDI-LLM / − diffusion: F1 full +.087 / +.060, no tags +.125 / +.067, mean hit rate −3.0 / −7.7 points | `main_comparison/amt_tag_rerun/stats_output.txt` (method below) |
| AMT-Tag per-tag hit rates (timekeeper 59.2 %, fills 64.2 %, crashes 70.6 %, density 42.3 %) | `main_comparison/amt_tag/control_splice_report.txt` |

Per-window outputs that these tables and the paired tests are computed from:

- `per_window/shared_protocol/`: the frozen windows and requests; MIDI-LLM (`tag_control_midillm/`,
  `reference_match_midillm/`) and masked diffusion (`tag_control_diffusion/`, `reference_match_diffusion/`).
  `scripts/eval/compare_tag_control.py` and `compare_quality.py` rebuild the two comparison tables from them (the
  `diffusion_beat-window` rows of the class F1 table come from a variant whose per-window metrics are not stored).
- `per_window/amt_tag_rerun/`: the AMT-Tag re-run (`tag_control_splice/<tag>/rows.jsonl`,
  `reference_match/{full_tags,no_tags}/metrics.json`).

### The AMT-Tag re-run

The per-window outputs of the original AMT-Tag run were not stored, so AMT-Tag was re-run to obtain paired tests against
the other two systems: same checkpoint, frozen requests, seeds and scorers, with the batched sampler
(`scripts/amt/generate_batched.py`) on a T4. Against the unbatched sampler on the same GPU, 17 of 24 outputs at batch 24
and 13 of 34 at batch 128 were token-identical; the remaining differences are presumed to come from bf16 batched
arithmetic and were not checked logit by logit. Result: class F1 .590 with tags and .468 without (original run .587 /
.474), mean hit rate 54.1 % (original 54.3 %). Every tag is within .033 of the original run except density (35.7 % vs.
42.3 %, outside the re-run's CI); the cause was not found.

## Table 4 and §5.2: AMT-CLaMP vs. the earlier AMT-Tag

| Number in the report | File |
|---|---|
| Per-tag hit rates and paired differences (mean of 7: .502 vs. .505, +.003 [−.026, +.033]) | per tag: `amt_clamp/eval/amt_tag_control_splice.txt`, `amt_clamp/eval/amt_clamp_control_splice.txt`; differences: `amt_clamp/eval/control_amt_clamp_minus_amt_tag_paired.txt`; the two means: `amt_clamp/README.md` |
| Class F1 .576 vs. .582, +.006 [−.022, +.033] | `amt_clamp/README.md` (absolute values), `amt_clamp/eval/quality_amt_clamp_minus_amt_tag.txt` (difference) |
| Class F1 drop without any field: .136 [.103, .170] and .127 [.088, .164] | `amt_clamp/eval/amt_tag_quality_tags_vs_none.txt`, `amt_clamp/eval/amt_clamp_quality_tags_vs_none.txt` |
| Slakh pilot: Spearman ρ of requested vs. generated intensity 0.09 (raw CLaMP 3) → 0.61 (standardised) | `amt_clamp/slakh_pilot/clamp3_intensity_summary.json`, `amt_clamp/slakh_pilot/clamp3std_intensity_summary.json` |
| Earlier cut: 468,207 training windows from 21,629 songs | `earlier_cut_data/data_train20k_summary.json` |

## §5.3: AMT-Tag with a parser

| Number in the report | File |
|---|---|
| 104 sentences: requested tag set correctly for 83, wrong value 15, not set 6 | `parser/parse_report.txt` |
| Hit rate .549 (correct tag) → .474 (parser), −.076 [−.097, −.055] | `parser/parser_route_summary.txt` (857/1560 → 739/1560) |
| With English cymbal names: −.051 [−.066, −.036] | `parser/parser_cymbal_names.txt`, `parser/parser_route_summary.txt` |

Other files in `parser/`: `parser_route_oracle_splice_report.txt` and `parser_route_text_splice_report.txt` (per-tag
reports of the two runs), and `eval_requests_report_p5.txt` / `eval_requests_report_p6.txt` (parse reports of the test
set with parser prompt versions p5 and p6).

## Other

- `main_comparison/amt_tag/stopfix_report.txt`: the stopping-rule fix (stop at the first onset within half a sixteenth
  note of the window end), measured on the first AMT-Tag run.
- `../eval_sets/reference_match_val150.json` and `../eval_sets/tag_control/`: the frozen evaluation windows and requests.
- Data counts of the re-cut windows (report §4.1): `../docs/data_card.md`.
- Training settings (report Table 2): `../configs/`, `../configs/amt/amt_tag_recut.yaml`, `../docs/model_cards/`.
