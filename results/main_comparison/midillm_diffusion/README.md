# MIDI-LLM vs. masked diffusion on the shared protocol

MIDI-LLM (re-cut adapter) and masked diffusion (released checkpoint, balanced sampler K = 8, guidance 1.0, seed 0) on
the same 60 tag-control windows and 150 reference-match windows. Brackets are 95 % bootstrap CIs (10,000 resamples,
seed 0, resampling windows = songs); `*` marks a paired interval that excludes 0. The tables are `tag_control_tables.txt`
and `reference_match_tables.txt`.

## Caveat: diffusion input frame

Diffusion reads each earlier-cut window `[start, end]` as 4 bars of 4/4 (192 equal steps). In the class F1 evaluation, 22 of the 150 windows are not 4/4, so
this is not their true bar structure. The two beat-length variants (`diffusion` = 60/bpm, `diffusion_beat-window` = (end-start)/16)
differ only on those rows and give the same result (onset_f1_class 0.530 vs 0.529 with full tags). Only 89/150 (class F1) and 38/60 (tag control) windows map
to a recut-grid window within 50 ms, where the uniform frame is checked against the recut grid (`uniform_check.txt`: accompaniment cells
equal 99.9% / 99.8% on average).

## Files

| File | Contents |
|---|---|
| `tag_control_tables.txt`, `tag_control_summary.json` | per-tag hit rate and null-corrected score (`scripts/eval/compare_tag_control.py`) |
| `reference_match_tables.txt`, `reference_match_summary.json` | class F1 and related metrics, full tags vs. no tags (`scripts/eval/compare_quality.py`) |
| `midillm_splice_report.txt`, `midillm_loop_report.txt` | `scripts/eval/tag_control.py analyze` reports of MIDI-LLM (the tables use the splice analysis) |
| `tag_control_diffusion_report_g1.0.json` | `scripts/diffusion/control_eval.py score` report of masked diffusion on the 60 windows |
| `tag_control_midillm_run_info.json`, `reference_match_midillm_run_summary.json`, `reference_match_*_compare_full_vs_no_tags.txt` | per-run settings and full vs. no-tag comparisons |
| `uniform_check.txt` | sanity check of the uniform-frame input shard against the re-cut grid |

Not included: generations, rendered audio and MIDI-derived per-window files other than those in `../../per_window/`
(GigaMIDI license).
