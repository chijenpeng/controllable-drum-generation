# Analysis: confidence intervals and paired tests (report §4.3, §5.1)

Both scripts read only files in this repository (`../results/per_window/`, `../eval_sets/tag_control/`) and reproduce the
saved outputs byte for byte. They need numpy only.

```bash
python analysis/paired_stats.py         > /tmp/a.txt && diff /tmp/a.txt results/main_comparison/paired_stats/stats_output.txt
python analysis/amt_tag_rerun_stats.py  > /tmp/b.txt && diff /tmp/b.txt results/main_comparison/amt_tag_rerun/stats_output.txt
```

| Script | What it computes |
|---|---|
| `paired_stats.py` | MIDI-LLM and masked diffusion: per-tag and mean hit rate on the 60 tag-control windows, class F1 on the 150 reference-match windows, and their paired differences |
| `amt_tag_rerun_stats.py` | the same for the AMT-Tag re-run, plus AMT-Tag − MIDI-LLM and AMT-Tag − diffusion |

Conventions: the mean hit rate is the unweighted mean of the seven per-tag hit rates (groove is not tested); a request
whose window gets no label counts as a miss; 95 % percentile bootstrap over windows (one window per song), 10,000
resamples, `numpy.random.default_rng(0)`, the same resample indices for both members of a paired difference. The
chance-corrected rate (report §5.1) is `(hit - null) / (1 - null)`, where `null` is the share of requests that the
original drums of the window already satisfy (`tag_control_tables.txt` in `../results/main_comparison/midillm_diffusion/`).
