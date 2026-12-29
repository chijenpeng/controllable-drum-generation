# AMT-CLaMP vs. the earlier AMT-Tag (report Table 4, §5.2)

Two ways of giving AMT the eight drum tags, under one setup: one learned id per tag value (AMT-Tag, `amt_tag_earlier`,
best step 4,000, eval loss 0.419) or a projection of the CLaMP 3 vector of a sentence describing the tags (AMT-CLaMP,
best step 9,000, eval loss 0.414). Model, data, dropout, schedule, stopping rule, evaluation windows, requests, seeds
and scorers are identical. One training run each; the
per-tag comparisons are not corrected for multiple testing. The sentences are built from the tags with a fixed
template; free-form sentences were not tested.

Tag control (60 windows; hit rate not corrected for chance; 95 % CI of the paired difference):

| Tag | AMT-Tag | AMT-CLaMP | Difference |
|---|---|---|---|
| crashes | .639 | .533 | −.106 [−.183, −.022] |
| subdivision | .417 | .500 | +.083 [+.017, +.156] |
| timekeeper | .544 | .606 | +.061 [+.000, +.122] |
| intensity | .657 | .610 | −.047 [−.107, +.013] |
| fills | .633 | .600 | −.033 [−.133, +.075] |
| feel | .325 | .367 | +.042 [−.017, +.108] |
| density | .297 | .317 | +.020 [−.043, +.083] |
| mean of 7 | .502 | .505 | +.003 [−.026, +.033] |

Class F1 on the 150 reference-match windows: .576 (AMT-Tag) vs. .582 (AMT-CLaMP), +.006 [−.022, +.033].

| Files | Contents |
|---|---|
| `eval/*_control_splice.txt`, `*_control_loop.txt` | tag-control reports, one per scorer, with chance-corrected rates |
| `eval/*_quality_*.txt` | class F1 and related metrics with and without tags |
| `eval/control_amt_clamp_minus_amt_tag_paired.txt`, `quality_amt_clamp_minus_amt_tag.txt` | paired differences |
| `slakh_pilot/` | an earlier pilot on Slakh: intensity control with raw and with standardised CLaMP 3 vectors |

The accompaniments come from GigaMIDI (CC BY-NC 4.0).
