# Frozen evaluation inputs

Model-independent inputs that the evaluation code reads. They were fixed before the runs they are used for; nothing
here is a model output. Line numbers ("index") refer to the validation file of the earlier cut,
`data/processed/gigamidi22k_4bar_v2tags/validation.jsonl`.

| Path | Contents | Made by | Read by |
|---|---|---|---|
| `reference_match_val150.json` | the 150 reference-match windows (class F1) | `scripts/amt/eval_quality.py` (one window per song) | `scripts/midillm/eval_protocol.py quality --windows` |
| `tag_control/windows.json`, `requests.jsonl` | 60 windows and 1,250 requests covering 26 tag values per window | `scripts/eval/tag_control.py freeze` | the generation steps of all systems; `tag_control.py score` / `analyze` |
| `tag_control/freeze_info.json` | selection rule, sampling settings and checksums of the freeze | same | record |
| `tag_control/ceiling.txt` | how often the scorers read the right tag off real drums | `scripts/eval/tag_control.py ceiling` | record |
| `tag_control_text/` | the same windows, each request written as a sentence and parsed | `scripts/parser/eval_text_route.py freeze` | `eval_tag_control.py generate --table`, `eval_text_route.py` |
| `tag_control_oracle/` | what a perfect parser would request | same | same |
| `tag_control_text_cymbals/` | the requests that change when four sentences name cymbals in English | `scripts/parser/eval_cymbal_names.py table` | `eval_tag_control.py --table` |
| `text_requests/eval_requests.json` | 104 test sentences (English and Chinese), never used to tune the parser prompt | written by a separate author who did not see the prompt | `eval_text_route.py`, `eval_cymbal_names.py` |
| `text_requests/eval_requests_dev.json` | 104 development sentences | same | `eval_text_route.py parse --sentences` |
| `text_requests/*_parsed_p6.jsonl` | cached parser answers (prompt version p6) | `eval_text_route.py parse`, `eval_cymbal_names.py table` | `eval_text_route.py freeze`, `eval_cymbal_names.py` |
| `text_requests/parser_check_sentences.csv` | 20 Chinese sentences with expected tags | written by hand | `scripts/parser/parse_text.py --check` |

The `freeze_info.json` files record the selection rule, sampling settings and sha256 checksums of each freeze. The request,
window and sentence files are unchanged since the freeze; the wording of the rule text was edited afterwards.
`drum_labels_sha256` is the labeller file used at the time of the freeze. The one in this repository has the same rules;
it differs in comments, type conversions of its outputs and the added `CONTROL_KEYS` constant.
