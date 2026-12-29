# Parser: free-form requests for AMT-Tag (report §3.4, §5.3)

`Qwen/Qwen3-4B-Instruct-2507` reads one English or Chinese sentence and returns the eight drum tags. A tag that the
sentence does not mention stays empty (NA); tempo, meter and genre come from the song. AMT-Tag is not retrained. This is the
parser route. Code: `src/drumgen/parser.py` (the parser),
`src/drumgen/amt/text_route.py` and `cymbal_names.py` (its evaluation).

The model is read from the local Hugging Face cache only; download it once:

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-4B-Instruct-2507', revision='cdbee75f17c01a7cc42f958dc650907174af0554')"
```

```bash
python scripts/parser/parse_text.py "Ride cymbal in 8th notes, with a fill at the end"
# score the parser against a sheet of sentences with expected answers
python scripts/parser/parse_text.py --check eval_sets/text_requests/parser_check_sentences.csv
```

## Tag control with every request written as a sentence

The test sentences (4 per requested value, 104 in total) and the two request tables are frozen in `../../eval_sets/`:
`tag_control_text/` (the parsed requests) and `tag_control_oracle/` (what a perfect parser would ask for). Generation
reads the frozen tables, so the parser is not needed for it.

```bash
python scripts/amt/eval_tag_control.py generate --adapter <adapter> --table eval_sets/tag_control_text --out <run>/tag_control_text
python scripts/parser/eval_text_route.py seed --text-out <run>/tag_control_text --oracle-out <run>/tag_control_oracle
python scripts/amt/eval_tag_control.py generate --adapter <adapter> --table eval_sets/tag_control_oracle --out <run>/tag_control_oracle
for t in text oracle; do for s in score analyze; do
  python scripts/eval/tag_control.py $s --table eval_sets/tag_control_$t --out <run>/tag_control_$t
done; done
# --amt-tag-out is the ordinary tag-control run of the same adapter (../amt/README.md)
python scripts/parser/eval_text_route.py compare --amt-tag-out <run>/tag_control --text-out <run>/tag_control_text \
  --oracle-out <run>/tag_control_oracle --summary <run>/parser_route_summary.txt
```

`eval_cymbal_names.py` repeats the comparison with the formal Chinese cymbal names of four test sentences replaced by
the English ones; its `--help` lists the steps. The saved reports are in `../../results/parser/`.
