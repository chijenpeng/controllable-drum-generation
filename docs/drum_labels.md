# drum_labels

The drum control tags of the MIDI-LLM drum accompanist (`src/drumgen/data/drum_labels.py`). They replace the
tags that `controls.py` gave the training segments before. `scripts/data/build_dataset.py` uses them (`--controls`, `--source midi-dir`); `data/label_eval.py` labels generated drums with the same rules.

Each song's labels are computed once, on its real bars, and then cut into windows. pretty_midi's downbeats follow
tempo and meter changes, so the bars stay right even when the song changes. A file is read the way the
tokenizer reads it (all tracks merged, every drum note-on kept), so the labels describe the same drum hits as the
tokens.

| File | |
|---|---|
| `src/drumgen/data/drum_labels.py` | The rules. It needs `numpy`, `pretty_midi` and `mido`, which the package already installs. |
| `src/drumgen/data/label_eval.py` | Labels a window of generated (or reference) kit drum events on the real beat grid. |
| `tests/test_drum_labels.py`, `tests/test_label_eval.py` | Hand-made checks that need no data. |

## Usage

```python
from drumgen.data import drum_labels as dl

sl = dl.song_labels(dl.load_song("song.mid"))  # once per song, about 0.4 s
tags = dl.window_labels_at(sl, seg.start, seg.end)  # one window, given in seconds
```

`scripts/data/build_dataset.py` calls these two lines per song and leaves the None values out of `seg.tags`. Keep that: the
eval scripts treat every key in `seg.tags` as a requested control. A file that pretty_midi refuses (3 of the 27,122
GigaMIDI validation files, "MIDI file has a largest tick of ..., it is likely corrupt") is skipped by the build.

For windows of whole bars, for example cut on the real bar lines with `bar_windows`, use `window_labels`:

```python
for i0, i1 in dl.bar_windows(sl["bars"], max_s=20, hop_s=10):
    t0, t1 = sl["bars"][i0].start, sl["bars"][i1 - 1].end  # cut the tokens here
    tags = dl.window_labels(sl, i0, i1)
```

## Tags

`None` means "leave the field out".

| Tag | Values | Rule |
|---|---|---|
| `groove` | straight, shuffle, swing, triplet | New. One value per song, from where the hi-hat and ride notes sit in the beat. Songs mostly in 6/8, 9/8 or 12/8 are triplet. None when unclear. |
| `fills` | 1–3 | As in `controls.py`: the share of the window's bars with a fill. 1 = none, 2 = up to 15%, 3 = more. What counts as a fill is new: a bar whose end breaks away from the groove. Drum entries, kick variations, A B A B grooves and new grooves are not fills. |
| `density` | 1–5 | New rule, same name: the share of 16th positions with kick, snare or tom. The hi-hat does not count. |
| `intensity` | 1–5 | The `controls.py` rule (mean velocity layer), unchanged. |
| `crashes` | 1–3 | Accent crashes: none / up to one per 4 bars / more (the `controls.py` cut was 0.2 per bar). Crashes that keep time do not count. |
| `timekeeper` | hihat, open_hh, ride, crash, tom, none | The `controls.py` rule, plus crash and tom. |
| `subdivision` | quarter, 8th, 16th | Distinct time-keeper positions per quarter note, whatever the meter (`controls.py` counted per beat of the meter, so 8th notes in 2/2 were 16th). None for shuffle, swing and triplet songs. |
| `feel` | normal, half-time | Accented snare on beats 2 and 4, or on beat 3. Only accents count (at least 80% of the bar's loudest snare), and only 4/4 and 2/2 bars. |

## Notes

- **Every tag except intensity is new.** On 10,066 training segments of 593 GigaMIDI validation songs, the new value equals the old `control_tags` value in: fills 61%, density 35%, subdivision 74%,
  feel 76%, timekeeper 86%, crashes 91%, intensity 99% of the segments. Do not mix data or checkpoints made with the
  old tags and the new ones.
- **What has been checked.** fills: three listening rounds with a drummer, 36 of 37 clear answers. The rules were
  tuned on these clips; round 3 was new to them and got 12 of 15 before the last tuning. groove: 9 of 9 listening
  clips. density, crashes, timekeeper, subdivision and feel: data checks only, no listening.
- **Scoring generated drums.** `scripts/eval/evaluate.py` and `scripts/eval/control_eval.py` label the generated drums with
  these rules (`label_eval.py`, `CONTROL_KEYS` is defined once in `drum_labels.py`, groove included). The window's
  hits go on the source file's real beat grid (`--midi-root`: the folder of the MIDI files, found by `song_id` = file
  stem; without it a constant grid from bpm and time signature is used, with a warning). Only the window's own hits
  exist, so a 20 s window labelled alone does not always get its in-song label. Labelled alone, the reference drums of
  the same segments agree with their training label in: groove 57%, fills 84%, density 93%, subdivision 94%,
  crashes 96%, timekeeper 98%, intensity 98%, feel 98%. These are the ceilings of a tag-match score, so
  `evaluate.py` reports `ceiling_<key>` (the reference drums, labelled the same way) next to `match_<key>`, and a
  realized None counts as a miss. groove needs 8 classified bars, which a window below 96 bpm rarely has (9% get
  a groove).
- `generate.py --control groove=...` and `--prompt-tags controls` accept groove.
- With the builder's segments, a fill counts only when its bar's last beat and its end are inside the window, because
  a fill sits at the end of its bar. Windows that do not start on a bar line (songs that change tempo or meter) get
  `fills` too.
- `fills` is None when no fill was found and the rule cannot judge most bars of the window, as in drum solos or very
  sparse drums: 7% of the builder's segments in the songs above.
- Reading a file with pretty_midi alone goes wrong in some files: it takes tempo and meter only from the first track,
  and it drops a note whose note-off is on the same tick as its note-on. In 2,000 GigaMIDI validation songs that
  changed the drum hits or the bar grid of 6% of the songs, and the labels of 3%. `load_song` merges the tracks
  first, as the tokenizer does; its drum hits equal the drum tokens in all 2,000 songs.
- The kit tables (`SOURCE_TO_ART`, `GMD_SOURCE_TO_ART`) are copies of those in `drum_kit.py`. If that file
  changes, copy them again.
