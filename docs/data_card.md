# Data card: GigaMIDI re-cut ("recut v0": train / validation / test)

> **License.** The source data is [GigaMIDI](https://huggingface.co/datasets/Metacreation/GigaMIDI), **CC BY-NC 4.0**
> and gated on Hugging Face (non-commercial research or education). Everything derived from it (MIDI files, re-cut
> windows, tokens, labels) is for non-commercial use only and must not be redistributed. This repository ships song id
> lists and checksums, no data.

The data set serves **both** the autoregressive models (MIDI-LLM, AMT tokens; "AR" in file and field names) and the
masked-diffusion model (drum grid), with the same windows. "Answers" = the target drum content of every window (AMT drum
tokens for the autoregressive models, the `hit/vel/off` grid for the masked model). "Labels" = the drum tags (`tags`,
produced by `drum_labels`) that condition the models.

## 1. How to obtain it

Accept the GigaMIDI terms on the Hub, fetch the songs listed in `configs/data/splits/`, run the build scripts and compare
the sha256 values: [`data/README.md`](../data/README.md).

## 2. The splits

All three splits come from GigaMIDI `all-instruments-with-drums` (the official train / validation / test parquets;
`scripts/data/fetch_gigamidi.py` reads `all-instruments-with-drums/<split>.parquet`; the test parquet has 30,585 rows). GigaMIDI has no further split, so the three raw sets are the three splits.

| Split | Raw MIDI dir | Songs | Recut windows | After align >= 0.6 filter (**used**) |
|---|---|---|---|---|
| train | `train20k/` (22,000 `.mid`) | 22,000 processed | 389,531 windows / 19,801 songs | **362,695 windows / 17,903 songs** |
| val | `val300/` (300 `.mid`) | 300 | 4,918 windows / 257 songs | **4,548 windows / 229 songs** |
| test | `test600/` (600 `.mid`) | 600 | 10,491 windows / 535 songs | **9,915 windows / 493 songs** |

Eval subsets (use these, they are what the reported numbers use):

| Subset | Size | Definition |
|---|---|---|
| val tune | 115 songs / 2,214 windows | `val/val_song_split.json` (seed 0, split by song); used for tuning |
| val holdout | 114 songs / 2,334 windows | same file; not used for tuning |
| val eval subset | 1,000 windows / 212 songs | `val/eval_subset_1000.json` (490 windows in tune, 510 in holdout) |
| **test strict (headline)** | **1,000 windows / 272 songs** | `test/eval_subset_1000.json`: drawn from the 5,752 windows / 304 songs that remain after removing the 189 flagged songs (below); song ids in `configs/data/splits/test600_strict.txt` (304) |
| test all | 1,000 windows / 387 songs | `test/eval_subset_1000_all.json` (no overlap filter; for reference only) |

Flagged test songs (189 of 493): 167 by known-artist overlap with train/val, 29 with >= 30 % of their windows exactly
matching drum windows of one train song, 5 by artist + title match (a song can carry several flags). The repository ships
the resulting list of the 304 remaining songs; the flagging itself is not a script here.

## 3. How the windows were made (processing)

1. **Fetch** (`fetch_gigamidi.py`): length 30 to 600 s, >= 100 drum notes, >= 200 other notes, parseable;
   md5-excluded: the Slakh originals (the test fetch additionally excluded the md5s of `train20k` and `val300`;
   it logged 24,010 excluded md5s).
2. **Recut on true bar lines** (`scripts/data/recut_build.py`, `src/drumgen/data/recut.py`): tick-based, using the
   file's own tempo map and time signatures. Only windows of exactly **4 consecutive true 4/4 bars** (no meter change
   inside; tempo may change). Other meters are dropped, so the data is 4/4 only. Windows are built for two grid shifts,
   0 and 0.5; the **0.5 ("centred") one is what the masked model trains on**. Content filters per window:
   `max_events` 320, `min_drum_events` 8, `min_control_events` 8.
3. **Quarantine**: songs with a tempo-map or time-signature conflict are quarantined and produce no windows
   (train: 134 tempo_conflict + 7 ts_conflict; val and test: see `*/stats.json`). Songs without drums are skipped
   (`no_drums`: 208 train / 8 test).
4. **Alignment filter**: each song gets `align_score` (fraction of drum onsets within 0.25 step of the 48-per-bar
   grid, `songs_recut.jsonl`); songs with `align_score < 0.6` are dropped from train and eval of both models. The
   files used are filtered (`*_align06.jsonl`; the grid shards are the filtered repack); the unfiltered
   `train.jsonl` etc. are intermediates.
5. **Tags** (`tags`) are computed on the window by `drum_labels` (see section 4).

## 4. File formats

### 4.1 AR jsonl (`*_align06.jsonl`): one window per line

| Field | Type | Meaning |
|---|---|---|
| `song_id` | str | md5 of the source MIDI (same as the `.mid` file name) |
| `split` | str | `train` / `validation` / `test` |
| `start`, `end` | float | window start / end in seconds (4 bars, e.g. 0.0 to 6.4 at 150 bpm) |
| `bpm` | float | window bpm = 16 beats * 60 / duration |
| `time_signature` | str | always `4/4` |
| `drums` | list[int] | the target: flat list of AMT event triplets `(time, dur, note)` of the drum hits, 10 ms ticks, kit vocabulary (22 articulations x 4 velocity layers, see `docs/data_format.md`) |
| `controls` | dict | accompaniment: key = GM program number (string), value = flat AMT triplets of that instrument |
| `instr_classes` | dict | program number (string) -> GM family name (e.g. `{"27": "Guitar", "0": "Piano", "33": "Bass"}`) |
| `tags` | dict | the drum labels (below). A key can be absent: absent = NULL (label undefined for this window) |

Counts: `train_align06.jsonl` 362,695 lines (1.2 GB uncompressed), `validation_align06.jsonl` 4,548, `test_align06.jsonl` 9,915.

**Tags** (`drum_labels.CONTROL_KEYS`): `groove` {straight, shuffle, swing, triplet}, `density` 1..5, `intensity` 1..5,
`fills` 1..3, `crashes` 1..3, `timekeeper` {hihat, open_hh, ride, crash, tom, none}, `subdivision` {8th, 16th,
quarter}, `feel` {normal, half-time}. NULL rate over the whole test split: groove 20.3 %,
density 1.0 %, intensity 0 %, fills 2.5 %, crashes 0 %, timekeeper 1.0 %, subdivision 13.7 %, feel 24.8 %.

### 4.2 Grid shards (`grid_centred_mmap/`): the masked-diffusion data
Spec: `docs/grid_format.md`. The directory used is the **centred** one (`shift = 0.5`).
Each shard is `<split>_NNNN.npz` (uncompressed `np.savez`, memory-mappable) plus `<split>_NNNN.jsonl` (one line per
window, same order). Shards: train 39 files (78 incl. sidecars; ~9.4k windows per shard in the first one), val 1, test 1.
npz keys, verified with `np.load` on `train_0000`, `validation_0000`, `test_0000` (N = windows in the shard):

| key | dtype | shape |
|---|---|---|
| `hit` | uint8 | [N, 192, 22] |
| `vel` | uint8 | [N, 192, 22] (velocity layer 0..3) |
| `off` | int8 | [N, 192, 22] (micro-timing bin 0..7) |
| `acc` | uint8 | [N, 192, 56] (accompaniment features per step) |
| `step_s` | float32 | [N, 193] (song time of each step boundary) |
| `beat_s` | float32 | [N, 4] |

192 steps = 4 bars x 48. **The npz files contain no tags.** Tags live in the sidecar jsonl: `song_id`, `split`,
`bar_index`, `start_s`, `end_s`, `bpm_local`, `bpm_window`, `n_tempo_in_window`, `start_tick`, `ticks_per_beat`,
`shift` (0.5), `n_drum_events_ar`, `n_hits_grid`, `n_collisions`, `ar_line`, `genre` (may be null), `tags`
(a missing key = NULL; the loader maps it to index 0). Window counts: train 362,695, val 4,548, test 9,915 (equal to
the AR files, same order; `ar_line` points into the *unfiltered* AR file and is not an index into `*_align06.jsonl`).

The masked model was trained and evaluated on `grid_centred_mmap` (`configs/diffusion/masked_v0_real.yaml`).

### 4.3 Split metadata

| File | Written by |
|---|---|
| `<build>/songs.jsonl` (per song: bpm, time signature, tempo changes, length, stems), `songs_recut.jsonl` (per-song audit: `align_score`, bars by meter, windows kept), `stats.json` | `recut_build.py` |
| `val/val_song_split.json` (tune / holdout songs) | `scripts/diffusion/split_val.py` |
| `{val,test}/eval_subset_1000.json` | `scripts/data/recut_subset.py` |
| `configs/data/splits/test600_strict.txt` | shipped in the repository |

In the eval subset files, `indices` are row positions in the corresponding `*_align06.jsonl` (= grid order) and
`windows` repeats `(index, song_id, bar_index, start_s)`. They also record the local paths of the inputs.

### 4.4 Raw MIDI

`<dir>/<md5>.mid` + `meta.jsonl` (md5, genre, title, artist, length, drum_notes, other_notes) + `fetch_stats.json`.

## 5. Training and evaluation

**Masked diffusion:** `python scripts/diffusion/train.py --config configs/diffusion/masked_v0_real.yaml`, continuation
blocks and evaluations as in `docs/masked_diffusion.md` ("Train and evaluate").

**MIDI-LLM:** `configs/midillm/gigamidi20k_4bar_recut_1gpu.yaml` (`scripts/midillm/README.md`). The data-related lines
are `data_dir`, `eval_data_dirs`, `train_split: train_align06`, `eval_split: validation_align06`, `limit_eval: 1000`,
`max_length: 2048` and `model_name: slseanwu/MIDI-LLM_Llama-3.2-1B` (split names are jsonl file names without `.jsonl`).

## 6. Known caveats

- **Val is slightly optimistic.** 283 of 4,548 val windows (6.2 %) have an exact drum-token match in train; 12 of 229
  val songs have >= 30 % of their windows matching one train song; val also has same-artist songs as train. Test shows
  the same effect (593 / 9,915 windows, 6.0 %). Use the **strict test subset** (1,000 / 272 songs) for headline numbers.
  Test vs val exact matches: 1 window.
- `test600` = the first 600 rows of GigaMIDI `test.parquet` that pass the fetch filters (not a random sample). Treat `val300` / `train20k` the same way: streamed rows that pass the filters, not a random sample.
- Only 4/4 windows (4 bars) are kept; bars in other meters and songs with tempo / time-signature conflicts are not
  represented (bar counts per meter are in `*/stats.json`). Songs are not weighted equally: each song yields as many
  windows as it has (window counts per song differ).
- `train20k/` holds the 22,000 songs of `configs/data/splits/train20k.txt`. Look up songs by md5.
- Some genre strings in `val300/fetch_stats.json` are malformed list fragments (e.g. `['midi karaoke'`); `genre` is metadata only.
- Tags can be NULL (see NULL rates above); the models train with NULL as an explicit class (index 0).
- `genre` in the grid sidecar is `null` for most windows and is not a model input.
