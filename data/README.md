# Data

Data are not in git and are not redistributed. Everything is rebuilt from
[GigaMIDI](https://huggingface.co/datasets/Metacreation/GigaMIDI), which is **CC BY-NC 4.0** and gated: its access terms
limit use to non-commercial research or education. Do not redistribute the MIDI files or anything derived from them.

The steps are: get access, fetch the listed songs, build, check the sha256. `docs/data_card.md` describes the files.

## 1. Access

Accept the terms on the [dataset page](https://huggingface.co/datasets/Metacreation/GigaMIDI) and log in with a token
(`hf auth login`, or set `HF_TOKEN`). Install the reader with `pip install -e ".[data]"`.

## 2. Fetch the songs

`configs/data/splits/` lists the songs by GigaMIDI md5, one per line, sorted:

| List | Songs | GigaMIDI split | Used for |
|---|---|---|---|
| `train20k.txt` | 22,000 (the name is kept from the first 20,000-song fetch) | train | training, both cuts |
| `val300.txt` | 300 | validation | validation, the report's evaluation windows |
| `test600.txt` | 600 | test | the re-cut test set |
| `test600_strict.txt` | 304 of the 600 | test | songs of the strict test subset |

The lists were checked against dataset revision `5de331cc8c268f5ccc387731239cfc9cd0a6e17f` (every listed id is present
in the parquet file of its split; the `all-instruments-with-drums` files are unchanged since May 2025).

```bash
REV=5de331cc8c268f5ccc387731239cfc9cd0a6e17f
python scripts/data/fetch_gigamidi.py --split train --md5-list configs/data/splits/train20k.txt --revision $REV \
    --out data/raw/gigamidi/train20k
python scripts/data/fetch_gigamidi.py --split validation --md5-list configs/data/splits/val300.txt --revision $REV \
    --out data/raw/gigamidi/val300
python scripts/data/fetch_gigamidi.py --split test --md5-list configs/data/splits/test600.txt --revision $REV \
    --out data/raw/gigamidi/test600
```

Each folder gets `<md5>.mid` and `meta.jsonl`. Use a new folder: `meta.jsonl` is appended to.

## 3a. Re-cut windows (training data of all three systems, report §4.1)

Four-bar windows on true 4/4 bar lines (tempo map and time signatures); songs with a drum-grid alignment score below
0.6 are dropped. The train split needs about 25 GB of free disk.

```bash
R=data/raw/gigamidi; B=data/recut_build; D=data/recut_v0
# name in data/recut_v0, raw folder, split name, shard size of the first pass
for row in "train train20k train 2000" "val val300 validation 2000" "test test600 test 8000"; do
  read -r name raw split shard <<< "$row"
  mkdir -p $D/$name
  python scripts/data/recut_build.py --root $R/$raw --split $split --meta-jsonl $R/$raw/meta.jsonl \
      --out $B/$name --shard-size $shard --shifts 0.5
  python scripts/data/recut_filter_ar.py --ar $B/$name/$split.jsonl --songs-recut $B/$name/songs_recut.jsonl \
      --min-align 0.6 --out $D/$name/${split}_align06.jsonl
  python scripts/data/recut_repack.py --src $B/$name/grid_centred --dst $D/grid_centred_mmap/$name --split $split \
      --songs-recut $B/$name/songs_recut.jsonl --min-align 0.6
done
```

Then the fixed subsets and splits:

```bash
D=data/recut_v0
python scripts/diffusion/split_val.py --data-dir $D/grid_centred_mmap/val --out $D/val/val_song_split.json
python scripts/data/recut_subset.py --ar-jsonl $D/val/validation_align06.jsonl --grid-dir $D/grid_centred_mmap/val \
    --out $D/val/eval_subset_1000.json
python scripts/data/recut_subset.py --ar-jsonl $D/test/test_align06.jsonl --grid-dir $D/grid_centred_mmap/test \
    --song-ids configs/data/splits/test600_strict.txt --out $D/test/eval_subset_1000.json
python scripts/data/recut_eval_windows.py $D          # the 1,000 windows AMT-Tag evaluates on during training
```

Layout, which every config in this repository expects:

```
data/recut_v0/{train,val,test}/*_align06.jsonl   token windows (MIDI-LLM, AMT-Tag)
data/recut_v0/grid_centred_mmap/{train,val,test} drum grids (masked diffusion)
data/recut_v0/val/val_song_split.json            tune / held-out validation songs (masked diffusion)
data/raw/gigamidi/{train20k,val300,test600}/     raw MIDI and metadata
```

### Check

| File (under `data/recut_v0/`) | Windows | sha256 |
|---|---|---|
| `train/train_align06.jsonl` | 362,695 | `d3bab3343b5e52305af0810906c06bbd5600b830f2101ba465a08c6c5b47d7fc` |
| `val/validation_align06.jsonl` | 4,548 | `1d6a41288e6f4f45e881838082d0c0355be5558133349835b9953cbbb9032488` |
| `test/test_align06.jsonl` | 9,915 | `280aeec64e097e86f8656e1f5a9c35af2a335c9807ff545d38be413dea4066d6` |
| `amt_tag_eval/validation_align06.jsonl` | 1,000 | `846c41a191e9b9a9e94c831ee3c9e173726526b35f3df01640666a1ccc33f679` |
| `grid_centred_mmap/val/validation_0000.npz` | 4,548 | `d5ec5d4e0dba59a6280cfe585c61d0db583366173fca702c2700d6ca8c1ac0ad` |
| `grid_centred_mmap/val/validation_0000.jsonl` | | `647f829d2404cf6d9f8e42bbc1f8e86b88644202ae756fe449d9af21beaf7d85` |
| `grid_centred_mmap/test/test_0000.npz` | 9,915 | `bf07ab8acb814290b19bc9b2ac4db423c031e4f8bddeee133651f39180b44589` |
| `grid_centred_mmap/test/test_0000.jsonl` | | `c66a59c3cc9724e37775585c208cfe5bd52457772c2f85f33bfd74b622156003` |

The validation and test files were rebuilt with these scripts and match byte for byte.

## 3b. Earlier cut and evaluation windows (report §4.3, AMT-CLaMP §5.2)

The 150 reference-match windows and the 60 tag-control windows come from the validation split of an earlier cut (first
tempo and meter of each song, any meter). The frozen window lists are in the repository:
`eval_sets/tag_control/windows.json` (60 windows; the frozen requests are in `requests.jsonl`) and
`eval_sets/reference_match_val150.json` (150 windows). To rebuild the windows themselves:

```bash
python scripts/data/build_v2tags.py --raw data/raw/gigamidi --out data/processed --splits val300
python scripts/data/check_v2tags.py --data data/processed --files validation.jsonl
```

Without `--splits val300` it also builds the earlier training cut (468,207 windows, 21,629 songs) used by the earlier
AMT-Tag and AMT-CLaMP.

| File (under `data/processed/gigamidi22k_4bar_v2tags/`) | Windows | sha256 |
|---|---|---|
| `validation.jsonl` | 6,395 | `12b5190478fa7000331f293799702a45b71481920e8ffbfc61dfac8304848c7c` |
| `train.jsonl` | 468,207 | `415f6a091f6c888ecd8b218d5e81b2249efb9fc17f48d15f4f8c0d7e6fdd435b` |

The same values are in `configs/data/amt_baseline_inputs.json` (`v2tags_sha256`), which the two scripts compare with.
The untagged intermediate (`gigamidi22k_4bar_untagged/`) does not match the sha256 recorded there: it was recorded with
an earlier labeller, and only the `tags` field differs.

## A new sample of GigaMIDI

Without `--md5-list`, `fetch_gigamidi.py` streams a split and keeps the first `--n` songs that pass its filters:
`python scripts/data/fetch_gigamidi.py --out data/raw/gigamidi/my_train --n 2000`.
