"""Test 11: configs/amt/amt_tag_recut.yaml, the AMT-Tag training on the re-cut data (CPU; b and c need
$DRUMGEN_DATA/recut_v0, by default data/recut_v0, with amt_tag_eval/ cut by scripts/data/recut_eval_windows.py).

a  amt_tag_recut.yaml = amt_tag_earlier.yaml except the data keys (data_dir, eval_data_dirs, train_split, eval_split),
   num_train_epochs (3 -> 1) and output_dir: the same three changes as configs/midillm/gigamidi20k_4bar_recut_1gpu.yaml
   makes for the MIDI-LLM retrain.
b  amt_tag_eval/validation_align06.jsonl holds exactly the 1,000 validation_align06 rows that limit_eval 1000 picks in
   "spread" mode (LazySegments.spread: rows (2i+1)*n//2000), in order, so head(1000) evaluates the same windows.
c  build_datasets with this config (data paths set to $DRUMGEN_DATA/recut_v0, as the README's --set does): 362,695 train
   and 1,000 eval windows; sampled items (training dropout on) start with the 12 prefix ids and the ANTICIPATE flag,
   carry no loss there, have no prefix id after them, and fit in 1,024 tokens.
"""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import dataclasses
import json
import os
import unittest

import numpy as np
import yaml

from drumgen.ar.train import TrainConfig
from drumgen.paths import CONFIGS, DATA_DIR, REPO_ROOT

CONV_YAML = CONFIGS / "amt" / "amt_tag_earlier.yaml"
RECUT_YAML = CONFIGS / "amt" / "amt_tag_recut.yaml"
RECUT = DATA_DIR / "recut_v0"  # DRUMGEN_DATA, default data/
VAL = RECUT / "val" / "validation_align06.jsonl"
EVAL = RECUT / "amt_tag_eval" / "validation_align06.jsonl"
HAVE_DATA = (RECUT / "train" / "train_align06.jsonl").is_file() and VAL.is_file() and EVAL.is_file()


class Recut(unittest.TestCase):
    def test_a_config(self):
        conv = yaml.safe_load(CONV_YAML.read_text(encoding="ascii"))  # ascii: configs are read with the locale encoding
        recut = yaml.safe_load(RECUT_YAML.read_text(encoding="ascii"))
        diff = {k for k in set(conv) | set(recut) if conv.get(k) != recut.get(k)}
        self.assertEqual(
            diff, {"data_dir", "eval_data_dirs", "train_split", "eval_split", "num_train_epochs", "output_dir"}
        )
        self.assertEqual(
            [
                recut[k]
                for k in (
                    "num_train_epochs",
                    "max_steps",
                    "early_stopping_patience",
                    "limit_eval",
                    "train_split",
                    "eval_split",
                    "output_dir",
                )
            ],
            [1, -1, 6, 1000, "train_align06", "validation_align06", "runs/amt_tag"],
        )
        self.assertEqual(TrainConfig.from_yaml(RECUT_YAML).early_stopping_patience, 6)
        C.note(
            f"test 11a: amt_tag_recut.yaml = amt_tag_earlier.yaml except {sorted(diff)}; "
            f"learning rate {recut['learning_rate']}"
        )

    @unittest.skipUnless(HAVE_DATA, "re-cut data not in $DRUMGEN_DATA/recut_v0")
    def test_b_eval_windows_are_the_branch_spread(self):
        full = VAL.read_bytes().splitlines(keepends=True)
        sub = EVAL.read_bytes().splitlines(keepends=True)
        n, total = 1000, len(full)
        rows = (2 * np.arange(n) + 1) * total // (2 * n)
        self.assertEqual(total, 4548)
        self.assertEqual(sub, [full[i] for i in rows])
        songs = {json.loads(line)["song_id"] for line in sub}
        C.note(
            f"test 11b: amt_tag_eval = rows (2i+1)*{total}//2000 of validation_align06: {len(sub)} windows, "
            f"{len(songs)} songs"
        )

    @unittest.skipUnless(HAVE_DATA, "re-cut data not in $DRUMGEN_DATA/recut_v0")
    def test_c_datasets(self):
        from drumgen.ar.train import build_datasets
        from drumgen.ar.vocab import ANTICIPATE
        from drumgen.data.sequence import IGNORE_INDEX

        cwd = os.getcwd()
        os.chdir(REPO_ROOT)  # run from the repository root, as scripts/amt/train.py is
        try:  # the segments open their files on first access: read the items before leaving
            cfg = TrainConfig.from_yaml(RECUT_YAML)  # data paths as the README's --set gives them
            cfg = dataclasses.replace(cfg, data_dir=str(RECUT / "train"), eval_data_dirs=[str(RECUT / "amt_tag_eval")])
            cfg = C.amt_backbone.prepare_config(cfg)
            train_ds, eval_ds = build_datasets(cfg, C.amt_backbone.PrefixTokenizer())
            self.assertEqual((len(train_ds), len(eval_ds)), (362695, 1000))
            prefix = set(C.tt.PREFIX_IDS)
            na = set(C.tt.NA_IDS.values())
            picks = [
                (train_ds, np.random.default_rng(0).choice(len(train_ds), 300, replace=False)),
                (eval_ds, np.arange(0, 1000, 20)),
            ]
            n_items, n_na_all, longest = 0, 0, 0
            for ds, rows in picks:
                for i in rows:
                    item = ds[int(i)]
                    x, y = list(item["input_ids"]), list(item["labels"])
                    self.assertLessEqual(len(x), 1024)
                    self.assertEqual(x[0], C.tt.START_ID)
                    self.assertTrue(all(t in prefix for t in x[:12]), x[:12])
                    self.assertEqual(x[12], ANTICIPATE)  # AMT offset 0
                    self.assertTrue(all(v == IGNORE_INDEX for v in y[:13]))
                    self.assertFalse(any(t in prefix for t in x[13:]))
                    self.assertTrue(any(v != IGNORE_INDEX for v in y[13:]))
                    n_items += 1
                    n_na_all += all(t in na for t in x[1:12])
                    longest = max(longest, len(x))
        finally:
            os.chdir(cwd)
        C.note(
            f"test 11c: build_datasets: {len(train_ds):,} train / {len(eval_ds):,} eval windows; {n_items} items "
            f"checked (prefix + flag, no loss on them, no prefix id later); longest {longest} tokens; "
            f"{n_na_all} all-NA prefixes"
        )


if __name__ == "__main__":
    unittest.main()
