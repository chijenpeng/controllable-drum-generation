"""Test 1: without the prefix the pipeline equals the untagged AMT baseline. With it: same music and labels, prefix and
flag IGNORE, music at position 13.

"The baseline path" is SegmentDataset with the AugmentConfig that build_datasets makes from
configs/amt/amt_baseline.yaml (backbone amt, no prompt). "The AMT-Tag path" is the same SegmentDataset with backbone
amt-tag and PrefixTokenizer, with the AugmentConfig made from configs/amt/amt_tag.yaml. Both use the same RNG per item,
in training mode (instrument dropout, prompt dropout) and in eval mode.
"""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import dataclasses
import unittest

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import tag_tokens as tt
from drumgen.data.prompt import format_prompt
from drumgen.data.sequence import IGNORE_INDEX, build_midi_tokens
from drumgen.ar.vocab import ANTICIPATE

K = tt.N_PREFIX


class NoPrefix(amt_backbone.PrefixTokenizer):
    """The prefix switched off: the prompt is still parsed (and checked), but no id is emitted."""

    def __call__(self, text, add_special_tokens=True):
        super().__call__(text, add_special_tokens)
        return {"input_ids": []}


class NoPrefixIsTheRepo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.segs = C.val_segments()
        cls.baseline, cls.amt_tag = C.baseline_aug(), C.amt_tag_aug()
        cls.body = [
            len(
                build_midi_tokens(
                    s.drums, [t for i in sorted(s.controls) for t in s.controls[i]], s.end_ticks, "anticipate"
                )
            )
            for s in cls.segs
        ]

    def test_config_is_the_baseline_with_listed_changes(self):
        baseline = C.baseline_config().to_dict()
        ours = C.amt_tag_config().to_dict()
        ours["model_name"] = baseline["model_name"]  # prepare_config pins the repo id to its local snapshot
        differ = {k for k in baseline if baseline[k] != ours[k]}
        self.assertEqual(
            differ,
            {
                "backbone",
                "prompt_style",
                "data_dir",
                "eval_data_dirs",
                "max_midi_tokens",
                "learning_rate",
                "output_dir",
            },
        )
        self.assertEqual(
            (
                ours["backbone"],
                ours["prompt_style"],
                ours["max_midi_tokens"],
                ours["max_length"],
                ours["learning_rate"],
            ),
            ("amt-tag", "structured", 1012, 1024, 3e-4),
        )
        self.assertTrue(C.amt_tag_config().model_name.endswith("93b6eb7e09bad33be6cb2ebd50ce5279cbfde7f6"))
        self.assertEqual(
            dataclasses.replace(self.amt_tag, backbone="amt", prompt_style="task_only", max_midi_tokens=1024),
            self.baseline,
        )

    def test_prefix_off_is_bit_identical_to_the_baseline(self):
        n = 0
        for train in (True, False):
            # AMT-Tag with the baseline's cap 1024 (= baseline up to backbone and prompt), then as configured (cap 1012)
            for aug in (dataclasses.replace(self.amt_tag, max_midi_tokens=self.baseline.max_midi_tokens), self.amt_tag):
                repo = C.Seeded(self.segs, None, self.baseline, train=train)
                ours = C.Seeded(self.segs, NoPrefix(), aug, train=train)
                for i in range(len(self.segs)):
                    self.assertEqual(ours[i], repo[i], (train, aug, i))  # input_ids and labels, bit for bit
                    n += 1
        over = sum(b > self.amt_tag.max_midi_tokens for b in self.body)
        self.assertEqual(over, 0)  # so the cap of 1012 truncates no val window and the second case is exact too
        C.note(
            f"test 1 (prefix off): {n:,} items identical to the untagged AMT baseline path "
            f"({len(self.segs):,} windows x train/eval x cap 1024/1012); flag+music max {max(self.body)}, "
            f"> 1012: {over}"
        )

    def test_prefix_on(self):
        n = 0
        for train in (True, False):
            ours = C.Seeded(self.segs, amt_backbone.PrefixTokenizer(), self.amt_tag, train=train)
            repo = C.Seeded(self.segs, None, self.baseline, train=train)
            for i, seg in enumerate(self.segs):
                x, r = ours[i], repo[i]
                ids, lab = x["input_ids"], x["labels"]
                self.assertEqual(ids[K:], r["input_ids"])  # music ids identical
                self.assertEqual(lab[K:], r["labels"])  # labels identical
                self.assertEqual(ids[K], ANTICIPATE)  # flag at 12, music from 13
                self.assertGreater(len(ids), K + 1)
                self.assertTrue(all(v == IGNORE_INDEX for v in lab[: K + 1]))  # prefix and flag: IGNORE
                self.assertLessEqual(len(ids), 1024)
                self.assertEqual(ids[0], tt.START_ID)
                self.assertTrue(set(ids[:K]) <= set(tt.PREFIX_IDS))
                if not train:  # eval (checkpoint selection) reads the full prompt: every known field is given
                    self.assertEqual(ids[:K], C.ref_prefix(seg.bpm, seg.time_signature, seg.tags))
                n += 1
        C.note(
            f"test 1 (prefix on): {n:,} items: music ids/labels = repo, prefix+flag IGNORE, music at 13, "
            f"length <= 1024; eval prefix = full fields"
        )

    def test_eval_set_is_the_first_1000_val_windows(self):
        from drumgen.ar.train import build_datasets

        data = str(C.dev_data_dir())
        train_ds, eval_ds = build_datasets(
            C.amt_tag_config(data_dir=data, eval_data_dirs=[data]), amt_backbone.PrefixTokenizer()
        )
        self.assertFalse(eval_ds.train)
        self.assertEqual(len(eval_ds), 1000)
        got = [(s.song_id, s.start) for s in (eval_ds.segments[i] for i in range(1000))]
        self.assertEqual(got, [(s.song_id, s.start) for s in self.segs[:1000]])
        seg = eval_ds.segments[0]
        classes = [seg.instr_classes.get(i, "Unknown") for i in sorted(seg.controls)]
        self.assertEqual(
            eval_ds[0]["input_ids"][:K],
            tt.prompt_to_ids(
                format_prompt(tempo=seg.bpm, time_signature=seg.time_signature, instruments=classes, tags=seg.tags)
            ),
        )


if __name__ == "__main__":
    unittest.main()
