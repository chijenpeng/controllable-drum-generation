"""Test 2: dropout parity. SegmentDataset, same RNG, MIDI-LLM-style JSON vs ours: a slot is NA exactly
where the JSON lacks its key. Also: parsing format_prompt output round-trips every valid value."""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import dataclasses
import json
import unittest
from collections import Counter

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import tag_tokens as tt
from drumgen.data.prompt import SYSTEM_PREFIX, format_prompt
from drumgen.ar.vocab import LLAMA_VOCAB_SIZE

K = tt.N_PREFIX


class Recorder:
    """MIDI-LLM's tokenizer stand-in: keeps the prompt string, returns one fake text id."""

    def __call__(self, text, add_special_tokens=True):
        self.last = text
        return {"input_ids": [128_000]}


class RecordingPrefix(amt_backbone.PrefixTokenizer):
    def __call__(self, text, add_special_tokens=True):
        out = super().__call__(text, add_special_tokens)
        self.last, self.last_ids = text, out["input_ids"]
        return out


def expected_value(slot: str, obj: dict):
    """The slot's value read off the JSON with the reference rules (None when the key is missing)."""
    if slot not in obj:
        return None
    if slot == "tempo":
        return C.ref_tempo_bin(obj["tempo"])
    if slot == "time_signature":
        return C.ref_meter(obj["time_signature"])
    return obj[slot]


class DropoutParity(unittest.TestCase):
    def test_na_exactly_where_the_json_lacks_the_key(self):
        segs = C.val_segments()
        aug_amt = C.amt_tag_aug()
        aug_m1 = dataclasses.replace(aug_amt, backbone="midi-llm")  # MIDI-LLM: the same dropout settings, text prompt
        c, kept, avail = Counter(), Counter(), Counter()
        for rng_base in (0, 10_000_019):  # two draws per window
            rec, ours = Recorder(), RecordingPrefix()
            ds_m = C.Seeded(segs, rec, aug_m1, train=True, rng_base=rng_base)
            ds_a = C.Seeded(segs, ours, aug_amt, train=True, rng_base=rng_base)
            for i, seg in enumerate(segs):
                m, a = ds_m[i], ds_a[i]
                c["draws"] += 1
                c["same_json"] += rec.last == ours.last
                obj = json.loads(rec.last[len(SYSTEM_PREFIX) :])
                ids = a["input_ids"][:K]
                c["prefix_from_this_json"] += ids == ours.last_ids
                for pos, slot in enumerate(tt.SLOTS[1:], 1):
                    na = ids[pos] == tt.NA_IDS[slot]
                    c["slots"] += 1
                    c["na_iff_missing"] += na == (slot not in obj)
                    c["value_ok"] += tt.ID_TO_SLOT[ids[pos]] == (slot, expected_value(slot, obj))
                c["same_music"] += [t - LLAMA_VOCAB_SIZE for t in m["input_ids"][1:]] == a["input_ids"][K:] and [
                    v if v < 0 else v - LLAMA_VOCAB_SIZE for v in m["labels"][1:]
                ] == a["labels"][K:]
                task_only = set(obj) == {"task"}
                c["task_only"] += task_only
                if not task_only:
                    for k in ("tempo", "time_signature", *seg.tags):
                        avail[k] += 1
                        kept[k] += k in obj
        n = c["draws"]
        self.assertGreaterEqual(n, 5000)
        for key in ("same_json", "prefix_from_this_json", "same_music"):
            self.assertEqual(c[key], n, key)
        self.assertEqual(c["na_iff_missing"], c["slots"])
        self.assertEqual(c["value_ok"], c["slots"])
        C.note(
            f"test 2: {n:,} draws, {c['slots']:,} slots: same JSON {c['same_json'] / n:.0%}, "
            f"NA iff key missing {c['na_iff_missing'] / c['slots']:.0%}, value = JSON value "
            f"{c['value_ok'] / c['slots']:.0%}, same music as MIDI-LLM {c['same_music'] / n:.0%}; "
            f"task-only {c['task_only'] / n:.1%}; kept when not task-only: "
            + ", ".join(f"{k} {kept[k] / avail[k]:.1%}" for k in ("tempo", "time_signature", "genre", *tt.TAGS))
        )

    def test_format_prompt_round_trips_every_contract_value(self):
        n = 0
        for key, values in {**tt.TAG_VALUES, "genre": tt.KNOWN_GENRES}.items():
            for value in values:
                prompt = format_prompt(
                    tempo=101.4, time_signature="4/4", instruments=["Bass", "Piano"], tags={key: value}
                )
                got = tt.parse_prompt(prompt)
                self.assertEqual(got[key], value)
                self.assertIs(type(got[key]), type(value))
                self.assertEqual(tt.ids_to_values(tt.prompt_to_ids(prompt))[key], value)
                n += 1
        for bpm in [b + f for b in range(0, 400) for f in (0.0, 0.5, 0.7)]:
            self.assertEqual(tt.parse_prompt(format_prompt(tempo=bpm))["tempo"], C.ref_tempo_bin(round(bpm)), bpm)
        for ts in ("4/4", "2/4", "3/4", "1/4", "1/8", "6/8", "12/8", "9/8", "6/4", "5/4", "2/2", "7/8"):
            self.assertEqual(tt.parse_prompt(format_prompt(time_signature=ts))["time_signature"], C.ref_meter(ts))
        full = {k: v[-1] for k, v in tt.TAG_VALUES.items()} | {"genre": "hip hop"}
        prompt = format_prompt(tempo=245.2, time_signature="12/8", instruments=["Guitar"], tags=full)
        self.assertEqual(tt.prompt_to_ids(prompt), C.ref_prefix(245.2, "12/8", full))
        self.assertEqual(n, 31 + 16)
        C.note(f"test 2: {n} contract values + 1,200 tempi + 12 meters round-trip through format_prompt")


if __name__ == "__main__":
    unittest.main()
