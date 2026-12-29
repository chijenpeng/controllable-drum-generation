"""Test 5: unit tests for tag_tokens (bins at their edges, meter classes, every value <-> id, NA)."""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import ast
import json
import unittest

from drumgen.amt import tag_tokens as tt
from drumgen.data.prompt import SYSTEM_PREFIX, format_prompt
from drumgen.paths import REPO_ROOT


def repo_known_genres() -> set:
    """KNOWN_GENRES of drumgen/data/build.py, read with ast (the module is not imported)."""
    tree = ast.parse((REPO_ROOT / "src" / "drumgen" / "data" / "build.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "KNOWN_GENRES" for t in node.targets):
            return set(ast.literal_eval(node.value))
    raise AssertionError("KNOWN_GENRES not found")


class TagTokens(unittest.TestCase):
    def test_tempo_bins_at_their_edges(self):
        edges = {
            -5: "<70",
            0: "<70",
            69: "<70",
            70: "70-79",
            79: "70-79",
            80: "80-89",
            189: "180-189",
            190: "190-199",
            199: "190-199",
            200: "200-239",
            239: "200-239",
            240: "240-279",
            279: "240-279",
            280: ">=280",
            999: ">=280",
        }
        for bpm, label in edges.items():
            self.assertEqual(tt.tempo_bin(bpm), label, bpm)
        for bpm in range(0, 400):
            self.assertEqual(tt.tempo_bin(bpm), C.ref_tempo_bin(bpm), bpm)
        self.assertEqual({tt.tempo_bin(b) for b in range(0, 400)}, set(tt.TEMPO_BINS))
        # the bin is that of the JSON integer round(bpm) (Python rounds half to even), not of the raw bpm
        for bpm, label in (
            (69.5, "70-79"),
            (69.49, "<70"),
            (70.5, "70-79"),
            (118.5, "110-119"),
            (119.5, "120-129"),
            (189.5, "190-199"),
            (199.5, "200-239"),
            (239.5, "240-279"),
            (279.4, "240-279"),
            (279.5, ">=280"),
        ):
            self.assertEqual(tt.parse_prompt(format_prompt(tempo=bpm))["tempo"], label, bpm)
        for bad in (120.0, "120", True, None):
            with self.assertRaises(TypeError):
                tt.tempo_bin(bad)

    def test_meter_classes(self):
        cases = {
            "4/4": "4/4",
            "2/4": "2/4",
            "3/4": "3/4",
            "1/4": "1/4|1/8",
            "1/8": "1/4|1/8",
            "6/8": "compound",
            "12/8": "compound",
            "9/8": "compound",
            "6/4": "compound",
            "5/4": "other",
            "2/2": "other",
            "7/8": "other",
            "8/16": "other",
            "3/8": "other",
            "4/2": "other",
        }
        for ts, cls in cases.items():
            self.assertEqual(tt.meter_class(ts), cls, ts)
            self.assertEqual(tt.parse_prompt(format_prompt(time_signature=ts))["time_signature"], cls, ts)
        self.assertEqual(set(cases.values()), set(tt.METER_CLASSES))
        with self.assertRaises(TypeError):
            tt.meter_class(None)

    def test_every_value_maps_to_its_id_and_back(self):
        self.assertEqual(sorted(tt.PREFIX_IDS), list(range(54897, 54939)) + list(range(54985, 55025)))
        seen = [tt.START_ID]
        for slot, ids in tt.SLOT_IDS.items():
            for value, i in ids.items():
                self.assertEqual(tt.ID_TO_SLOT[i], (slot, value))
                seen.append(i)
        self.assertEqual(sorted(seen), sorted(tt.PREFIX_IDS))  # 82 distinct ids, nothing else
        tag_block = {tt.START_ID} | {i for k in tt.TAGS for i in tt.SLOT_IDS[k].values()}
        self.assertEqual(tag_block, set(range(54985, 55025)))  # control-side drums 88..127: start, 8 NA, 31
        info = {i for k in ("tempo", "time_signature", "genre") for i in tt.SLOT_IDS[k].values()}
        self.assertEqual(info, set(range(54897, 54939)))  # control-side drums 0..41: 18 + 7 + 17
        self.assertEqual([len(tt.SLOT_IDS[k]) for k in ("tempo", "time_signature", "genre")], [18, 7, 17])
        self.assertEqual(sum(len(v) for v in tt.TAG_VALUES.values()), 31)
        self.assertEqual(set(tt.KNOWN_GENRES), repo_known_genres())
        self.assertEqual(list(tt.KNOWN_GENRES), sorted(tt.KNOWN_GENRES))
        n = 0
        for slot in tt.SLOTS[1:]:
            for value in [v for v in tt.SLOT_IDS[slot] if v is not None]:
                ids = tt.prefix_ids({slot: value})
                self.assertEqual(ids[tt.SLOTS.index(slot)], tt.SLOT_IDS[slot][value])
                self.assertEqual(tt.ids_to_values(ids), {s: value if s == slot else None for s in tt.SLOTS[1:]})
                n += 1
        self.assertEqual(n, 82 - 1 - 11)  # every value id once (start and the 11 NA ids excluded)
        # the slot order is the key order of format_prompt's JSON (task and instruments have no slot)
        tags = {k: v[0] for k, v in tt.TAG_VALUES.items()} | {"genre": "rock"}
        obj = json.loads(
            format_prompt(tempo=120, time_signature="4/4", instruments=["Bass"], tags=tags)[len(SYSTEM_PREFIX) :]
        )
        self.assertEqual(["start"] + [k for k in obj if k not in ("task", "instruments")], list(tt.SLOTS))
        C.note(f"test 5: {n} values <-> ids, 82 ids in 54897..54938 + 54985..55024")

    def test_na(self):
        na = [tt.START_ID] + [tt.NA_IDS[s] for s in tt.SLOTS[1:]]
        self.assertEqual(tt.prompt_to_ids(format_prompt()), na)  # task only
        self.assertEqual(tt.prompt_to_ids(format_prompt(tags={"density": None, "genre": ""})), na)
        self.assertEqual(tt.ids_to_values(na), {s: None for s in tt.SLOTS[1:]})
        self.assertEqual(len(set(tt.NA_IDS.values())), 11)
        # timekeeper "none" is a value, not NA
        ids = tt.prompt_to_ids(format_prompt(tags={"timekeeper": "none"}))
        self.assertNotEqual(ids[11], tt.NA_IDS["timekeeper"])
        self.assertEqual(tt.ids_to_values(ids)["timekeeper"], "none")
        # a missing key is NA in a partial prompt too
        ids = tt.prompt_to_ids(format_prompt(tempo=97, tags={"fills": 3}))
        self.assertEqual(tt.ids_to_values(ids), {s: {"tempo": "90-99", "fills": 3}.get(s) for s in tt.SLOTS[1:]})

    def test_contract_is_enforced(self):
        tt.check_tags({k: v[-1] for k, v in tt.TAG_VALUES.items()} | {"genre": "r&b"})
        for bad in (
            {"density": "3"},
            {"density": 3.0},
            {"density": True},
            {"density": 6},
            {"feel": "double-time"},
            {"genre": "disco"},
            {"section": "chorus"},
            {"_clean": 1},
            {"groove": None},
        ):
            with self.assertRaises(ValueError, msg=bad):
                tt.check_tags(bad)
        for prompt in (
            format_prompt(tags={"section": "chorus"}),
            format_prompt(tags={"density": 6}),
            format_prompt(tags={"task": "edit drums"}),
            '{"task": "generate drums"}',
        ):
            with self.assertRaises(ValueError, msg=prompt):
                tt.prompt_to_ids(prompt)


if __name__ == "__main__":
    unittest.main()
