"""Test 8: the text parser (drumgen.parser) and --text in scripts/amt/generate.py / listen_song.py, on the CPU.

Without the model: reading answers (spellings, numbers as text, words that are no value, fills 2 -> 3, a value under the
wrong key, subdivision without a time-keeper), JSON taken from untidy answers, --set / --drop over the parsed tags, the
request a parsed text makes on real windows (mentioned tags set, the other drum tags NA, tempo / meter / genre as in the
full prompt), --drop / --text in both scripts' options, and the check-sheet format.
With AMT_TAG_PARSER=1 also the model itself: 3 requests that the parser answers correctly (a smoke test that the model
loads and answers the same way; the acceptance tests are the sentence sets in eval_sets/text_requests/).
"""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from drumgen.amt import generate as g
from drumgen import parser as pt
from drumgen.amt import tag_tokens as tt
from drumgen.paths import REPO_ROOT


class Validate(unittest.TestCase):
    def test_spellings_and_numbers(self):
        tags, notes = pt.validate(
            {
                "timekeeper": "Hi-Hat",
                "subdivision": "eighth notes",
                "density": "4",
                "intensity": 2.0,
                "crashes": 1,
                "fills": 2,
                "groove": "Triplets",
                "Feel": "half time",
            }
        )
        self.assertEqual(
            tags,
            {
                "timekeeper": "hihat",
                "subdivision": "8th",
                "density": 4,
                "intensity": 2,
                "crashes": 1,
                "fills": 3,
                "groove": "triplet",
                "feel": "half-time",
            },
        )
        self.assertTrue(any("fills 2" in n for n in notes), notes)

    def test_words_that_are_no_value(self):
        tags, notes = pt.validate(
            {
                "density": 7,
                "intensity": True,
                "subdivision": 16,
                "timekeeper": "cowbell",
                "groove": None,
                "feel": "null",
                "fills": "n/a",
                "colour": "red",
            }
        )
        self.assertEqual(tags, dict.fromkeys(pt.ORDER))
        self.assertEqual(len(notes), 5, notes)  # density, intensity, subdivision, timekeeper, colour
        self.assertEqual(pt.validate(None)[0], dict.fromkeys(pt.ORDER))

    def test_value_under_the_wrong_key(self):
        tags, notes = pt.validate({"groove": "half-time", "intensity": 5})
        self.assertEqual((tags["feel"], tags["groove"], tags["intensity"]), ("half-time", None, 5))
        self.assertTrue(any("moved to feel" in n for n in notes), notes)
        tags, _ = pt.validate({"groove": "half-time", "feel": "normal"})  # the right tag is taken: not moved
        self.assertEqual((tags["feel"], tags["groove"]), ("normal", None))
        tags, _ = pt.validate({"groove": "3"})  # a number fits several tags: not moved
        self.assertEqual(tags, dict.fromkeys(pt.ORDER))

    def test_no_subdivision_without_timekeeper(self):
        tags, notes = pt.validate({"timekeeper": "none", "subdivision": "quarter", "density": 2})
        self.assertEqual((tags["timekeeper"], tags["subdivision"], tags["density"]), ("none", None, 2))
        tags, _ = pt.validate({"timekeeper": "ride", "subdivision": "quarter"})
        self.assertEqual(tags["subdivision"], "quarter")

    def test_every_contract_value_reads_back(self):
        for k in pt.ORDER:
            for v in tt.TAG_VALUES[k]:
                want = 3 if (k == "fills" and v == 2) else v
                self.assertEqual(pt.value_of(k, v), want, (k, v))
                self.assertEqual(pt.value_of(k, str(v)), want, (k, v))

    def test_levels_in_words(self):
        """The model answers the levels with the words of its definitions; every word maps to its level, numbers still
        work (check sheet), and "none" (a value of three tags) is never moved to another key."""
        words = {
            "density": ("very sparse", "basic", "a few extra", "busy", "very busy"),
            "intensity": ("very soft", "soft", "medium", "loud", "very loud"),
        }
        for k, ws in words.items():
            for level, w in enumerate(ws, start=1):
                self.assertEqual(pt.value_of(k, w), level, (k, w))
                self.assertEqual(pt.value_of(k, w.upper()), level, (k, w))
        for k, w, level in (
            ("crashes", "none", 1),
            ("crashes", "occasional", 2),
            ("crashes", "frequent", 3),
            ("fills", "none", 1),
            ("fills", "fill", 3),
            ("intensity", "quiet", 2),
        ):
            self.assertEqual(pt.value_of(k, w), level, (k, w))
        tags, notes = pt.validate({"intensity": "loud", "crashes": "occasional", "fills": "none", "density": "busy"})
        self.assertEqual((tags["intensity"], tags["crashes"], tags["fills"], tags["density"]), (4, 2, 1, 4), notes)
        tags, _ = pt.validate({"groove": "none"})  # none is a timekeeper, crashes and fills value: not moved
        self.assertEqual(tags, dict.fromkeys(pt.ORDER))
        tags, notes = pt.validate({"groove": "occasional"})  # only crashes has it: moved
        self.assertEqual(tags["crashes"], 2, notes)
        self.assertIsNone(pt.value_of("crashes", "sometimes"))


class ExtractJson(unittest.TestCase):
    def test_untidy_answers(self):
        self.assertEqual(
            pt.extract_json('Sure.\n```json\n{"timekeeper": "ride", "fills": 3}\n```'),
            {"timekeeper": "ride", "fills": 3},
        )
        self.assertEqual(pt.extract_json('- ride: {"x": 1}\n{"fills": 1}'), {"fills": 1})  # the last object
        self.assertIsNone(pt.extract_json("null"))
        self.assertIsNone(pt.extract_json("{not json}"))


class Request(unittest.TestCase):
    PARSED = {**dict.fromkeys(pt.ORDER), "timekeeper": "ride", "fills": 3}

    def test_mentioned_set_others_dropped(self):
        s, d = pt.request_from_text(self.PARSED)
        self.assertEqual(s, {"timekeeper": "ride", "fills": 3})
        self.assertEqual(sorted(d), sorted(k for k in pt.ORDER if k not in s))

    def test_hand_flags_win(self):
        s, d = pt.request_from_text(self.PARSED, {"density": 5}, ["timekeeper", "genre"])
        self.assertEqual(s, {"fills": 3, "density": 5})
        self.assertIn("timekeeper", d)
        self.assertIn("genre", d)
        self.assertNotIn("density", d)

    def test_prompt_on_windows(self):
        """Mentioned tags set, the other drum tags NA, tempo / meter / genre exactly as in the full prompt."""
        s, d = pt.request_from_text(self.PARSED)
        segs = C.val_segments(step=400)
        self.assertGreater(len(segs), 10)
        for seg in segs:
            full = tt.parse_prompt(g.request_prompt(seg))
            got = tt.parse_prompt(g.request_prompt(seg, s, d))
            for slot in ("tempo", "time_signature", "genre"):
                self.assertEqual(got[slot], full[slot])
            for k in pt.ORDER:
                self.assertEqual(got[k], self.PARSED[k])


class Scripts(unittest.TestCase):
    @unittest.skipUnless(find_spec("soundfile"), "listen_song.py needs soundfile")
    def test_options(self):
        for script, opts in (
            ("amt/generate.py", ("--text", "--parser-device", "--drop")),
            ("amt/listen_song.py", ("--text", "--drop")),
            ("parser/parse_text.py", ("--check",)),
        ):
            out = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "scripts" / script), "--help"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
            )
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            for opt in opts:
                self.assertIn(opt, out.stdout, script)

    def test_text_and_task_only_refused(self):
        with self.assertRaises(SystemExit):
            g.main(["--adapter", "x", "--segments", "x", "--out", "x", "--text", "ride", "--task-only"])

    def test_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            sheet = Path(tmp) / "s.csv"
            sheet.write_text(
                "id,sentence," + ",".join(pt.ORDER) + ",note\n"
                "1,用 ride 打八分音符,ride,8th,,,,,,,\n2,,,,,,,,,,empty row\n3,不要過門,,,,,,1,,,\n",
                encoding="utf-8-sig",
            )
            items = pt.read_sheet(sheet)
            self.assertEqual([it["id"] for it in items], ["1", "3"])
            self.assertEqual(
                items[0]["answer"], {**dict.fromkeys(pt.ORDER), "timekeeper": "ride", "subdivision": "8th"}
            )
            sheet.write_bytes(
                sheet.read_text(encoding="utf-8-sig").encode("cp950")
            )  # Excel's plain CSV on a Traditional Chinese system
            self.assertEqual(pt.read_sheet(sheet)[1]["answer"]["fills"], 1)
            sheet.write_text("id,sentence," + ",".join(pt.ORDER) + "\n1,用 ride,cowbell,,,,,,,\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                pt.read_sheet(sheet)
            results = [
                {
                    "tags": {**dict.fromkeys(pt.ORDER), "timekeeper": "ride", "density": 4},
                    "raw": "{}",
                    "notes": [],
                    "seconds": 1.0,
                }
            ]
            report = pt.score(
                [
                    {
                        "id": "1",
                        "text": "x",
                        "answer": {**dict.fromkeys(pt.ORDER), "timekeeper": "ride", "subdivision": "8th"},
                    }
                ],
                results,
            )
            self.assertIn("Sentences fully correct: 0/1", report)
            self.assertIn("1/2 correct", report)
            self.assertIn("(1 filled in)", report)


@unittest.skipUnless(os.environ.get("AMT_TAG_PARSER") == "1", "set AMT_TAG_PARSER=1 to load the parser (CPU)")
class Model(unittest.TestCase):
    WANT = {
        "用 hi-hat 打十六分音符，打小聲一點，不要 crash。": {
            "timekeeper": "hihat",
            "subdivision": "16th",
            "intensity": 2,
            "crashes": 1,
        },
        "Swing feel on the ride, medium volume.": {"timekeeper": "ride", "intensity": 3, "groove": "swing"},
        "Make it sound like the original song.": {},
    }

    def test_three_requests(self):
        for r in pt.parse(list(self.WANT)):
            got = {k: v for k, v in r["tags"].items() if v is not None}
            C.note(r["text"], "->", got, f"{r['seconds']} s")
            self.assertEqual(got, self.WANT[r["text"]], r["raw"])
            self.assertEqual(r["parser"], pt.PARSER_ID)


if __name__ == "__main__":
    unittest.main()
