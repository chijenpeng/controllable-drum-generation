"""Test 9: the parser route's end-to-end tables (drumgen.amt.text_route), on the CPU, without the parser model.

The sentence file's checks, the four parse categories, and the two request tables on real windows: one row per window
and requested value, the protocol's seeds, a parsed prompt equal to the oracle's exactly when the parse is exact, the
oracle asking only for its value (other drum tags NA) with tempo / meter / genre as in the full prompt.
"""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import json
import tempfile
import unittest
from pathlib import Path

from drumgen.eval import tag_control as protocol
from drumgen.amt import text_route as et
from drumgen.amt import generate as g
from drumgen import parser as pt
from drumgen.amt import tag_tokens as tt


def synthetic_sentences() -> list[dict]:
    return [
        {"tag": tag, "value": v, "lang": lang, "text": f"{tag} {v} {lang} {k}"}
        for tag, values in protocol.TAG_REQUESTS.items()
        for v in values
        for lang in ("en", "zh")
        for k in (0, 1)
    ]


def parse_row(tags: dict) -> dict:
    return {"tags": {**dict.fromkeys(pt.ORDER), **tags}, "parser": pt.PARSER_ID}


class Sentences(unittest.TestCase):
    def test_checks(self):
        rows = synthetic_sentences()
        self.assertEqual(len(rows), 104)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            self.assertEqual(len(et.read_sentences(path)), 104)
            for bad in (
                rows[1:],  # a value with one sentence short
                [*rows[:-1], {**rows[-1], "lang": "en"}],  # 3 en + 1 zh
                [*rows, {"tag": "groove", "value": "swing", "lang": "en", "text": "swing it"}],  # not requested
                [*rows[:-1], {**rows[-1], "text": rows[0]["text"]}],
            ):  # a repeated sentence
                path.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(ValueError):
                    et.read_sentences(path)


class Category(unittest.TestCase):
    def test_four_kinds(self):
        none = dict.fromkeys(pt.ORDER)
        self.assertEqual(et.category({**none, "fills": 3}, "fills", 3), "exact")
        self.assertEqual(et.category({**none, "fills": 3, "crashes": 3}, "fills", 3), "extra")
        self.assertEqual(et.category({**none, "fills": 1}, "fills", 3), "wrong")
        self.assertEqual(et.category({**none, "crashes": 3}, "fills", 3), "missed")


class Tables(unittest.TestCase):
    def test_on_windows(self):
        segs = C.val_segments(step=400)[:3]
        windows = [{"window": w, "index": w, "song_id": s.song_id, "start": s.start} for w, s in enumerate(segs)]
        sentences = synthetic_sentences()
        parsed = {s["text"]: parse_row({s["tag"]: s["value"]}) for s in sentences}
        odd = next(s for s in sentences if s["tag"] == "fills" and s["value"] == 3 and s["text"].endswith("en 1"))
        parsed[odd["text"]] = parse_row({"fills": 3, "crashes": 3})  # sentence 1 of fills=3: window 1 only
        text, oracle = et.build_tables(windows, segs.__getitem__, sentences, parsed)
        n_values = sum(len(v) for v in protocol.TAG_REQUESTS.values())
        self.assertEqual(len(text), len(windows) * n_values)
        self.assertEqual(len(oracle), len(text))
        self.assertEqual(len({r["gen_id"] for r in text}), len(text))
        for t, o in zip(text, oracle):
            self.assertEqual((t["gen_id"], t["seed"], t["serves"]), (o["gen_id"], o["seed"], o["serves"]))
            self.assertEqual(t["seed"], 1000 * t["window"])
            ((tag, v),) = t["serves"]
            self.assertEqual(t["parse"] == "exact", t["prompt"] == o["prompt"], t["gen_id"])
            seg = segs[t["index"]]
            full, got = tt.parse_prompt(g.request_prompt(seg)), tt.parse_prompt(o["prompt"])
            for slot in ("tempo", "time_signature", "genre"):
                self.assertEqual(got[slot], full[slot])
            for k in pt.ORDER:
                self.assertEqual(got[k], v if k == tag else None, (t["gen_id"], k))
        self.assertEqual([t["gen_id"] for t in text if t["parse"] != "exact"], ["w001_fills_3"])
        self.assertIn("extra 1", et.parse_report(sentences, parsed))


class Compare(unittest.TestCase):
    def test_window_match_and_bootstrap(self):
        rows = [
            {"segment": 0, "requested": 1, "realized_tag": 1},
            {"segment": 0, "requested": 3, "realized_tag": 1},
            {"segment": 1, "requested": 1, "realized_tag": None},
            {"segment": 1, "requested": 3, "realized_tag": 3},
        ]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "analysis" / "splice" / "fills"
            p.mkdir(parents=True)
            protocol.write_jsonl(p / "rows.jsonl", rows)
            self.assertEqual(et.window_match(Path(d), "fills"), {0: 0.5, 1: 0.5})  # an abstention is a miss
        self.assertEqual(et.paired_boot([0.25] * 10, n=200), (0.25, 0.25, 0.25))
        m, lo, hi = et.paired_boot([0.0] * 30 + [1.0] * 30, n=2000)
        self.assertEqual(m, 0.5)
        self.assertTrue(0.3 < lo < 0.5 < hi < 0.7)


if __name__ == "__main__":
    unittest.main()
