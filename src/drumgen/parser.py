"""Parser route: a natural-language drum request -> the 8 drum tags of AMT-Tag. No retraining.

A local LLM reads the request and fills in tag_tokens.TAGS. A tag the request does not mention stays None: its slot is
NA, which the model saw in training (each field is dropped with p 0.3). Genre, tempo and meter are not parsed; they come
from the song, as in the full prompts. scripts/amt/generate.py and scripts/amt/listen_song.py take --text and turn the
result into --set / --drop (request_from_text); --set / --drop given by hand still apply on top.

Parser: Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0) at a pinned revision, bfloat16, greedy, JSON only, local files only,
CPU by default. PROMPT_VERSION goes into every result; bump it whenever PROMPT changes. Example words in a prompt's
definitions leak into the answers, so the definitions describe the values in general terms, and --check counts the tags
that a sentence does not mention but the parser fills in anyway.

Run from the repository root:
    python scripts/parser/parse_text.py "Ride cymbal in 8th notes, with a fill at the end"
    python scripts/parser/parse_text.py --check eval_sets/text_requests/parser_check_sentences.csv
--check reads sentences with their expected answers (blank = not mentioned) and writes <sheet>_report.txt (the report)
and <sheet>_parsed.jsonl (every answer, raw text included) next to the sheet.
"""

from __future__ import annotations

import argparse
import csv
import gc
import io
import json
import re
import sys
import time
from pathlib import Path

from drumgen.data import tags as tt  # drum tags and their values

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
PROMPT_VERSION = "p6"
# Prompt version p6 is used (earlier versions are not included). It was revised from the errors on a sheet of 20 check
# sentences and on the development set (eval_sets/text_requests/eval_requests_dev.json), so scores on those two are
# in-sample. The test set (eval_sets/text_requests/eval_requests.json) was never used to tune the prompt.
PARSER_ID = f"{MODEL}@{REVISION[:8]}/{PROMPT_VERSION}"
ORDER = ("timekeeper", "subdivision", "density", "intensity", "crashes", "fills", "groove", "feel")  # prompt order
ORDINAL = ("density", "intensity", "crashes")
if sorted(ORDER) != sorted(tt.TAGS):
    raise ImportError("parser.ORDER must list exactly the drum tags (drumgen.data.tags.TAGS)")

PROMPT = """A drummer will play along with a song. Turn the request into drum settings.

Settings and their values:
- timekeeper: the instrument that plays the steady beat pattern, only when the request names that instrument. "hihat" = closed hi-hat, "open_hh" = open (loose) hi-hat, "ride" = ride cymbal (叮叮鈸), "crash" = a crash cymbal used for the beat pattern, "tom" = a tom used for the beat pattern (floor tom, 落地鼓), "none" = no cymbal or tom plays the beat pattern.
- subdivision: notes per beat on that instrument. "quarter" = one, "8th" = two, "16th" = four.
- density: how busy the kick, snare and toms are (cymbals do not count): "very sparse", "basic" (a basic beat), "a few extra" (a few extra notes), "busy", "very busy".
- intensity: how hard the drums are played: "very soft", "soft", "medium", "loud", "very loud".
- crashes: crash accents (not a crash used for the beat pattern): "none", "occasional" (one or two in the section), "frequent" (more, such as one every bar).
- fills: "none" = no fill, "fill" = a fill.
- groove: "straight", "shuffle", "swing", or "triplet" (a triplet feel, as in slow rock).
- feel: only when the request says half-time or where the snare accents fall. "normal" = snare accents on beats 2 and 4 (a backbeat), "half-time" = snare accent on beat 3. A "swing feel" or "triplet feel" is a groove, not a feel.

Rules:
- Set only what the request asks for; everything else is null. Do not guess settings from a genre, a style, a mood or a song. Words about emotion or warmth are a mood, not a feel.
- Do not fill in a middle or usual value ("medium", "a few extra", "normal", "straight", "hihat") unless the request asks for it.
- Loudness words set intensity only. Words about how many kick, snare or tom notes set density only.
- Set fills only when the request talks about a fill (a fill, a roll into the next part, 過門). No fill, also "no fill at the end", is "none".
- "No X" sets the lowest value of X.
- For density and intensity: a comparison or a "bit" word without a reference point ("busier", "softer", "a bit louder", "輕一點", "少一點", "滿一點") means "busy" or "basic", "loud" or "soft". Use the "very" values only for "very" or stronger words ("very", "super", "barely any", "很", "非常", "超", "最", "幾乎").
- The request may be in English or Chinese.

Examples:
Request: Quarter notes on the closed hi-hat, and keep it quiet.
{{"timekeeper": "hihat", "subdivision": "quarter", "density": null, "intensity": "soft", "crashes": null, "fills": null, "groove": null, "feel": null}}
Request: 不要過門，大鼓小鼓打密一點。
{{"timekeeper": null, "subdivision": null, "density": "busy", "intensity": null, "crashes": null, "fills": "none", "groove": null, "feel": null}}
Request: Half-time shuffle, and crash a lot.
{{"timekeeper": null, "subdivision": null, "density": null, "intensity": null, "crashes": "frequent", "fills": null, "groove": "shuffle", "feel": "half-time"}}
Request: 整體輕一點、鼓點少一點，最後不要過門。
{{"timekeeper": null, "subdivision": null, "density": "basic", "intensity": "soft", "crashes": null, "fills": "none", "groove": null, "feel": null}}
Request: Make it feel warmer and more emotional, like a funk tune.
{{"timekeeper": null, "subdivision": null, "density": null, "intensity": null, "crashes": null, "fills": null, "groove": null, "feel": null}}

Request: {text}
Answer with the JSON line only."""


def _key(word: str) -> str:
    return " ".join(word.lower().replace("_", " ").replace("-", " ").split())


_WORDS = {  # canonical value: spellings the model (or a check sheet) may use
    "timekeeper": {
        "hihat": ("hihat", "hi hat", "closed hihat", "closed hi hat"),
        "open_hh": ("open hh", "open hihat", "open hi hat"),
        "ride": ("ride", "ride cymbal"),
        "crash": ("crash", "crash cymbal"),
        "tom": ("tom", "toms", "floor tom"),
        "none": ("none",),
    },
    "subdivision": {
        "quarter": ("quarter", "quarters", "quarter note", "quarter notes", "1/4"),
        "8th": ("8th", "8ths", "8th note", "8th notes", "eighth", "eighths", "eighth note", "eighth notes", "1/8"),
        "16th": (
            "16th",
            "16ths",
            "16th note",
            "16th notes",
            "sixteenth",
            "sixteenths",
            "sixteenth note",
            "sixteenth notes",
            "1/16",
        ),
    },
    "groove": {
        "straight": ("straight",),
        "shuffle": ("shuffle",),
        "swing": ("swing",),
        "triplet": ("triplet", "triplets"),
    },
    "feel": {"normal": ("normal", "backbeat"), "half-time": ("half time", "halftime")},
    # the model answers levels in words: asked for numbers, it read "one crash" as crashes 1 (= none) and "loud" as 5
    "density": {
        1: ("very sparse",),
        2: ("basic", "basic beat"),
        3: ("a few extra", "few extra", "a few extra notes"),
        4: ("busy",),
        5: ("very busy",),
    },
    "intensity": {
        1: ("very soft", "very quiet"),
        2: ("soft", "quiet"),
        3: ("medium", "moderate"),
        4: ("loud",),
        5: ("very loud",),
    },
    "crashes": {1: ("none", "no crash", "no crashes"), 2: ("occasional",), 3: ("frequent",)},
    "fills": {1: ("none", "no fill", "no fills"), 3: ("fill", "a fill")},
}
SYNONYMS = {tag: {_key(w): v for v, words in table.items() for w in words} for tag, table in _WORDS.items()}
NULL_WORDS = {"null", "n/a", "na", ""}


def value_of(tag: str, v):
    """The valid value of ``tag`` that ``v`` (an answer or a sheet cell) names, or None if it names none.
    fills 2 (no 4-bar window has it) is read as 3, a fill."""
    allowed = tt.TAG_VALUES[tag]
    if isinstance(allowed[0], int):
        if isinstance(v, str) and _key(v) in SYNONYMS[tag]:  # a level in words
            return SYNONYMS[tag][_key(v)]
        if isinstance(v, str) and v.strip().isdigit():
            v = int(v.strip())
        elif isinstance(v, float) and v.is_integer():
            v = int(v)
        if type(v) is not int or v not in allowed:  # no bool
            return None
        return 3 if tag == "fills" and v == 2 else v
    return SYNONYMS[tag].get(_key(v)) if isinstance(v, str) else None


def validate(obj) -> tuple[dict, list[str]]:
    """The parser's JSON object -> ({tag: value or None} in ORDER, notes on what was changed or dropped).

    Two repairs, both from what the tags mean: a word under the wrong key moves to the one tag it is a value of, if that
    tag is empty (the model put "half-time" under groove); with timekeeper "none" subdivision is dropped, as drum_labels
    gives no subdivision without a time-keeper."""
    tags, notes, stray = dict.fromkeys(ORDER), [], []
    if not isinstance(obj, dict):
        return tags, ["no JSON object in the answer: every tag read as not mentioned"]
    for k, v in obj.items():
        k = str(k).strip().lower()
        if k not in tags:
            notes.append(f"unknown key {k!r} ignored")
        elif v is None or (isinstance(v, str) and _key(v) in NULL_WORDS):
            continue
        elif (val := value_of(k, v)) is None:
            stray.append((k, v))
        else:
            if k == "fills" and str(v).strip() in ("2", "2.0"):
                notes.append("fills 2 read as 3 (4-bar windows have no level 2)")
            tags[k] = val
    for k, v in stray:
        homes = [t for t in ORDER if t != k and value_of(t, v) is not None] if isinstance(v, str) else []
        if len(homes) == 1 and tags[homes[0]] is None:
            tags[homes[0]] = value_of(homes[0], v)
            notes.append(f"{k}={v!r} moved to {homes[0]}")
        else:
            notes.append(f"{k}={v!r} is not a value: read as not mentioned")
    if tags["timekeeper"] == "none" and tags["subdivision"] is not None:
        notes.append(f"subdivision={tags['subdivision']!r} dropped: no time-keeper, so no subdivision")
        tags["subdivision"] = None
    return tags, notes


def extract_json(raw: str):
    """The last {...} object in the model's answer (the list before it, code fences and stray words are fine), or
    None."""
    found = re.findall(r"\{[^{}]*\}", raw, flags=re.S)
    if not found:
        return None
    try:
        return json.loads(found[-1])
    except json.JSONDecodeError:
        return None


def request_from_text(text_tags: dict, set_tags: dict | None = None, drop=()) -> tuple[dict, list]:
    """(--set, --drop) of the request a parsed text makes: mentioned tags are set, the other drum tags are dropped (NA).
    Tags given by hand win: --set over the parsed value or NA, --drop over the parsed value. Genre, tempo and meter are
    untouched unless --drop names them."""
    set_tags, drop = dict(set_tags or {}), list(drop)
    out_set = {k: v for k, v in text_tags.items() if v is not None and k not in drop}
    out_set.update(set_tags)
    out_drop = [k for k in ORDER if text_tags.get(k) is None and k not in set_tags]
    out_drop += [k for k in drop if k not in out_drop]
    return out_set, out_drop


class Parser:
    """Qwen3-4B-Instruct-2507 loaded once; call it with a request."""

    def __init__(self, device: str = "cpu", dtype: str = "bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.device = torch, device
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REVISION, local_files_only=True, dtype=getattr(torch, dtype)
            )
            .to(device)
            .eval()
        )
        self.load_seconds = round(time.time() - t0, 1)

    def __call__(self, text: str) -> dict:
        messages = [{"role": "user", "content": PROMPT.format(text=text)}]
        ids = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        t0 = time.time()
        with self.torch.inference_mode():
            out = self.model.generate(
                **ids, max_new_tokens=120, do_sample=False, temperature=None, top_p=None, top_k=None
            )
        raw = self.tok.decode(out[0, ids["input_ids"].shape[1] :], skip_special_tokens=True)
        tags, notes = validate(extract_json(raw))
        return {
            "text": text,
            "tags": tags,
            "notes": notes,
            "raw": raw,
            "parser": PARSER_ID,
            "seconds": round(time.time() - t0, 1),
        }

    def close(self) -> None:
        del self.model
        gc.collect()


def parse(texts: list[str], device: str = "cpu", dtype: str = "bfloat16") -> list[dict]:
    """Parse every request with one model load, then free the model (the drum model is loaded next)."""
    parser = Parser(device, dtype)
    print(
        f"[parse_text] {PARSER_ID} on {device} ({dtype}), loaded in {parser.load_seconds} s",
        file=sys.stderr,
        flush=True,
    )
    try:
        out = []
        for n, text in enumerate(texts, start=1):
            out.append(parser(text))
            print(f"[parse_text] {n}/{len(texts)}: {out[-1]['seconds']} s", file=sys.stderr, flush=True)
        return out
    finally:
        parser.close()


# --- check sheet ------------------------------------------------------------------------------------------------

SHEET_COLUMNS = ("id", "sentence", *ORDER, "note")


def read_sheet(path: Path) -> list[dict]:
    """Rows with a sentence: {"id", "text", "answer": {tag: value or None}}. Excel's CSV UTF-8 or plain CSV (cp950)."""
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp950"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise SystemExit(f"{path}: neither UTF-8 nor cp950; save it as CSV UTF-8")
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in ("sentence", *ORDER) if c not in (reader.fieldnames or [])]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}")
    items, bad = [], []
    for row in reader:
        sentence = (row.get("sentence") or "").strip()
        if not sentence:
            continue
        answer = {}
        for k in ORDER:
            cell = (row.get(k) or "").strip()
            answer[k] = None if not cell else value_of(k, cell)
            if cell and answer[k] is None:
                bad.append(f"#{row.get('id', '?')} {k}={cell!r}")
        items.append({"id": (row.get("id") or "").strip(), "text": sentence, "answer": answer})
    if bad:
        raise SystemExit("these answer cells are not tag values (drumgen.data.tags.TAG_VALUES): " + "; ".join(bad))
    if not items:
        raise SystemExit(f"{path}: no sentences yet")
    return items


def score(items: list[dict], results: list[dict]) -> str:
    """The --check report."""
    per = {
        k: dict.fromkeys(("stated", "right", "wrong", "near", "missed", "unstated", "empty", "invented"), 0)
        for k in ORDER
    }
    exact, wrong_rows = 0, []
    for it, res in zip(items, results):
        diffs = []
        for k in ORDER:
            a, p, c = it["answer"][k], res["tags"][k], per[k]
            if a is None:
                c["unstated"] += 1
                if p is None:
                    c["empty"] += 1
                else:
                    c["invented"] += 1
                    diffs.append(f"{k}: expected empty, parsed {p}")
            else:
                c["stated"] += 1
                if p == a:
                    c["right"] += 1
                elif p is None:
                    c["missed"] += 1
                    diffs.append(f"{k}: expected {a}, not found by the parser")
                else:
                    c["wrong"] += 1
                    c["near"] += k in ORDINAL and abs(p - a) == 1
                    diffs.append(f"{k}: expected {a}, parsed {p}")
        exact += not diffs
        if diffs:
            wrong_rows.append((it, res, diffs))
    tot = {f: sum(c[f] for c in per.values()) for f in per[ORDER[0]]}
    secs = [r["seconds"] for r in results]
    lines = [
        f"Parser {PARSER_ID}, {len(items)} sentences, {min(secs)}–{max(secs)} s per sentence",
        f"Sentences fully correct: {exact}/{len(items)}",
        f"Tags the sentences state: {tot['right']}/{tot['stated']} correct ({tot['wrong']} wrong, of which "
        f"{tot['near']} off by one level; {tot['missed']} missed)",
        f"Tags the sentences do not state: {tot['empty']}/{tot['unstated']} left empty ({tot['invented']} filled in)",
        "",
        "Per tag:",
    ]
    for k in ORDER:
        c = per[k]
        lines.append(
            f"  {k:<12} stated {c['stated']:>2}: correct {c['right']}, wrong {c['wrong']}, missed {c['missed']}"
            f" | not stated {c['unstated']:>2}: empty {c['empty']}, filled in {c['invented']}"
        )
    lines += ["", f"Sentences with errors ({len(wrong_rows)}):"]
    for it, res, diffs in wrong_rows:
        lines.append(f'  #{it["id"]} "{it["text"]}"')
        lines += [f"     {d}" for d in diffs]
        lines.append(f"     raw model answer: {' '.join(res['raw'].split())}")
        lines += [f"     note: {n}" for n in res["notes"]]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="requests to parse")
    ap.add_argument("--check", type=Path, help="sentence sheet (CSV) with the expected answers")
    ap.add_argument("--device", default="cpu", help="torch device (default: cpu)")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args(argv)
    if bool(args.text) == bool(args.check):
        ap.error("give requests or --check, not both")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if args.check:
        items = read_sheet(args.check)
        results = parse([it["text"] for it in items], args.device, args.dtype)
        report = score(items, results)
        stem = args.check.with_suffix("")
        Path(f"{stem}_report.txt").write_text(report, encoding="utf-8")
        with open(f"{stem}_parsed.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for it, res in zip(items, results):
                f.write(json.dumps({"id": it["id"], "answer": it["answer"], **res}, ensure_ascii=False) + "\n")
        print(report)
    else:
        for res in parse(args.text, args.device, args.dtype):
            print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
