"""Parser route end to end: the tag-control test with every request written as a sentence. The tag-control protocol
asks the model for one tag value and keeps the window's other values. Here a sentence names one value, the parser
(drumgen.parser) turns it into tags, and the drum tags it does not mention are NA, as scripts/amt/generate.py --text
does. Tempo, meter, instruments and genre stay the window's.

Sentences: 4 per requested value (2 English, 2 Chinese) for each of the 26 requested values, each set written by a
separate author who saw neither the parser's prompt nor another set, and frozen before any parse:
  eval_sets/text_requests/eval_requests_dev.json  development set: the current prompt (p6) was written from its errors.
  eval_sets/text_requests/eval_requests.json      test set, never used to tune a prompt. The tables are built from it.
Window w uses sentence w % 4 of each value, so each sentence serves 15 of the 60 windows. Each prompt version's parse of
a set is kept in <set>_parsed_<version>.jsonl.

Steps (run from the repository root):
  parse     the parser (CPU) on every sentence once -> eval_sets/text_requests/<set>_parsed_<version>.jsonl (resumes);
            --sentences picks the set (default the test set)
  freeze    two request tables over the 60 windows, in the protocol's format (windows.json, requests.jsonl,
            freeze_info.json):
              eval_sets/tag_control_text/    the parsed request: the parser route as a user gets it
              eval_sets/tag_control_oracle/  a perfect parser's request: the asked value set, the other 7 drum tags NA
            and eval_sets/tag_control_text/parse_report.txt: how often the parser read each value right.
  seed      copy the text run's outputs whose request is the oracle's (same prompt, same seed) into the oracle run's
            gen.jsonl, so the oracle run samples only where the parser went wrong (both would sample the same drums).
  generate / score / analyze: scripts/amt/eval_tag_control.py, with --table eval_sets/tag_control_text or
            eval_sets/tag_control_oracle. Requests are in window order (26 per window), so generate --limit 780 = the
            first 30 windows (analyze --n-windows 30).
  compare   (CPU) the summary: tag match per tag for the original run, the oracle run and the text run (same windows,
            same seeds), paired differences with a bootstrap over windows, and the parse errors that cost the most.
            Reads the splice rows of tag_control.py analyze.

    python scripts/parser/eval_text_route.py parse
    python scripts/parser/eval_text_route.py freeze
    python scripts/amt/eval_tag_control.py generate --adapter <adapter> --table eval_sets/tag_control_text \\
        --out <run>/tag_control_text
    python scripts/parser/eval_text_route.py seed --text-out <run>/tag_control_text \\
        --oracle-out <run>/tag_control_oracle
    python scripts/amt/eval_tag_control.py generate --adapter <adapter> --table eval_sets/tag_control_oracle \\
        --out <run>/tag_control_oracle
    python scripts/eval/tag_control.py score --table eval_sets/tag_control_text --out <run>/tag_control_text
        (then analyze; the same for the oracle run)
    python scripts/parser/eval_text_route.py compare --amt-tag-out <run>/tag_control \\
        --text-out <run>/tag_control_text \\
        --oracle-out <run>/tag_control_oracle --summary <run>/parser_route_summary.txt
generate needs a GPU.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # no step here needs the GPU (generation is eval_tag_control.py)

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

from drumgen import parser as pt
from drumgen.amt.generate import request_prompt  # noqa: E402
from drumgen.eval import tag_control as protocol
from drumgen.paths import EVAL_SETS, REPO_ROOT  # noqa: E402

log = logging.getLogger("text_route")
SENTENCES = EVAL_SETS / "text_requests" / "eval_requests.json"  # the test set
DEV_SENTENCES = EVAL_SETS / "text_requests" / "eval_requests_dev.json"
TEXT_TABLE = EVAL_SETS / "tag_control_text"
ORACLE_TABLE = EVAL_SETS / "tag_control_oracle"
N_PER_VALUE = 4  # 2 English + 2 Chinese
#: Written into freeze_info.json as "rule"; part of the frozen output, so it is a constant and not read off a docstring.
FREEZE_RULE = """4 per requested value (2 English, 2 Chinese) for each of the 26 requested values, each set written by a
separate author who saw neither the parser's prompt nor another set, and frozen before any parse:
  eval_sets/text_requests/eval_requests_dev.json  development set: prompt version p6 was written from its errors.
  eval_sets/text_requests/eval_requests.json      test set, never used to tune a prompt. The tables are built from it.
Window w uses sentence w % 4 of each value, so each sentence serves 15 of the 60 windows. Each prompt version's parse of
a set is kept in <set>_parsed_<version>.jsonl."""
CATEGORIES = ("exact", "extra", "wrong", "missed")
COMPARE_TAGS = ("intensity", "crashes", "timekeeper", "density", "fills", "subdivision", "feel")  # strongest first
N_BOOT = 10000


def read_sentences(path: Path = SENTENCES) -> list[dict]:
    """The frozen sentences, checked: 26 requested values, 4 each (2 en + 2 zh), no empty or repeated text."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    want = {(tag, v) for tag, values in protocol.TAG_REQUESTS.items() for v in values}
    per = Counter()
    for r in rows:
        key = (r["tag"], r["value"])
        if key not in want:
            raise ValueError(f"not one of the protocol's requested values: {key}")
        if r["lang"] not in ("en", "zh") or not str(r["text"]).strip():
            raise ValueError(f"bad row: {r}")
        per[key, r["lang"]] += 1
    bad = [k for k in want for lang in ("en", "zh") if per[k, lang] != N_PER_VALUE // 2]
    if bad:
        raise ValueError(f"need {N_PER_VALUE // 2} en + {N_PER_VALUE // 2} zh per value; wrong for {bad[:5]}")
    texts = [r["text"] for r in rows]
    if len(set(texts)) != len(texts):
        raise ValueError("a sentence appears twice")
    return rows


def category(tags: dict, tag: str, value) -> str:
    """exact = only the asked tag, right value; extra = right value plus tags the sentence did not ask for;
    wrong = another value; missed = left empty."""
    got = tags.get(tag)
    if got is None:
        return "missed"
    if got != value:
        return "wrong"
    return "exact" if all(v is None for k, v in tags.items() if k != tag) else "extra"


def build_tables(windows: list[dict], seg_at, sentences: list[dict], parsed: dict) -> tuple[list[dict], list[dict]]:
    """(text rows, oracle rows) for every window and requested value, in the protocol's request format.
    ``seg_at(index)``
    gives the window's Segment; ``parsed`` maps a sentence to its parser row.
    """
    by_value: dict = {}
    for s in sentences:
        by_value.setdefault((s["tag"], s["value"]), []).append(s)
    text_rows, oracle_rows = [], []
    for w in windows:
        seg = seg_at(w["index"])
        if seg.song_id != w["song_id"] or seg.start != w["start"]:
            raise AssertionError(f"window {w['window']} is not line {w['index']}")
        for tag, values in protocol.TAG_REQUESTS.items():
            for v in values:
                s = by_value[(tag, v)][w["window"] % N_PER_VALUE]
                tags = parsed[s["text"]]["tags"]
                set_t, drop_t = pt.request_from_text(tags)
                set_o, drop_o = pt.request_from_text({tag: v})
                base = {
                    "gen_id": f"w{w['window']:03d}_{tag}_{v}",
                    "window": w["window"],
                    "index": w["index"],
                    "song_id": w["song_id"],
                    "start": w["start"],
                    "seed": 1000 * w["window"],
                }
                text_rows.append(
                    {
                        **base,
                        "set": set_t,
                        "drop": drop_t,
                        "prompt": request_prompt(seg, set_t, drop_t),
                        "serves": [[tag, v]],
                        "text": s["text"],
                        "lang": s["lang"],
                        "parsed": {k: x for k, x in tags.items() if x is not None},
                        "parse": category(tags, tag, v),
                    }
                )
                oracle_rows.append(
                    {
                        **base,
                        "set": set_o,
                        "drop": drop_o,
                        "prompt": request_prompt(seg, set_o, drop_o),
                        "serves": [[tag, v]],
                    }
                )
    return text_rows, oracle_rows


def parsed_path(sentences_path: Path, version: str = pt.PROMPT_VERSION) -> Path:
    """Where one prompt version's parse of one sentence set lives: <set>_parsed_<version>.jsonl."""
    p = Path(sentences_path)
    return p.with_name(f"{p.stem}_parsed_{version}.jsonl")


def parse_report(sentences: list[dict], parsed: dict, path: Path = SENTENCES) -> str:
    """Report: per sentence, did the parser read the one value it asks for, and nothing else?"""
    cats = [(s, category(parsed[s["text"]]["tags"], s["tag"], s["value"])) for s in sentences]
    total = Counter(c for _, c in cats)
    n = len(cats)
    role = (
        "development set: prompt version 6 was written from its errors, so scores from version 6 on are optimistic"
        if Path(path).resolve() == DEV_SENTENCES.resolve()
        else "test set: never used to tune a prompt"
    )
    lines = [
        f"Parse results on the parser-route sentences (parser {pt.PARSER_ID})",
        f"Sentences: {Path(path).resolve().relative_to(REPO_ROOT.resolve()).as_posix()} ({role}), "
        f"{len(protocol.TAG_REQUESTS)} tags, {n // N_PER_VALUE} requested values x {N_PER_VALUE} sentences (2 each "
        "in English and Chinese). Written by a separate author who had not seen the parser prompt.",
        "Each sentence asks for one thing. Categories: exact = only that tag is set, with the right value; extra = "
        "that tag is right, but tags the sentence does not mention are set too; wrong = that tag has another value; "
        "missed = that tag is left empty.",
        "",
        f"All {n} sentences: " + ", ".join(f"{c} {total[c]} ({total[c] / n:.0%})" for c in CATEGORIES),
        "",
    ]
    for lang, name in (("en", "English"), ("zh", "Chinese")):
        sub = Counter(c for s, c in cats if s["lang"] == lang)
        m = sum(sub.values())
        lines.append(f"  {name}, {m} sentences: " + ", ".join(f"{c} {sub[c]}" for c in CATEGORIES))
    lines += ["", "Per tag (sentences):", f"  {'tag':<12}" + "".join(f"{c:>10}" for c in CATEGORIES)]
    for tag in protocol.TAG_REQUESTS:
        sub = Counter(c for s, c in cats if s["tag"] == tag)
        lines.append(f"  {tag:<12}" + "".join(f"{sub[c]:>10}" for c in CATEGORIES))
    extra = Counter(
        k
        for s, c in cats
        if c == "extra"
        for k, v in parsed[s["text"]]["tags"].items()
        if v is not None and k != s["tag"]
    )
    if extra:
        lines += ["", "Extra tags set: " + ", ".join(f"{k} {m}" for k, m in extra.most_common())]
    lines += ["", "Sentences that are not exact:"]
    for s, c in cats:
        if c != "exact":
            got = {k: v for k, v in parsed[s["text"]]["tags"].items() if v is not None}
            lines.append(f"  [{s['tag']}={s['value']}] {c}: {s['text']}")
            lines.append(f"      parsed as {json.dumps(got, ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def cmd_parse(args) -> None:
    sentences = read_sentences(args.sentences)
    PARSED = parsed_path(args.sentences)
    done = {}
    if PARSED.exists():
        done = {r["text"]: r for r in protocol.read_jsonl(PARSED) if r.get("parser") == pt.PARSER_ID}
    todo = [s["text"] for s in sentences if s["text"] not in done]
    log.info("%d sentences, %d already parsed by %s, %d to go", len(sentences), len(done), pt.PARSER_ID, len(todo))
    if todo:
        parser = pt.Parser("cpu")
        try:
            with open(PARSED, "a", encoding="utf-8", newline="\n") as f:  # each row at once: a stopped run resumes
                for n, text in enumerate(todo, start=1):
                    done[text] = parser(text)
                    f.write(json.dumps(done[text], ensure_ascii=False) + "\n")
                    f.flush()
                    log.info("parsed %d/%d (%.1f s)", n, len(todo), done[text]["seconds"])
        finally:
            parser.close()
    protocol.write_jsonl(PARSED, [done[s["text"]] for s in sentences])  # sentence order, this parser only
    report = parse_report(sentences, done, args.sentences)
    PARSED.with_name(f"{Path(args.sentences).stem}_report_{pt.PROMPT_VERSION}.txt").write_text(
        report, encoding="utf-8", newline="\n"
    )
    print(report, end="")


def cmd_freeze(args) -> None:
    for table in (TEXT_TABLE, ORACLE_TABLE):
        if (table / "requests.jsonl").exists() and not args.force:
            raise SystemExit(
                f"{table / 'requests.jsonl'} exists: the table is frozen (use --force only before any model ran)"
            )
    sentences = read_sentences()
    PARSED = parsed_path(SENTENCES)
    parsed = {r["text"]: r for r in protocol.read_jsonl(PARSED)} if PARSED.exists() else {}
    missing = [s["text"] for s in sentences if s["text"] not in parsed or parsed[s["text"]]["parser"] != pt.PARSER_ID]
    if missing:
        raise SystemExit(f"{len(missing)} sentences not parsed by {pt.PARSER_ID}: run parse first")
    windows = json.loads((protocol.TABLE / "windows.json").read_text(encoding="utf-8"))
    segs = protocol.LazySegments.from_file(protocol.VAL)
    text_rows, oracle_rows = build_tables(windows, segs.__getitem__, sentences, parsed)
    same = sum(t["prompt"] == o["prompt"] for t, o in zip(text_rows, oracle_rows))
    for table, rows in ((TEXT_TABLE, text_rows), (ORACLE_TABLE, oracle_rows)):
        table.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(protocol.TABLE / "windows.json", table / "windows.json")
        protocol.write_jsonl(table / "requests.jsonl", rows)
        info = {
            "rule": FREEZE_RULE,
            "table": "parsed requests" if table == TEXT_TABLE else "oracle requests (a perfect parser)",
            "n_windows": len(windows),
            "n_generations": len(rows),
            "parser": pt.PARSER_ID,
            "prompt_same_as_oracle": same,
            "parse": dict(Counter(r["parse"] for r in text_rows)),
            "tag_control_windows_sha256": protocol.sha256(protocol.TABLE / "windows.json"),
            "val_sha256": protocol.sha256(protocol.VAL),
            "sentences_sha256": protocol.sha256(SENTENCES),
            "parsed_sha256": protocol.sha256(PARSED),
            "requests_sha256": protocol.sha256(table / "requests.jsonl"),
            "sampling": protocol.SAMPLING,
        }
        (table / "freeze_info.json").write_text(
            json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
    (TEXT_TABLE / "parse_report.txt").write_text(parse_report(sentences, parsed), encoding="utf-8", newline="\n")
    print(
        f"{len(text_rows)} requests per table over {len(windows)} windows; {same} parsed prompts are the oracle's, "
        f"{len(text_rows) - same} differ (the oracle run samples only those)"
    )


def cmd_seed(args) -> None:
    text_reqs = {r["gen_id"]: r for r in protocol.read_jsonl(TEXT_TABLE / "requests.jsonl")}
    oracle_reqs = {r["gen_id"]: r for r in protocol.read_jsonl(ORACLE_TABLE / "requests.jsonl")}
    text_out, oracle_out = Path(args.text_out), Path(args.oracle_out)
    (oracle_out / "midi").mkdir(parents=True, exist_ok=True)
    path = oracle_out / "gen.jsonl"
    have = {r["gen_id"] for r in protocol.read_jsonl(path)} if path.exists() else set()
    n = 0
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for g in protocol.read_jsonl(text_out / "gen.jsonl"):
            t, o = text_reqs[g["gen_id"]], oracle_reqs[g["gen_id"]]
            if g["gen_id"] in have or (t["prompt"], t["seed"]) != (o["prompt"], o["seed"]):
                continue
            f.write(json.dumps({**g, "copied_from": text_out.as_posix()}) + "\n")
            mid = text_out / "midi" / f"{g['gen_id']}.mid"
            if mid.exists():
                shutil.copyfile(mid, oracle_out / "midi" / mid.name)
            n += 1
    log.info("copied %d outputs into %s (%d were there already)", n, path, len(have))


def window_match(out: Path, tag: str) -> dict:
    """Per window, the share of requested values the output realized (splice scorer), from the analyze rows."""
    acc: dict = {}
    for r in protocol.read_jsonl(Path(out) / "analysis" / "splice" / tag / "rows.jsonl"):
        acc.setdefault(r["segment"], []).append(r["realized_tag"] == r["requested"])
    return {w: sum(v) / len(v) for w, v in acc.items()}


def paired_boot(diffs: list[float], n: int = N_BOOT, seed: int = 0) -> tuple[float, float, float]:
    """Mean of per-window differences and its 95% bootstrap interval (windows resampled)."""
    rng = random.Random(seed)
    k = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(k)) / k for _ in range(n))
    return sum(diffs) / k, means[int(0.025 * n)], means[int(0.975 * n) - 1]


def compare_report(original_out: Path, oracle_out: Path, text_out: Path) -> str:
    runs = {"AMT-Tag original": Path(original_out), "perfect parser": Path(oracle_out), "p6 parser": Path(text_out)}
    rep = {k: json.loads((p / "analysis" / "splice_report.json").read_text(encoding="utf-8")) for k, p in runs.items()}
    pw = {(k, t): window_match(p, t) for k, p in runs.items() for t in COMPARE_TAGS}
    for (k, t), m in pw.items():  # the rows must give the report's numbers
        if abs(sum(m.values()) / len(m) - rep[k][t]["tag_match"]["mean"]) > 1e-9:
            raise AssertionError(f"{k} {t}: rows and report disagree")
    lines = [
        "Parser route, end-to-end control: the protocol's 60 windows x 26 requested values, splice scorer. "
        "The three runs "
        "use the same windows and seeds:",
        "  AMT-Tag original  asks for one value; the other tags keep the window's values "
        "(tag control, after the stop-rule "
        "fix)",
        "  perfect parser    asks for one value; the other 7 drum tags are NA (parser route with a perfect parse)",
        "  p6 parser         the sentence parsed by prompt version 6; drum tags it does not mention are NA (parser "
        "route as a user gets it)",
        "tag match = share of requests whose value is actually played. In brackets: corrected for the share that "
        "matches without following the request (empirical null; 0 = no control).",
        "",
        f"{'tag':<12}" + "".join(f"{k:>18}" for k in runs),
    ]
    for t in COMPARE_TAGS:
        lines.append(
            f"{t:<12}"
            + "".join(
                f"{v['tag_match']['mean']:.3f} ({v['empirical_null_corrected_tag_match']['mean']:+.3f})".rjust(20)
                for v in (rep[k][t] for k in runs)
            )
        )
    lines += [
        "",
        "Paired differences (tag match, window by window; bootstrap over windows, "
        f"{N_BOOT} resamples, 95% interval; a difference is real only if the interval excludes 0)",
        f"{'tag':<12}{'perfect − AMT-Tag original':>30}{'p6 − perfect':>30}",
    ]
    names = list(runs)
    for t in COMPARE_TAGS:
        ws = sorted(pw[names[0], t])
        if any(sorted(pw[k, t]) != ws for k in names):
            raise AssertionError(f"{t}: the runs cover different windows")
        cells = []
        for a, b in ((names[1], names[0]), (names[2], names[1])):
            m, lo, hi = paired_boot([pw[a, t][w] - pw[b, t][w] for w in ws])
            cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"{t:<12}" + "".join(f"{c:>32}" for c in cells))
    lines += ["", "Tag match per value (AMT-Tag original / perfect parser / p6)"]
    for t in COMPARE_TAGS:
        for lv in rep[names[0]][t]["levels"]:
            vals = [rep[k][t]["per_level"][str(lv)]["tag_match"][0] for k in names]
            lines.append(f"  {t:<12} {str(lv):<10} " + " / ".join(f"{v:.2f}" for v in vals))
    # the parse errors: each non-exact sentence serves 15 windows; hits with the oracle's request vs the parse
    reqs = protocol.read_jsonl(TEXT_TABLE / "requests.jsonl")
    hit = {
        k: {r["gen_id"]: r["splice"]["labels"] for r in protocol.read_jsonl(runs[k] / "scored.jsonl")}
        for k in names[1:]
    }
    cost: dict = {}
    for r in reqs:
        if r["parse"] == "exact":
            continue
        ((tag, v),) = r["serves"]
        c = cost.setdefault((tag, str(v), r["text"]), {"n": 0, "o": 0, "t": 0, "parse": r["parse"], "got": r["parsed"]})
        c["n"] += 1
        c["o"] += hit[names[1]][r["gen_id"]].get(tag) == v
        c["t"] += hit[names[2]][r["gen_id"]].get(tag) == v
    lines += [
        "",
        "Sentences not parsed exactly: hits with the perfect parser → with p6 / windows using the sentence "
        "(largest loss first)",
    ]
    for (tag, v, text), c in sorted(cost.items(), key=lambda kv: kv[1]["t"] - kv[1]["o"]):
        lines.append(
            f"  [{tag}={v}] {c['parse']:<6} {c['o']:>2} → {c['t']:<2}/ {c['n']}  {text}"
            f"  ⇒ {json.dumps(c['got'], ensure_ascii=False)}"
        )
    return "\n".join(lines) + "\n"


def cmd_compare(args) -> None:
    text = compare_report(args.amt_tag_out, args.oracle_out, args.text_out)
    Path(args.summary).write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parse")
    p.add_argument("--sentences", type=Path, default=SENTENCES, help="a sentence set (default: the test set)")
    p = sub.add_parser("freeze")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("seed")
    p.add_argument("--text-out", required=True)
    p.add_argument("--oracle-out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--amt-tag-out", required=True, help="the AMT-Tag tag-control run (with the current stop rule)")
    p.add_argument("--text-out", required=True)
    p.add_argument("--oracle-out", required=True)
    p.add_argument("--summary", required=True, help="where the summary goes")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    {"parse": cmd_parse, "freeze": cmd_freeze, "seed": cmd_seed, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
