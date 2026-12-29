"""Side check of the parser-route test set: the Chinese test sentences that name a cymbal by a formal Chinese name
(the keys of NAMES: hi-hat, ride, crash) get the English name instead, which is what players usually say. The rest of
each sentence is unchanged, and the parser reads them again on the CPU (cached in
eval_sets/text_requests/eval_requests_cymbals_en_parsed_<version>.jsonl).

Each request that uses a changed sentence then takes, for the same window and seed:
  the oracle run's output     if its parse now gives the perfect parser's request (the text and oracle runs already
                              share those outputs: eval_text_route.py seed);
  the text run's output       if its request did not change;
  a new output                otherwise: `table` writes these requests to eval_sets/tag_control_text_cymbals/ (the
                              protocol's format, the text table's gen_id) and eval_tag_control.py generates and scores
                              them like the text run.
The frozen tables and the numbers of the parser-route summary stay as they are.

Run from the repository root (generate needs a GPU):
    python scripts/parser/eval_cymbal_names.py table
    python scripts/amt/eval_tag_control.py generate --adapter <adapter> --table eval_sets/tag_control_text_cymbals \\
        --out <run>/tag_control_text_cymbals
    python scripts/eval/tag_control.py score --table eval_sets/tag_control_text_cymbals \\
        --out <run>/tag_control_text_cymbals
    python scripts/parser/eval_cymbal_names.py report --text-out <run>/tag_control_text \\
        --oracle-out <run>/tag_control_oracle \\
        --new-out <run>/tag_control_text_cymbals --report <run>/parser_cymbal_names.txt
Set HF_HUB_OFFLINE=1 when the parser has to run without a valid Hugging Face login: transformers 4.57 asks the Hub
about the tokenizer even with local files only, and offline mode skips that.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from drumgen import parser as pt
from drumgen.amt import text_route as et  # first: it hides the GPU; nothing here needs it
from drumgen.eval import tag_control as protocol
from drumgen.paths import EVAL_SETS

NAMES = {"腳踏鈸": "hi-hat", "疊音鈸": "ride", "碎音鈸": "crash"}
PARSED = et.SENTENCES.with_name(f"{et.SENTENCES.stem}_cymbals_en_parsed_{pt.PROMPT_VERSION}.jsonl")
NEW_TABLE = EVAL_SETS / "tag_control_text_cymbals"
TAGS = ("timekeeper", "crashes")  # the tags of the changed sentences


def english_names(text: str) -> str:
    """The sentence with each formal cymbal name replaced by the English one, spaced from the Chinese around it."""
    for zh, en in NAMES.items():
        text = text.replace(zh, f" {en} ")
    return re.sub(r" (?=[，。、！？；：])", "", re.sub(r" +", " ", text).strip())


def key(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False)


def parse_all(texts: list[str]) -> dict:
    """The parse of each text, from the cache or a CPU run (each row written at once, so a stopped run resumes)."""
    done = {}
    if PARSED.exists():
        done = {r["text"]: r for r in protocol.read_jsonl(PARSED) if r.get("parser") == pt.PARSER_ID}
    todo = [t for t in texts if t not in done]
    if todo:
        parser = pt.Parser("cpu")
        try:
            with open(PARSED, "a", encoding="utf-8", newline="\n") as f:
                for t in todo:
                    done[t] = parser(t)
                    f.write(json.dumps(done[t], ensure_ascii=False) + "\n")
                    f.flush()
        finally:
            parser.close()
    return done


def revised() -> tuple[list[dict], dict, dict, dict]:
    """(test sentences, their parse rows, {changed sentence: its English-name version}, parse rows of those)."""
    sentences = et.read_sentences()
    old = {r["text"]: r for r in protocol.read_jsonl(et.parsed_path(et.SENTENCES))}
    changed = {s["text"]: english_names(s["text"]) for s in sentences if any(n in s["text"] for n in NAMES)}
    return sentences, old, changed, parse_all(list(changed.values()))


def source(r: dict, o: dict, req: list) -> str:
    """Where a changed sentence's request takes its output from: 'oracle', 'unchanged' or 'new'."""
    if key(req) == key([o["set"], o["drop"]]):
        return "oracle"
    return "unchanged" if key(req) == key([r["set"], r["drop"]]) else "new"


def cmd_table(args) -> None:
    out = Path(args.table)
    if (out / "requests.jsonl").exists():
        raise SystemExit(f"{out / 'requests.jsonl'} exists")
    _, _, changed, new = revised()
    oracle = {r["gen_id"]: r for r in protocol.read_jsonl(et.ORACLE_TABLE / "requests.jsonl")}
    segs = protocol.LazySegments.from_file(protocol.VAL)
    rows = []
    for r in protocol.read_jsonl(et.TEXT_TABLE / "requests.jsonl"):
        if r["text"] not in changed:
            continue
        seg = segs[r["index"]]
        if (
            seg.song_id != r["song_id"]
            or seg.start != r["start"]
            or et.request_prompt(seg, r["set"], r["drop"]) != r["prompt"]
        ):
            raise AssertionError(f"{r['gen_id']}: cannot rebuild the frozen request")
        tags = new[changed[r["text"]]]["tags"]
        set_n, drop_n = pt.request_from_text(tags)
        if source(r, oracle[r["gen_id"]], [set_n, drop_n]) != "new":
            continue
        ((tag, v),) = r["serves"]
        rows.append(
            {
                **{k: r[k] for k in ("gen_id", "window", "index", "song_id", "start", "seed")},
                "set": set_n,
                "drop": drop_n,
                "prompt": et.request_prompt(seg, set_n, drop_n),
                "serves": r["serves"],
                "text": changed[r["text"]],
                "lang": r["lang"],
                "parsed": {k: x for k, x in tags.items() if x is not None},
                "parse": et.category(tags, tag, v),
            }
        )
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(et.TEXT_TABLE / "windows.json", out / "windows.json")
    protocol.write_jsonl(out / "requests.jsonl", rows)
    print(f"{len(rows)} requests to generate -> {out}")


def report(text_out: Path, oracle_out: Path, new_out: Path | None, model: str = "earlier AMT-Tag (2,766 steps)") -> str:
    sentences, old, changed, new = revised()

    def tags_of(s: dict, rev: bool) -> dict:
        return (new[changed[s["text"]]] if rev and s["text"] in changed else old[s["text"]])["tags"]

    def hits(run: Path) -> dict:
        return {r["gen_id"]: r["splice"]["labels"] for r in protocol.read_jsonl(run / "scored.jsonl")}

    cats = {rev: Counter(et.category(tags_of(s, rev), s["tag"], s["value"]) for s in sentences) for rev in (0, 1)}
    hit_t, hit_o = hits(text_out), hits(oracle_out)
    hit_n = hits(new_out) if new_out else {}
    oracle = {r["gen_id"]: r for r in protocol.read_jsonl(et.ORACLE_TABLE / "requests.jsonl")}
    rows, src_n, per_sentence = [], Counter(), {}  # rows: (window, tag, oracle hit, text hit, revised hit or None)
    for r in protocol.read_jsonl(et.TEXT_TABLE / "requests.jsonl"):
        ((tag, v),) = r["serves"]
        g, o = r["gen_id"], oracle[r["gen_id"]]
        ho, ht = hit_o[g].get(tag) == v, hit_t[g].get(tag) == v
        if key([r["set"], r["drop"]]) == key([o["set"], o["drop"]]) and ho != ht:
            raise AssertionError(f"{g}: same request as the oracle's, different result")
        hn = ht
        if r["text"] in changed:
            src = source(r, o, list(pt.request_from_text(new[changed[r["text"]]]["tags"])))
            hn = (
                ho
                if src == "oracle"
                else ht
                if src == "unchanged"
                else (hit_n[g].get(tag) == v if g in hit_n else None)
            )
            src_n[src] += 1
            c = per_sentence.setdefault(r["text"], Counter())
            c["n"] += 1
            c["o"] += ho
            c["t"] += ht
            c["r"] += hn if hn is not None else 0
            c["missing"] += hn is None
        rows.append((r["window"], tag, ho, ht, hn))

    def window_means(tag: str | None, col: int) -> dict:
        acc: dict = {}
        for row in rows:
            if tag is None or row[1] == tag:
                acc.setdefault(row[0], []).append(row[col])
        return {w: sum(x) / len(x) for w, x in acc.items()}

    lines = [
        "Parser check: cymbals in the Chinese test sentences named in English",
        f"Parser {pt.PARSER_ID}, model: {model}. The frozen request tables and the numbers in parser_route_summary.txt "
        "are unchanged.",
        "A request that uses a rewritten sentence, same window and seed: if its parse now gives the perfect parser's "
        "request, the perfect-parser run's output is reused (the original evaluation shares them the same way);",
        "if the request did not change, the original output is reused; otherwise it is generated again with the "
        "settings of the original p6 run (table in eval_sets/tag_control_text_cymbals/).",
        "",
        "Rewritten sentences (" + ", ".join(f"{zh} → {en}" for zh, en in NAMES.items()) + "; nothing else changed); "
        "hits = windows that actually play the requested value, perfect parser / p6 original / p6 rewritten:",
    ]
    for s in sentences:
        if s["text"] in changed:
            show = [
                (
                    et.category(t, s["tag"], s["value"]),
                    json.dumps({k: x for k, x in t.items() if x is not None}, ensure_ascii=False),
                )
                for t in (tags_of(s, False), tags_of(s, True))
            ]
            c = per_sentence[s["text"]]
            got = "to be generated" if c["missing"] else str(c["r"])
            lines += [
                f"  [{s['tag']}={s['value']}] {s['text']} → {changed[s['text']]}",
                f"      original: {show[0][0]} {show[0][1]}",
                f"      rewritten: {show[1][0]} {show[1][1]}",
                f"      hits {c['o']} / {c['t']} / {got} ({c['n']} windows)",
            ]
    asked = {rev: cats[rev]["exact"] + cats[rev]["extra"] for rev in (0, 1)}
    lines += [
        "",
        f"Test sentences: {len(sentences)}; exact {cats[0]['exact']} → {cats[1]['exact']}, "
        f"requested tag correct {asked[0]} → {asked[1]}",
        f"Requests using rewritten sentences: {sum(src_n.values())} (15 windows per sentence): "
        f"{src_n['oracle']} reuse the perfect parser's output, {src_n['unchanged']} unchanged, "
        f"{src_n['new']} generated again",
        "",
        f"Hits and paired differences (window by window; bootstrap over windows, {et.N_BOOT} resamples, 95% "
        'interval; the original-sentence column equals "p6 − perfect" in parser_route_summary.txt):',
        f"  {'tag':<12}{'perfect':>11}{'p6 orig':>11}{'p6 new':>11}{'p6 orig − perfect':>30}{'p6 new − perfect':>30}",
    ]
    for tag in (*TAGS, None):
        sub = [row for row in rows if tag is None or row[1] == tag]
        n = len(sub)
        cells = [f"{sum(row[c] for row in sub)}/{n}" for c in (2, 3)]
        diffs = []
        po = window_means(tag, 2)
        for col in (3, 4):
            if any(row[col] is None for row in sub):
                cells.append("—")
                diffs.append("to be generated, not counted")
                continue
            if col == 4:
                cells.append(f"{sum(row[col] for row in sub)}/{n}")
            pc = window_means(tag, col)
            m, lo, hi = et.paired_boot([pc[w] - po[w] for w in sorted(po)])
            diffs.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        lines.append(f"  {tag or 'all':<12}" + "".join(f"{c:>11}" for c in cells) + "".join(f"{d:>30}" for d in diffs))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--table", default=str(NEW_TABLE))
    r = sub.add_parser("report")
    r.add_argument(
        "--text-out",
        required=True,
        help="the text run (eval_tag_control.py --table eval_sets/tag_control_text), scored",
    )
    r.add_argument(
        "--oracle-out",
        required=True,
        help="the oracle run (eval_tag_control.py --table eval_sets/tag_control_oracle), scored",
    )
    r.add_argument("--new-out", default=None, help="the run of `table`'s requests, scored")
    r.add_argument("--report", required=True)
    r.add_argument(
        "--model", default="earlier AMT-Tag (2,766 steps)", help="the model the runs come from (text of the report)"
    )
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if args.cmd == "table":
        cmd_table(args)
        return
    text = report(Path(args.text_out), Path(args.oracle_out), Path(args.new_out) if args.new_out else None, args.model)
    Path(args.report).write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")


if __name__ == "__main__":
    main()
