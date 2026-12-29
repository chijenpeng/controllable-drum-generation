"""Checks on the written files, independently of the build.

Per split file (validation.jsonl, train.jsonl), rebuilt untagged set vs relabelled set:
  - the same number of lines, every line ends in "\n" and parses as JSON with `tags` as its last key;
  - on every line the bytes before ',"tags":' are equal, so only `tags` differs;
  - the new tags are valid (drumgen.data.tags): keys among the 8 drum tags and genre, none starting with "_", values in
    the allowed sets with their types (int for crashes / density / fills / intensity, str for the rest), keys in sorted
    order; genre equals the old genre (present exactly when the old line has one);
  - sha256 of every file; the relabelled files must equal ``v2tags_sha256`` of configs/data/amt_baseline_inputs.json
    (the untagged files are compared too, for information: build_v2tags.py explains why their tags differ);
  - each tag's value distribution and None (absent) rate.
Writes SHA256SUMS into both data folders and <log-dir>/check_summary.json.

Usage, from the repository root:
  python scripts/data/check_v2tags.py --data data/processed
"""

import sys

sys.dont_write_bytecode = True
import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from itertools import zip_longest  # noqa: E402
from pathlib import Path  # noqa: E402

from drumgen.data.build import KNOWN_GENRES  # noqa: E402
from drumgen.paths import CONFIGS, REPO_ROOT  # noqa: E402

OUT_BASE, OUT_V2 = "gigamidi22k_4bar_untagged", "gigamidi22k_4bar_v2tags"
FILES = {"validation.jsonl": "gigamidi_val300_4bar_untagged", "train.jsonl": "gigamidi20k_4bar_untagged"}
INT_KEYS = ("crashes", "density", "fills", "intensity")
TAG_KEYS = ("crashes", "density", "feel", "fills", "groove", "intensity", "subdivision", "timekeeper")
TAGS_SEP = b',"tags":'


def contract() -> dict:
    genres = set(KNOWN_GENRES)
    assert len(genres) == 16, genres
    return {
        "crashes": {1, 2, 3},
        "density": {1, 2, 3, 4, 5},
        "fills": {1, 2, 3},
        "intensity": {1, 2, 3, 4, 5},
        "feel": {"normal", "half-time"},
        "groove": {"straight", "shuffle", "swing", "triplet"},
        "subdivision": {"quarter", "8th", "16th"},
        "timekeeper": {"hihat", "open_hh", "ride", "crash", "tom", "none"},
        "genre": genres,
    }


def check_file(fname: str, data: Path, spec: dict) -> dict:
    pa, pb = data / OUT_BASE / fname, data / OUT_V2 / fname
    ha, hb = hashlib.sha256(), hashlib.sha256()
    bad: dict[str, list] = {}
    dist = {k: Counter() for k in spec}
    n = changed = no_drum_tag = 0

    def fail(kind: str, i: int, note=None):
        bad.setdefault(kind, [])
        if len(bad[kind]) < 5:
            bad[kind].append([i, note])
        bad[kind + " (count)"] = bad.get(kind + " (count)", 0) + 1

    with open(pa, "rb") as fa, open(pb, "rb") as fb:
        for i, (a, b) in enumerate(zip_longest(fa, fb), 1):
            if a is None or b is None:
                fail("line counts differ", i)
                break
            ha.update(a)
            hb.update(b)
            n += 1
            if not (a.endswith(b"}\n") and b.endswith(b"}\n")):
                fail("line end", i)
                continue
            ka, kb = a.rfind(TAGS_SEP), b.rfind(TAGS_SEP)
            if ka < 0 or ka != kb or a[:ka] != b[:kb]:
                fail("bytes before tags differ", i)
                continue
            d = json.loads(b)
            if list(d)[-1] != "tags":
                fail("tags is not the last key", i)
            new = d["tags"]
            old = json.loads(a[ka + len(TAGS_SEP) : -2])
            if json.dumps(new, separators=(",", ":")).encode() != b[kb + len(TAGS_SEP) : -2]:
                fail("tags bytes are not the compact dump", i)
            changed += old != new
            if list(new) != sorted(new):
                fail("tag keys not sorted", i, list(new))
            for k, v in new.items():
                if k not in spec or k.startswith("_"):
                    fail("key outside the contract", i, k)
                elif (type(v) is not int) if k in INT_KEYS else (type(v) is not str):
                    fail("value type", i, [k, v])
                elif v not in spec[k]:
                    fail("value outside the contract", i, [k, v])
            if old.get("genre") != new.get("genre"):
                fail("genre differs from the untagged set", i, [old.get("genre"), new.get("genre")])
            for k in spec:
                dist[k][new.get(k)] += 1  # None = key absent
            no_drum_tag += not any(k in new for k in TAG_KEYS)
    return {
        "lines": n,
        "lines_with_tags_changed": changed,
        "windows_without_any_drum_tag": no_drum_tag,
        "violations": bad,
        "sha256": {f"{OUT_BASE}/{fname}": ha.hexdigest(), f"{OUT_V2}/{fname}": hb.hexdigest()},
        "distribution": {
            k: {
                "none_rate": round(c[None] / max(1, n), 4),
                "values": {str(v): c[v] for v in sorted((x for x in c if x is not None), key=str)},
                "none": c[None],
            }
            for k, c in dist.items()
        },
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="datasets/processed (holds gigamidi22k_4bar_{untagged,v2tags}/)")
    ap.add_argument("--files", nargs="+", default=list(FILES), choices=list(FILES))
    ap.add_argument("--log-dir", default=str(REPO_ROOT / "runs" / "data_prep"))
    args = ap.parse_args()
    data, spec = Path(args.data), contract()
    manifest = json.loads((CONFIGS / "data" / "amt_baseline_inputs.json").read_text(encoding="utf-8"))
    t0 = time.time()
    res = {}
    for fname in args.files:
        r = check_file(fname, data, spec)
        want = manifest["datasets"][FILES[fname]]
        r["untagged_sha256_matches_manifest"] = r["sha256"][f"{OUT_BASE}/{fname}"] == want["sha256"][fname]
        r["v2tags_sha256_matches_manifest"] = r["sha256"][f"{OUT_V2}/{fname}"] == want["v2tags_sha256"]
        r["ok"] = r["v2tags_sha256_matches_manifest"] and not r["violations"]
        res[fname] = r
        print(
            f"{fname}: {r['lines']:,} lines, ok={r['ok']}, v2tags sha256 = manifest: "
            f"{r['v2tags_sha256_matches_manifest']}, violations: {r['violations'] or 'none'}, "
            f"tags changed on {r['lines_with_tags_changed']:,} lines, "
            f"no drum tag on {r['windows_without_any_drum_tag']:,}",
            flush=True,
        )
        for k, dd in r["distribution"].items():
            print(f"  {k:12s} None {dd['none_rate']:7.2%}  {dd['values']}")
    for folder in (OUT_BASE, OUT_V2):  # SHA256SUMS lists every .jsonl in the folder (sha256sum -c format)
        lines = []
        for p in sorted((data / folder).glob("*.jsonl")):
            key = f"{folder}/{p.name}"
            h = next((r["sha256"][key] for r in res.values() if key in r["sha256"]), None)
            if h is None:
                h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {p.name}\n")
        (data / folder / "SHA256SUMS").write_bytes("".join(lines).encode())
    res["wall_s"] = round(time.time() - t0, 1)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "check_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"wall {res['wall_s']} s; wrote SHA256SUMS in both folders and {log_dir / 'check_summary.json'}")


if __name__ == "__main__":
    main()
