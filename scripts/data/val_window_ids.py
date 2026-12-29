"""Fingerprint of the windows that run_training evaluates on: the first N lines of a validation.jsonl (default 1,000,
= limit_eval in configs/amt/amt_tag.yaml and in the MIDI-LLM 4-bar config).

    python scripts/data/val_window_ids.py <validation.jsonl> [--n 1000]

Prints how many windows and songs the first N lines hold, the first and last window, and the sha256 of the lines
"song_id start end" (start and end in seconds, 3 decimals). Tags are left out, so two builds of the same windows with
different labels give the same hash. Reads the file only; standard library only, so it runs on any Python 3.
"""

import argparse
import hashlib
import json


def window_ids(path: str, n: int) -> list:
    ids = []
    with open(path, "rb") as f:
        for line in f:
            if len(ids) == n:
                break
            d = json.loads(line)
            ids.append(f"{d['song_id']} {float(d['start']):.3f} {float(d['end']):.3f}")
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", help="validation.jsonl of a 4-bar build")
    ap.add_argument("--n", type=int, default=1000, help="number of leading windows (limit_eval)")
    args = ap.parse_args()
    ids = window_ids(args.jsonl, args.n)
    digest = hashlib.sha256("".join(i + "\n" for i in ids).encode("ascii")).hexdigest()
    print(f"windows {len(ids)}, songs {len({i.split()[0] for i in ids})}")
    print(f"first   {ids[0]}")
    print(f"last    {ids[-1]}")
    print(f"sha256  {digest}")


if __name__ == "__main__":
    main()
