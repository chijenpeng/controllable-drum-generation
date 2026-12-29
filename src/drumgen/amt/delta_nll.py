"""Delta-NLL check for an AMT-Tag adapter: is the real drum part more likely under its own tags than under wrong ones?

No sampling. For each window the reference drums are scored as mean NLL per drum token (the unit of the training
eval loss) under these requests:
- ``full``: the window's own structured prompt, every field true (what the training eval reads);
- ``task_only``: only the task field, so all 11 slots are NA;
- for each of the 8 tags with a true value: the tag set to each other value, and the tag left out (``<tag>=NA``).
  Value sets are those of drumgen.data.tags, except fills = {1, 3} (reported as binary). Requesting timekeeper=none
  also leaves subdivision out, as drumgen.eval.control_eval does.
A window's requests differ only in the 12 prefix ids; the music tokens and the scored positions are the same, so every
difference is paired. Per tag (windows whose true value is in the value set):
- ``d_wrong``: mean over the other values of NLL(value) - NLL(true); > 0 means the true tags make the drums likelier;
- ``win_rate``: share of (window, other value) pairs with NLL(value) > NLL(true);
- ``top1``: share of windows where the true value has the lowest NLL among the values (chance = 1/L; ``majority``
  = share of the most common true value, what always preferring that value would score);
- ``d_na``: NLL(tag left out) - NLL(true).
Means carry 95% CIs from resampling songs (metrics.song_bootstrap).

Run from the repository root (GPU); eval_quality.py calls ``run`` on its windows:
    python scripts/amt/delta_nll.py --adapter checkpoints/amt_tag \
        --windows runs/amt_tag/reference_match/windows.json --out runs/amt_tag/reference_match/delta_nll
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import tag_tokens as tt
from drumgen.amt.generate import request_prompt
from drumgen.data.dataset import AugmentConfig, LazySegments, SegmentDataset
from drumgen.data.sequence import build_training_sequence
from drumgen.eval.metrics import song_bootstrap
from drumgen.paths import CONFIGS

log = logging.getLogger("delta_nll")
IGNORE = -100
#: Values compared per tag: all valid values, except fills (binary in 4-bar windows).
VALUES = {**tt.TAG_VALUES, "fills": (1, 3)}


def requests_for(seg) -> list[tuple[str, str | None, object, str]]:
    """(name, tag, value, prompt) for one window. The true value of a tag is the ``full`` request."""
    reqs = [("full", None, None, request_prompt(seg)), ("task_only", None, None, request_prompt(seg, task_only=True))]
    for tag in tt.TAGS:
        true = seg.tags.get(tag)
        if true is None or true not in VALUES[tag]:
            continue
        for v in VALUES[tag]:
            if v == true:
                continue
            drop = ("subdivision",) if (tag == "timekeeper" and v == "none") else ()
            reqs.append((f"{tag}={v}", tag, v, request_prompt(seg, {tag: v}, drop)))
        reqs.append((f"{tag}=NA", tag, None, request_prompt(seg, drop=(tag,))))
    return reqs


def sequence(seg, prompt: str, cfg) -> tuple[list[int], list[int]]:
    """input_ids, labels exactly as the training eval builds them (dataset.py:228-247, train=False)."""
    prompt_ids = amt_backbone.PrefixTokenizer()(prompt)["input_ids"]
    controls = [t for i in sorted(seg.controls) for t in seg.controls[i]]
    ids, labels = build_training_sequence(
        prompt_ids,
        seg.drums,
        controls,
        seg.end_ticks,
        mode=cfg.mode,
        eos_id=None,
        offset=amt_backbone.AMT_TAG.offset,
        max_midi_tokens=cfg.max_midi_tokens,
    )
    return ids[: cfg.max_length], labels[: cfg.max_length]


def check_sequence(seg, cfg) -> None:
    """The ``full`` sequence must equal the training eval's item for this window (SegmentDataset, train=False)."""
    aug = AugmentConfig(
        instr_drop_prob=cfg.instr_drop_prob,
        attr_drop_prob=cfg.attr_drop_prob,
        task_only_prob=cfg.task_only_prob,
        prompt_style=cfg.prompt_style,
        mode=cfg.mode,
        max_length=cfg.max_length,
        backbone=cfg.backbone,
        append_eos=cfg.append_eos,
        max_midi_tokens=cfg.max_midi_tokens,
    )
    item = SegmentDataset([seg], amt_backbone.PrefixTokenizer(), aug, seed=cfg.seed, train=False)[0]
    ids, labels = sequence(seg, request_prompt(seg), cfg)
    if item["input_ids"] != ids or item["labels"] != labels:
        raise AssertionError("the full-prompt sequence differs from the training eval's")


def score(model, seqs: list[tuple[list[int], list[int]]], batch_size: int) -> list[tuple[float, int]]:
    """(summed NLL, scored tokens) per sequence. A window's sequences all have the same length (no padding)."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    out: list[tuple[float, int]] = []
    with torch.inference_mode():
        for b in range(0, len(seqs), batch_size):
            chunk = seqs[b : b + batch_size]
            if len({len(ids) for ids, _ in chunk}) != 1:
                raise AssertionError("sequences of one window must have one length")
            ids = torch.tensor([s[0] for s in chunk], device=device)
            lab = torch.tensor([s[1] for s in chunk], device=device)
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits
            for i in range(len(chunk)):
                y = lab[i, 1:]
                m = y != IGNORE
                ce = F.cross_entropy(logits[i, :-1][m].float(), y[m], reduction="sum")
                out.append((float(ce), int(m.sum())))
    return out


def check_loss(model, seq: tuple[list[int], list[int]], got: float) -> float:
    """Our per-token NLL must match the model's own loss (the HF shift-by-one mean) on the same sequence."""
    import torch

    device = next(model.parameters()).device
    with torch.inference_mode():
        ids = torch.tensor([seq[0]], device=device)
        loss = float(
            model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=torch.tensor([seq[1]], device=device)).loss
        )
    if abs(loss - got) > 1e-3:
        raise AssertionError(f"per-token NLL {got:.6f} != model loss {loss:.6f}")
    return loss


def summarize(rows: list[dict]) -> dict:
    def boot(rs: list[dict], key: str) -> dict:
        mean, lo, hi = song_bootstrap(rs, key)
        return {"mean": mean, "ci95": [lo, hi]}

    full = [{"song_id": r["song_id"], "v": r["nll"]["full"]} for r in rows]
    gap = [{"song_id": r["song_id"], "v": r["nll"]["task_only"] - r["nll"]["full"]} for r in rows]
    out: dict = {
        "n_windows": len(rows),
        "n_songs": len({r["song_id"] for r in rows}),
        "nll_full": boot(full, "v"),
        "nll_task_only": boot([{"song_id": r["song_id"], "v": r["nll"]["task_only"]} for r in rows], "v"),
        "d_task_only": boot(gap, "v"),
        "tags": {},
    }
    for tag in tt.TAGS:
        per = []
        trues = []
        for r in rows:
            true = r["true"].get(tag)
            if true is None or true not in VALUES[tag]:
                continue
            nll_true = r["nll"]["full"]
            others = {v: r["nll"][f"{tag}={v}"] for v in VALUES[tag] if v != true}
            best = min([(nll_true, 0, true)] + [(n, 1, v) for v, n in others.items()])[2]  # ties go to the true value
            per.append(
                {
                    "song_id": r["song_id"],
                    "d_wrong": sum(others.values()) / len(others) - nll_true,
                    "win_rate": sum(n > nll_true for n in others.values()) / len(others),
                    "top1": float(best == true),
                    "d_na": r["nll"][f"{tag}=NA"] - nll_true,
                }
            )
            trues.append(true)
        if not per:
            continue
        counts = Counter(trues)
        out["tags"][tag] = {
            "n_windows": len(per),
            "values": list(VALUES[tag]),
            "true_counts": {str(k): v for k, v in counts.most_common()},
            "chance": 1 / len(VALUES[tag]),
            "majority": counts.most_common(1)[0][1] / len(per),
            **{k: boot(per, k) for k in ("d_wrong", "win_rate", "top1", "d_na")},
        }
    return out


def run(model, cfg, segs, indices: list[int], out_dir, batch_size: int = 8, check: bool = True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for n, idx in enumerate(indices):
        seg = segs[idx]
        if check and n < 2:
            check_sequence(seg, cfg)
        reqs = requests_for(seg)
        seqs = [sequence(seg, prompt, cfg) for _, _, _, prompt in reqs]
        scored = score(model, seqs, batch_size)
        nll = {name: s / c for (name, _, _, _), (s, c) in zip(reqs, scored)}
        if check and n < 2:
            check_loss(model, seqs[0], nll["full"])
        rows.append(
            {
                "index": idx,
                "song_id": seg.song_id,
                "start": seg.start,
                "n_tokens": scored[0][1],
                "true": {t: seg.tags.get(t) for t in tt.TAGS},
                "nll": nll,
            }
        )
        if (n + 1) % 10 == 0 or n + 1 == len(indices):
            log.info("delta_nll %d/%d windows (%.0fs)", n + 1, len(indices), time.time() - t0)
    with open(out / "rows.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    summary = summarize(rows)
    summary["seconds"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--config", default=str(CONFIGS / "amt" / "amt_tag.yaml"))
    ap.add_argument("--segments", default=None, help="default: the windows file's segments")
    ap.add_argument("--windows", required=True, help="windows.json from eval_quality.py")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from drumgen.ar.train import TrainConfig

    win = json.loads(Path(args.windows).read_text(encoding="utf-8"))
    cfg = TrainConfig.from_yaml(args.config, {"dtype": args.dtype})
    model = amt_backbone.load_amt_tag_adapter(args.adapter, cfg, args.device)
    segs = LazySegments.from_file(args.segments or win["segments"])
    summary = run(model, cfg, segs, [w["index"] for w in win["windows"]], args.out, args.batch_size)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
