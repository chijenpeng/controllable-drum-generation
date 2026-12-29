#!/usr/bin/env python
"""Train the PRISM-style remask (correctness) head of a masked drum model; the backbone stays frozen.

    CUDA_VISIBLE_DEVICES=1 python scripts/diffusion/train_remask.py --config configs/diffusion/masked_v1_cont.yaml \
        --set init_from=<film2 last.pt> output_dir=<dir> model.film=true remask.steps=4000

Per step: a batch is rolled out with the frozen backbone's own balanced sampler (K = remask.rounds, stopped after a
uniformly drawn 1..K-1 rounds; diffusion/loss.py aligned_states), so the committed cells are exactly the model's own
samples. The head sees the resulting state (committed + still-masked cells) and predicts for every committed cell
whether its sampled hit value equals gold (label = sampled == gold; wrong cells weighted remask.w_wrong). Writes
<output_dir>/{last.pt,log.jsonl,summary.json}; last.pt is a normal checkpoint (model config has remask=true) that
scripts/diffusion/eval.py / control_eval.py load; use --remask-n there. Validation (tune songs, fixed rollouts): BCE,
AUROC of "this committed cell is wrong" from -g, and the wrong-cell rate among the remask.probe_n lowest-g cells per
window vs. the base rate among all committed cells.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from drumgen.diffusion.data import ShardDataset, to_device
from drumgen.diffusion.eval_split import load_split
from drumgen.diffusion.loss import aligned_states, drop_tags
from drumgen.diffusion.model import OFF, MaskedDrumModel, ModelConfig, init_from_checkpoint
from drumgen.diffusion.train import batches, load_config


def remask_batch(model, batch: dict, tags, rounds: int, gen=None):
    """Roll out the backbone sampler and score the committed cells -> (g logits, committed bool, wrong bool), all
    [B,T,A]."""
    state, v, o, still_masked = aligned_states(model, batch, tags, rounds, gen)
    out = model(state, v, o, batch["acc"], tags, batch["beat_s"], want_remask=True)
    committed = ~still_masked
    wrong = committed & ((state - OFF) != batch["hit"])
    return out[3].float(), committed, wrong


def remask_loss(g, committed, wrong, w_wrong: float):
    w = committed.float() * (1 + (w_wrong - 1) * wrong.float())
    bce = F.binary_cross_entropy_with_logits(g, (~wrong).float(), reduction="none")
    return (bce * w).sum() / w.sum().clamp(min=1)


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """P(score of a random positive > score of a random negative), ties half (rank-sum)."""
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1 = int(positive.sum())
    n0 = len(score) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def evaluate(model, val_dl, rounds: int, w_wrong: float, probe_n: int, device) -> dict:
    gen = torch.Generator(device=device).manual_seed(4321)
    sc, wr, bce, nb, top_wrong, top_n = [], [], 0.0, 0, 0, 0
    for batch in val_dl:
        b = to_device(batch, device)
        g, com, wrong = remask_batch(model, b, b["tags"], rounds, gen)
        bce += remask_loss(g, com, wrong, w_wrong).item()
        nb += 1
        sc.append((-g[com]).cpu().numpy()), wr.append(wrong[com].cpu().numpy())
        low = torch.where(com, g, torch.full_like(g, math.inf)).flatten(1).topk(probe_n, largest=False).indices
        top_wrong += wrong.flatten(1).gather(1, low).sum().item()
        top_n += low.numel()
    sc, wr = np.concatenate(sc), np.concatenate(wr)
    return {
        "val_bce": bce / max(nb, 1),
        "val_auroc_wrong": auroc(sc, wr),
        "val_wrong_rate_all": float(wr.mean()),
        "val_wrong_rate_lowest_g": top_wrong / max(top_n, 1),
        "val_n_committed": int(len(wr)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/diffusion/masked_v1_cont.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    rc = {
        "steps": 4000,
        "lr": 1.0e-3,
        "warmup": 100,
        "rounds": 8,
        "w_wrong": 4.0,
        "probe_n": 32,
        "accum": 8,
        "eval_every": 1000,
        "val_windows": 600,
        **cfg.get("remask", {}),
    }
    tc = cfg["train"]
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cuda" and os.environ.get("MASKED_MEM_CAP_GB"):
        torch.cuda.set_per_process_memory_fraction(
            float(os.environ["MASKED_MEM_CAP_GB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
    torch.manual_seed(tc["seed"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    train_ds = ShardDataset(cfg["data_dir"], cfg["train_split"])
    val_ds = ShardDataset(cfg["val_data_dir"] or cfg["data_dir"], cfg["val_split"])
    vs = cfg["val_subset"]
    val_ds = Subset(val_ds, load_split(vs["split_file"], vs["which"])["windows"][: rc["val_windows"]])
    val_dl = DataLoader(val_ds, max(1, tc["batch_size"] // rc["accum"]), shuffle=False, num_workers=0)
    model = MaskedDrumModel(ModelConfig(**{**cfg["model"], "remask": True})).to(device)
    missing = init_from_checkpoint(model, cfg["init_from"], device)
    print(
        f"initialised from {cfg['init_from']}; new tensors: {len(missing)}; parameters {model.n_params():,}", flush=True
    )
    for n, p in model.named_parameters():
        p.requires_grad_(n.startswith("rm_"))
    train_params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable (remask head): {sum(p.numel() for p in train_params):,}", flush=True)
    opt = torch.optim.AdamW(train_params, lr=rc["lr"], betas=(0.9, 0.95), weight_decay=0.01)
    gen = torch.Generator(device=device).manual_seed(tc["seed"])
    data = batches(train_ds, tc["batch_size"], tc["num_workers"], tc["seed"], 0)
    log = open(out / "log.jsonl", "a")
    model.eval()  # frozen backbone without dropout; only the head block trains
    model.rm_block.train()
    t0, acc, n_acc = time.time(), 0.0, 0
    for step in range(1, rc["steps"] + 1):
        lr = (
            rc["lr"]
            * min(1.0, step / rc["warmup"])
            * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / rc["steps"])))
        )
        for g_ in opt.param_groups:
            g_["lr"] = lr
        batch = to_device(next(data), device)
        opt.zero_grad(set_to_none=True)
        for i in range(rc["accum"]):
            mb = {k: v.chunk(rc["accum"])[i] for k, v in batch.items()}
            tags = drop_tags(mb["tags"], cfg["tags"]["p_drop_all"], cfg["tags"]["p_drop_field"], gen)
            with torch.autocast(device.type, torch.bfloat16, enabled=bool(tc["bf16"]) and device.type == "cuda"):
                g, com, wrong = remask_batch(model, mb, tags, rc["rounds"], gen)
            loss = remask_loss(g, com, wrong, rc["w_wrong"])
            (loss / rc["accum"]).backward()
            acc += loss.item() / rc["accum"]
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        n_acc += 1
        if step % 50 == 0:
            rec = {"step": step, "elapsed_s": time.time() - t0, "lr": lr, "loss": acc / n_acc}
            print(json.dumps(rec), flush=True), log.write(json.dumps(rec) + "\n"), log.flush()
            acc, n_acc = 0.0, 0
        if step % rc["eval_every"] == 0 or step == rc["steps"]:
            with torch.autocast(device.type, torch.bfloat16, enabled=bool(tc["bf16"]) and device.type == "cuda"):
                ev = evaluate(model, val_dl, rc["rounds"], rc["w_wrong"], rc["probe_n"], device)
            (
                print(json.dumps({"step": step, **ev}), flush=True),
                log.write(json.dumps({"step": step, **ev}) + "\n"),
                log.flush(),
            )
            torch.save(
                {"model": model.state_dict(), "step": step, "cfg": {**cfg, "model": {**cfg["model"], "remask": True}}},
                out / "last.pt",
            )
    (out / "summary.json").write_text(
        json.dumps({"steps": rc["steps"], "final": ev, "backbone_ckpt": cfg["init_from"]}, indent=2)
    )


if __name__ == "__main__":
    main()
