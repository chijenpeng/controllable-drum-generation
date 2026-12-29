"""Train the masked drum-grid model (src/drumgen/diffusion/). Single GPU: pick it with CUDA_VISIBLE_DEVICES.

    CUDA_VISIBLE_DEVICES=0 python scripts/diffusion/train.py --config configs/diffusion/masked_v0.yaml [--resume] \\
        [--set train.steps=1000 ...]

Writes <output_dir>/{best.pt,last.pt,train_log.jsonl,summary.json}. best.pt = lowest validation masked-hit loss.

Optional config keys:
  init_from: <ckpt>        start from these weights (model only; optimizer and step counter are fresh, i.e. a new
                           warmup + cosine schedule). FiLM parameters missing from the checkpoint stay
                           identity-initialised.
  align: {frac, rounds, ckpt}   sampler-aligned training states from a frozen model (see diffusion/loss.py)
  val_subset: {split_file, which}   validate (and pick best.pt) on the songs of val_song_split.json[which] only
  train.film_lr_mult       lr multiplier of the FiLM / conditioning parameters
  train.grad_accum         split each batch into this many micro-batches (gradient accumulation; same effective batch)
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
import yaml
from torch.utils.data import DataLoader, Subset

from drumgen.data.drum_kit import ARTICULATIONS
from drumgen.diffusion.data import ShardDataset, to_device
from drumgen.diffusion.eval_split import load_split
from drumgen.diffusion.loss import art_pos_weights, training_loss
from drumgen.diffusion.model import MaskedDrumModel, ModelConfig, init_from_checkpoint, load_checkpoint


def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(open(path))
    for o in overrides:
        key, val = o.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(val)
    return cfg


def lr_at(step: int, c: dict) -> float:
    if step < c["warmup"]:
        return c["lr"] * (step + 1) / c["warmup"]
    prog = min(1.0, (step - c["warmup"]) / max(1, c["steps"] - c["warmup"]))
    return c["lr"] * (c["min_lr_ratio"] + (1 - c["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * prog)))


def batches(ds, bs: int, workers: int, seed: int, start_step: int):
    """Endless shuffled batches; epoch e is seeded with seed + e (after a resume the epoch restarts at its
    beginning)."""
    per_epoch = max(1, len(ds) // bs)
    epoch = start_step // per_epoch
    while True:
        g = torch.Generator().manual_seed(seed + epoch)
        dl = DataLoader(
            ds,
            bs,
            shuffle=True,
            drop_last=True,
            num_workers=workers,
            generator=g,
            persistent_workers=False,
            pin_memory=torch.cuda.is_available(),
        )
        yield from dl
        epoch += 1


@torch.no_grad()
def evaluate(model, val_dl, cfg, device, use_bf16) -> dict:
    """Masked losses on a fixed validation subset with fixed masks and no tag dropout."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(1234)
    sums, n, tp, pred, gold = {"loss": 0.0, "hit": 0.0, "vel": 0.0, "off": 0.0}, 0, 0, 0, 0
    has_sc = getattr(model, "sc_in", None) is not None
    sums0 = {"loss": 0.0, "hit": 0.0, "vel": 0.0, "off": 0.0}
    for batch in val_dl:
        with torch.autocast(device.type, torch.bfloat16, enabled=use_bf16):
            g0 = gen.get_state()
            _, st = training_loss(model, to_device(batch, device), cfg, gen, train=False)
            if has_sc:  # same masks / windows without the self-conditioning input
                g1 = gen.get_state()
                gen.set_state(g0)
                _, st0 = training_loss(model, to_device(batch, device), cfg, gen, train=False, sc_mode="off")
                gen.set_state(g1)
                for k in sums0:
                    sums0[k] += st0[k].item()
        for k in sums:
            sums[k] += st[k].item()
        n += 1
        tp, pred, gold = tp + st["tp"], pred + st["pred"], gold + st["gold"]
    model.train()
    res = {f"val_{k}": v / max(n, 1) for k, v in sums.items()}
    if has_sc:
        res.update({f"val_{k}_nosc": v / max(n, 1) for k, v in sums0.items()})
    res["val_precision"] = (tp / pred.clamp(min=1)).tolist()
    res["val_recall"] = (tp / gold.clamp(min=1)).tolist()
    res["val_gold"] = gold.tolist()
    return res


def save(path: Path, model, opt, step: int, best: float, cfg: dict) -> None:
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best, "cfg": cfg}, path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/diffusion/masked_v0.yaml")
    ap.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VAL", help="override config values, e.g. train.steps=200"
    )
    ap.add_argument("--resume", action="store_true", help="continue from <output_dir>/last.pt if it exists")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    tc = cfg["train"]
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    use_bf16 = bool(tc["bf16"]) and device.type == "cuda"
    if device.type == "cuda" and os.environ.get(
        "MASKED_MEM_CAP_GB"
    ):  # shared GPU: this process cannot allocate more than the cap
        torch.cuda.set_per_process_memory_fraction(
            float(os.environ["MASKED_MEM_CAP_GB"]) * 2**30 / torch.cuda.get_device_properties(0).total_memory
        )
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    train_ds = ShardDataset(cfg["data_dir"], cfg["train_split"])
    val_ds = ShardDataset(cfg["val_data_dir"] or cfg["data_dir"], cfg["val_split"])
    if cfg.get("val_subset"):
        vs = cfg["val_subset"]
        val_ds = Subset(val_ds, load_split(vs["split_file"], vs["which"])["windows"][: tc["eval_windows"]])
    else:
        val_ds = Subset(val_ds, range(min(len(val_ds), tc["eval_windows"])))
    val_dl = DataLoader(val_ds, tc["batch_size"], shuffle=False, num_workers=0)
    print(f"train windows {len(train_ds)}  val windows {len(val_ds)}  device {device}  bf16 {use_bf16}", flush=True)

    if cfg["loss"].get(
        "pos_weight_art"
    ):  # 'logitadj': per-articulation positive weights (+ the sampler bias that undoes them)
        n_rate = min(len(train_ds), 30000)
        rates = np.mean(
            [train_ds[i]["hit"].numpy().mean((0,)) for i in range(0, len(train_ds), len(train_ds) // n_rate)][:n_rate],
            0,
        )
        w = art_pos_weights(rates, cfg["loss"].get("pos_weight_clip", 8.0), cfg["loss"].get("pos_weight_exp", 0.5))
        cfg["loss"]["pos_weight"] = w
        (out / "logit_bias.json").write_text(json.dumps([-math.log(x) for x in w]))
        print("per-articulation pos_weight", [round(x, 2) for x in w], flush=True)
    model = MaskedDrumModel(ModelConfig(**cfg["model"])).to(device)
    print(f"parameters: {model.n_params():,} ({model.n_params() / 1e6:.2f} M)", flush=True)
    if cfg.get("init_from") and not (args.resume and (out / "last.pt").exists()):
        missing = init_from_checkpoint(model, cfg["init_from"], device)
        print(
            f"initialised from {cfg['init_from']} ({len(missing)} new parameter tensors: FiLM / conditioning)",
            flush=True,
        )
    frozen = None
    if cfg.get("align"):
        frozen, _ = load_checkpoint(cfg["align"]["ckpt"], device)
        for p in frozen.parameters():
            p.requires_grad_(False)
        print(
            f"sampler-aligned states from frozen {cfg['align']['ckpt']} "
            f"(frac {cfg['align']['frac']}, rounds {cfg['align']['rounds']})",
            flush=True,
        )
    is_film = lambda n: ".film." in n or n.startswith(("cond_mlp.", "sc_in."))  # noqa: E731  (new zero-init parameters: lr x film_lr_mult)
    groups = []
    for film in (False, True):
        for dec in (True, False):
            ps = [
                p for n, p in model.named_parameters() if is_film(n) == film and (p.ndim >= 2 and "emb" not in n) == dec
            ]
            if ps:
                groups.append(
                    {
                        "params": ps,
                        "weight_decay": tc["weight_decay"] if dec else 0.0,
                        "lr_mult": tc.get("film_lr_mult", 1.0) if film else 1.0,
                    }
                )
    opt = torch.optim.AdamW(groups, lr=tc["lr"], betas=(0.9, 0.95))
    step, best = 0, float("inf")
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device, weights_only=True)
        missing = [k for k in ("opt", "step", "best") if k not in ck]
        if missing:
            raise SystemExit(
                f"{out / 'last.pt'} cannot be resumed: it has no {', '.join(missing)}. "
                "Released checkpoints hold weights "
                "and config only; resume needs a last.pt written by this trainer. To train on from released weights, "
                "leave --resume off and set init_from=<model.pt> with a new output_dir."
            )
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
        print(f"resumed from step {step} (best val hit loss {best:.4f})", flush=True)

    gen = torch.Generator(device=device).manual_seed(tc["seed"] + step)
    data = batches(train_ds, tc["batch_size"], tc["num_workers"], tc["seed"], step)
    log = open(out / "train_log.jsonl", "a")
    acc = {"loss": 0.0, "hit": 0.0, "vel": 0.0, "off": 0.0}
    t_log, n_acc = time.time(), 0
    t_start = t_log
    model.train()
    while step < tc["steps"]:
        batch = to_device(next(data), device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc) * g.get("lr_mult", 1.0)
        opt.zero_grad(set_to_none=True)
        accum = tc.get("grad_accum", 1)  # micro-batches of batch_size / accum (same effective batch; saves memory)
        st = None
        for mb in ({k: v.chunk(accum)[i] for k, v in batch.items()} for i in range(accum)):
            with torch.autocast(device.type, torch.bfloat16, enabled=use_bf16):
                loss, st_i = training_loss(model, mb, cfg, gen, frozen=frozen)
            (loss / accum).backward()
            st = st_i if st is None else {k: st[k] + st_i[k] for k in st}
        if accum > 1:
            st = {k: v / accum if k in ("loss", "hit", "vel", "off") else v for k, v in st.items()}
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        opt.step()
        step += 1
        for k in acc:
            acc[k] += st[k].item()
        n_acc += 1
        if step % tc["log_every"] == 0 or step == tc["steps"]:
            rec = {
                "step": step,
                "elapsed_s": time.time() - t_start,
                "lr": opt.param_groups[0]["lr"],
                "grad_norm": float(gnorm),
                "s_per_step": (time.time() - t_log) / n_acc,
                **{k: v / n_acc for k, v in acc.items()},
            }
            if device.type == "cuda":
                rec["max_mem_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"), log.flush()
            acc, t_log, n_acc = dict.fromkeys(acc, 0.0), time.time(), 0
        if step % tc["eval_every"] == 0 or step == tc["steps"]:
            ev = evaluate(model, val_dl, cfg, device, use_bf16)
            pr = {
                a.name: [round(p, 2), round(r, 2)]
                for a, p, r, g in zip(ARTICULATIONS, ev["val_precision"], ev["val_recall"], ev["val_gold"])
                if g > 0
            }
            print(json.dumps({"step": step, **{k: v for k, v in ev.items() if not isinstance(v, list)}}), flush=True)
            print("  val masked-position precision/recall @0.5:", json.dumps(pr), flush=True)
            log.write(json.dumps({"step": step, **ev}) + "\n"), log.flush()
            if ev["val_hit"] < best:
                best = ev["val_hit"]
                save(out / "best.pt", model, opt, step, best, cfg)
        if step % tc["save_every"] == 0 or step == tc["steps"]:
            save(out / "last.pt", model, opt, step, best, cfg)
    summary = {"steps": step, "best_val_hit": best, "params": model.n_params()}
    if device.type == "cuda":
        summary["max_mem_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
