"""Training corruption (shared-level cosine masking, tag dropout) and the masked loss."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from drumgen.diffusion.data import A, T
from drumgen.diffusion.model import OFF, MaskedDrumModel
from drumgen.diffusion.sample import SampleConfig, sample


def _rand(*shape, like: torch.Tensor, gen=None, normal: bool = False) -> torch.Tensor:
    f = torch.randn if normal else torch.rand
    return f(*shape, generator=gen, device=like.device)


def art_pos_weights(rates, clip: float = 8.0, exponent: float = 0.5) -> list[float]:
    """Per-articulation positive-class weights w_a = clip((max rate / rate_a) ** exponent, 1, clip) (articulations
    without any hit: 1).
    Training with them shifts the optimal hit logit of articulation a by +log w_a, so the sampler must add -log w_a
    (``logit_bias``) to get calibrated probabilities back (balanced-sampler quotas read the predicted positive
    share)."""
    r = torch.as_tensor(rates, dtype=torch.float64)
    w = torch.where(r > 0, (r.max() / r.clamp(min=1e-12)) ** exponent, torch.ones_like(r)).clamp(1.0, clip)
    return [float(x) for x in w]


def sample_mask(hit: torch.Tensor, p_full: float = 0.10, jitter: float = 0.1, gen=None) -> torch.Tensor:
    """Bool [B,T,A], True = masked. One corruption level t~U(0,1) per window -> cosine ratio; each articulation gets
    its own ratio = clip(ratio + N(0, jitter)); each (step, articulation) is masked independently with it. With
    probability p_full the whole window is masked (what inference starts from). At least one position is masked."""
    B = hit.shape[0]
    ratio = torch.cos(math.pi / 2 * _rand(B, like=hit, gen=gen))
    ratio_a = (ratio[:, None] + jitter * _rand(B, A, like=hit, gen=gen, normal=True)).clamp(0, 1)
    mask = _rand(B, T, A, like=hit, gen=gen) < ratio_a[:, None, :]
    mask = mask | (_rand(B, like=hit, gen=gen) < p_full)[:, None, None]
    flat = mask.view(B, -1)
    empty = ~flat.any(1)
    pick = (_rand(B, like=hit, gen=gen) * T * A).long().clamp(max=T * A - 1)
    flat[empty, pick[empty]] = True
    return mask


def drop_tags(tags: torch.Tensor, p_all: float = 0.10, p_field: float = 0.05, gen=None) -> torch.Tensor:
    """Classifier-free-guidance training: all tags -> NULL (0) with p_all, plus each field with p_field."""
    drop = (_rand(*tags.shape, like=tags, gen=gen) < p_field) | (_rand(tags.shape[0], 1, like=tags, gen=gen) < p_all)
    return tags.masked_fill(drop, 0)


def masked_loss(
    out,
    hit,
    vel,
    off,
    mask,
    pos_weight: float = 1.0,
    w_vel: float = 1.0,
    w_off: float = 1.0,
    label_smoothing: float = 0.0,
):
    """hit: BCE on masked positions; velocity / offset: CE on masked positions whose gold hit = 1.
    Returns (total, stats); stats hold detached scalars plus per-articulation tp / predicted / gold counts [A]."""
    hl, vl, ol = (o.float() for o in out)
    m = mask.float()
    pw = torch.tensor(pos_weight, device=hl.device)
    bce = F.binary_cross_entropy_with_logits(hl, hit.float(), pos_weight=pw, reduction="none")
    l_hit = (bce * m).sum() / m.sum().clamp(min=1)
    g = mask & (hit == 1)
    ng = g.sum().clamp(min=1)
    l_vel = F.cross_entropy(vl[g], vel[g], reduction="sum", label_smoothing=label_smoothing) / ng
    l_off = F.cross_entropy(ol[g], off[g], reduction="sum", label_smoothing=label_smoothing) / ng
    total = l_hit + w_vel * l_vel + w_off * l_off
    pred = (hl > 0) & mask
    stats = {
        "loss": total.detach(),
        "hit": l_hit.detach(),
        "vel": l_vel.detach(),
        "off": l_off.detach(),
        "tp": (pred & g).sum((0, 1)),
        "pred": pred.sum((0, 1)),
        "gold": g.sum((0, 1)),
        "n_masked": mask.sum(),
    }
    return total, stats


def aligned_states(frozen: MaskedDrumModel, batch: dict, tags: torch.Tensor, k_rounds: int, gen=None):
    """Sampler-aligned training states: roll the frozen model's balanced sampler (K = k_rounds) on the batch (its own
    tags, hence the tag dropout of this step) and stop each window after a uniformly drawn 1..K-1 rounds. Returns
    (state [B,T,A], vel_in, off_in, mask) where visible cells carry the *sampled* values and mask = still-masked
    cells."""
    B = tags.shape[0]
    stop = torch.randint(1, k_rounds, (B,), generator=gen, device=tags.device)
    seed = int(torch.randint(0, 2**31 - 1, (1,), generator=gen, device=tags.device))
    sub = {"acc": batch["acc"], "beat_s": batch["beat_s"], "tags": tags}
    out = sample(frozen, sub, SampleConfig("balanced", k_rounds, seed=seed), stop_after=stop)
    kn = out["known"]
    return torch.where(kn, OFF + out["hit"], torch.zeros_like(out["hit"])), out["vel"], out["off"], ~kn


def self_cond_input(model: MaskedDrumModel, state, vel, off, batch: dict, tags, p: float | None, gen=None):
    """Self-conditioning input of one training step: prev_p [B,T,A] = the model's own (no-grad) hit probabilities on the
    SAME
    corrupted input for a random fraction ``p`` of the windows (0 for the rest = 'no previous prediction'); p None = all
    windows."""
    B = state.shape[0]
    sel = torch.ones(B, dtype=torch.bool, device=state.device) if p is None else _rand(B, like=state, gen=gen) < p
    idx = sel.nonzero().squeeze(1)
    prev = torch.zeros(state.shape, dtype=torch.float32, device=state.device)
    if len(idx):
        with torch.no_grad():
            h0 = model(state[idx], vel[idx], off[idx], batch["acc"][idx], tags[idx], batch["beat_s"][idx])[0]
        prev[idx] = torch.sigmoid(h0.float())
    return prev


def training_loss(
    model: MaskedDrumModel,
    batch: dict,
    cfg: dict,
    gen=None,
    train: bool = True,
    frozen: MaskedDrumModel | None = None,
    sc_mode: str | None = None,
):
    """Corrupt one device batch (see data.to_device) and compute the loss. cfg: the yaml sections masking / tags / loss
    (and optionally ``align``: {frac, rounds}; with ``frozen`` set, the first ``frac`` of the windows of a training
    batch
    use sampler-aligned states from the frozen model instead of the random corruption; targets are always gold)."""
    hit, vel, off = batch["hit"], batch["vel"], batch["off"]
    mk, tg = cfg["masking"], cfg["tags"]
    mask = sample_mask(hit, mk["p_full"], mk["ratio_jitter"], gen)
    tags = drop_tags(batch["tags"], tg["p_drop_all"], tg["p_drop_field"], gen) if train else batch["tags"]
    state = torch.where(mask, torch.zeros_like(hit), OFF + hit)
    vel_in, off_in = vel, off
    al = cfg.get("align")
    n_al = int(round(hit.shape[0] * al["frac"])) if (al and train and frozen is not None) else 0
    if n_al:
        sub = {k: batch[k][:n_al] for k in ("acc", "beat_s")}
        st, v, o, m = aligned_states(frozen, sub, tags[:n_al], al["rounds"], gen)
        state = torch.cat([st, state[n_al:]])
        vel_in, off_in = torch.cat([v, vel[n_al:]]), torch.cat([o, off[n_al:]])
        mask = torch.cat([m, mask[n_al:]])
    prev = None
    if (
        getattr(model, "sc_in", None) is not None and sc_mode != "off"
    ):  # sc_mode: None = train: random half, eval: all; off | all
        p = cfg["train"].get("self_cond_p", 0.5) if (train and sc_mode is None) else None
        prev = self_cond_input(model, state, vel_in, off_in, batch, tags, p, gen)
    out = model(
        state, vel_in, off_in, batch["acc"], tags, batch["beat_s"], **({} if prev is None else {"prev_p": prev})
    )
    ls = cfg["loss"]
    return masked_loss(
        out,
        hit,
        vel,
        off,
        mask,
        ls["pos_weight"],
        ls["w_vel"],
        ls["w_off"],
        ls.get("label_smoothing", 0.0) if train else 0.0,
    )
