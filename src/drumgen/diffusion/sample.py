"""Iterative samplers over the (step, articulation) grid, all starting from all-MASK.

All four share the model call, the per-position prediction rule and the reveal budget: after step k of K, a fraction
cos(pi/2 * k/K) of the initially masked positions is still masked (K = 1 reveals everything at once).
  one_pass    K = 1.
  random      reveal a uniformly random subset of the masked positions.
  confidence  MaskGIT: reveal the masked positions with the highest max(p, 1-p).
  balanced    per articulation: split that articulation's budget into positives and negatives in the proportion of
              the predicted positives among its masked positions, then reveal the most confident of each group.
              Never reads gold hit counts.
Revealed positions are never changed. ``known`` (mask, hit, vel, off) pre-reveals gold positions (inpainting).

Options (the defaults leave the basic sampler unchanged):
  quota_rounding  balanced only: how the per-articulation positive quota budget * (predicted positive share) becomes an
                  integer. round (default) | stochastic (floor + Bernoulli(frac)) | carry (the rounding residual of an
                  articulation is added to its next round's quota).
  field_guidance  {tag field: g}: logits += g * (l_full - l_{field = NULL}) with every other field fixed in both passes
                  (one extra forward per field; g = 0 off). All-tag CFG (guidance_scale = s) is the special case
                  "all fields at once" with g = s - 1; both can be combined (field terms are added to the CFG logits).
  logit_bias      [A] added to the hit logits (after guidance) before sampling: post-hoc count calibration.
  stop_after      sample() argument, [B] ints: window b stops revealing after stop_after[b] rounds (the loop ends when
                  all are done); used to cache sampler-aligned intermediate states for training.
  self_cond       models built with ModelConfig.self_cond get their own previous-round hit probabilities (unguided,
                  conditional logits, zeroed on cells that are visible) as extra input; False = feed nothing (ablation).
  remask_n        models with the remask head: after every round 2..K-1 the remask_n committed (non-gold) cells with
                  the lowest predicted correctness g are turned back to MASK (same forward, no extra NFE). The round's
                  reveal budget is raised by the remasked count per articulation, so the schedule (cells still masked
                  after round k) is unchanged.
  trace           sample() argument, a list: gets one dict of [B,A] tensors per balanced round
                  (budget, expected_pos, n_pos) to audit the quotas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from drumgen.diffusion.data import TAG_FIELDS, A, T
from drumgen.diffusion.model import OFF, MaskedDrumModel

SAMPLERS = ("one_pass", "random", "confidence", "balanced")
ROUNDINGS = ("round", "stochastic", "carry")


@dataclass
class SampleConfig:
    sampler: str = "balanced"
    steps: int = 8  # K (ignored by one_pass, which is K = 1)
    hit_rule: str = "sample"  # sample | threshold
    vel_rule: str = "argmax"  # argmax | sample (also used for the offset)
    guidance_scale: float = 1.0  # 1.0 = off; else uncond + s * (cond - uncond) with all-NULL tags as uncond
    seed: int = 0
    quota_rounding: str = "round"  # round | stochastic | carry (balanced sampler)
    field_guidance: dict = field(default_factory=dict)  # {tag field: g}, see the module docstring
    logit_bias: tuple | None = None  # [A] added to the hit logits
    self_cond: bool = True  # feed the previous round's prediction (only used when the model has sc_in)
    remask_n: int = 0  # committed cells re-masked per window per round (needs the remask head); 0 = off


def parse_field_guidance(text: str | None) -> dict:
    """'crashes=2,fills=2' -> {'crashes': 2.0, 'fills': 2.0}, validated against the tag fields."""
    out = {}
    for part in filter(None, (text or "").split(",")):
        k, v = part.split("=")
        assert k in TAG_FIELDS, f"unknown tag field {k!r}"
        out[k] = float(v)
    return out


def _top(score: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Bool mask of the n highest entries along the last dim (n broadcasts over the leading dims); -inf never wins."""
    rank = score.argsort(dim=-1, descending=True, stable=True).argsort(dim=-1, stable=True)
    return (rank < n.unsqueeze(-1)) & torch.isfinite(score)


def _quota(expected: torch.Tensor, rounding: str, carry: torch.Tensor | None, gen) -> torch.Tensor:
    """Float positive quota [B,A] -> integer quota."""
    if rounding == "stochastic":
        fl = expected.floor()
        return (
            fl + (torch.rand(expected.shape, generator=gen, device=expected.device) < (expected - fl)).float()
        ).long()
    if rounding == "carry":
        return torch.round(expected + carry).long()
    return torch.round(expected).long()


def _balanced_select(
    p, hit_pred, masked, budget, rounding: str = "round", carry=None, gen=None, trace: list | None = None
):
    """masked/hit_pred/p [B,T,A]; budget [B,A] -> bool [B,T,A]. ``carry`` [B,A] is updated in place (rounding ==
    carry)."""
    pos, neg = masked & (hit_pred == 1), masked & (hit_pred == 0)
    pos_av, neg_av = pos.sum(1), neg.sum(1)
    expected = budget * pos_av / masked.sum(1).clamp(min=1)
    n_pos = torch.minimum(_quota(expected, rounding, carry, gen), pos_av)
    n_neg = torch.minimum(budget - n_pos, neg_av)
    n_pos = torch.minimum(budget - n_neg, pos_av)  # a short group hands its share to the other one
    if rounding == "carry":
        carry.copy_((carry + expected - n_pos).clamp(-2, 2))
    if trace is not None:
        trace.append({"budget": budget.cpu(), "expected_pos": expected.cpu(), "n_pos": n_pos.cpu()})
    neg_inf = torch.full_like(p, -math.inf)
    s_pos = torch.where(pos, p, neg_inf).transpose(1, 2)
    s_neg = torch.where(neg, 1 - p, neg_inf).transpose(1, 2)
    return (_top(s_pos, n_pos) | _top(s_neg, n_neg)).transpose(1, 2)


def _fwd(model, state, vel, off, acc, tags, beat_s, prev_p=None, want_g: bool = False):
    """Model call; optional keyword arguments are only passed when used (plain callables keep working)."""
    kw = {**({"prev_p": prev_p} if prev_p is not None else {}), **({"want_remask": True} if want_g else {})}
    return model(state, vel, off, acc, tags, beat_s, **kw)


def _logits_ex(model, state, vel, off, acc, tags, beat_s, cfg: SampleConfig, prev_p=None, want_g: bool = False):
    """Conditional logits with all-tag CFG and field-specific guidance applied -> (hit, vel, off, cond hit logits, g or
    None)."""
    out = _fwd(model, state, vel, off, acc, tags, beat_s, prev_p, want_g)
    cond = hl, vl, ol = out[:3]
    g = out[3] if want_g else None
    cond_hit = hl
    if cfg.guidance_scale != 1.0:
        ul, uv, uo = _fwd(model, state, vel, off, acc, torch.zeros_like(tags), beat_s, prev_p)
        s = cfg.guidance_scale
        hl, vl, ol = ul + s * (hl - ul), uv + s * (vl - uv), uo + s * (ol - uo)
    if cfg.field_guidance:
        add = [torch.zeros_like(x) for x in (hl, vl, ol)]
        for name, g in cfg.field_guidance.items():
            if g == 0:
                continue
            t = tags.clone()
            t[:, TAG_FIELDS.index(name)] = 0
            nl = _fwd(model, state, vel, off, acc, t, beat_s, prev_p)
            for a, b, n in zip(add, cond, nl):
                a += g * (b - n)
        hl, vl, ol = (x + a for x, a in zip((hl, vl, ol), add))
    return hl, vl, ol, cond_hit, g


def _logits(*args, **kw):
    """(hit, vel, off) of _logits_ex."""
    return _logits_ex(*args, **kw)[:3]


@torch.no_grad()
def sample(
    model: MaskedDrumModel,
    batch: dict,
    cfg: SampleConfig,
    known: tuple | None = None,
    stop_after: torch.Tensor | None = None,
    trace: list | None = None,
) -> dict:
    """batch: device tensors from data.to_device (uses acc, tags, beat_s). known: optional (mask [B,T,A] bool,
    hit, vel, off) with the gold values to keep. Returns {"hit", "vel", "off"} int64 [B,T,A] (vel/off 0 where no hit)
    and "known" (bool [B,T,A], all True unless stop_after is given)."""
    assert cfg.sampler in SAMPLERS and cfg.hit_rule in ("sample", "threshold") and cfg.vel_rule in ("argmax", "sample")
    assert cfg.quota_rounding in ROUNDINGS
    was_training = model.training
    model.eval()
    acc, tags, beat_s = batch["acc"], batch["tags"], batch["beat_s"]
    B, dev = acc.shape[0], acc.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(cfg.seed)
    hit = torch.zeros(B, T, A, dtype=torch.long, device=dev)
    vel, off = torch.zeros_like(hit), torch.zeros_like(hit)
    kn = torch.zeros(B, T, A, dtype=torch.bool, device=dev)
    if known is not None:
        kn = known[0].clone()
        hit, vel, off = (torch.where(kn, k.long(), z) for k, z in zip(known[1:], (hit, vel, off)))
    n0_art = (~kn).sum(1)  # [B, A] initially masked per articulation
    n0 = n0_art.sum(1)  # [B]
    carry = torch.zeros(B, A, device=dev)
    bias = None if cfg.logit_bias is None else torch.tensor(cfg.logit_bias, dtype=torch.float32, device=dev)
    K = 1 if cfg.sampler == "one_pass" else cfg.steps
    use_sc = cfg.self_cond and getattr(model, "sc_in", None) is not None
    prev = None
    if cfg.remask_n:
        assert getattr(model, "rm_head", None) is not None, "remask_n > 0 needs a model with the remask head"
    gold_known = kn.clone()
    for k in range(1, K + 1):
        if stop_after is not None and k > int(stop_after.max()):
            break
        keep = 0.0 if k == K else math.cos(math.pi / 2 * k / K)  # fraction of the initial masks that stays masked
        state = torch.where(kn, OFF + hit, torch.zeros_like(hit))
        do_rm = bool(cfg.remask_n) and 2 <= k <= K - 1 and stop_after is None
        hl, vl, ol, cond_hit, g = _logits_ex(model, state, vel, off, acc, tags, beat_s, cfg, prev, do_rm)
        if use_sc:
            prev = torch.sigmoid(cond_hit.float())
        if bias is not None:
            hl = hl.float() + bias
        p = torch.sigmoid(hl.float())
        hp = torch.bernoulli(p, generator=gen).long() if cfg.hit_rule == "sample" else (p > 0.5).long()
        vp, op = (_pick(x.float(), cfg.vel_rule, gen) for x in (vl, ol))
        masked = ~kn
        rm = None  # cells to put back to MASK after this round's reveal
        if do_rm:
            committed = kn & ~gold_known
            rm = _top(
                torch.where(committed, -g.float(), torch.full_like(hl.float(), -math.inf)).flatten(1),
                torch.full((B,), cfg.remask_n, device=dev),
            ).view(B, T, A)
        n_rm_art = rm.sum(1) if rm is not None else 0
        if cfg.sampler == "balanced":
            budget = (masked.sum(1) - torch.round(n0_art * keep).long() + n_rm_art).clamp(min=0)
            budget = torch.minimum(budget, masked.sum(1))
            sel = _balanced_select(p, hp, masked, budget, cfg.quota_rounding, carry, gen, trace)
        else:
            n = (
                masked.flatten(1).sum(1)
                - torch.round(n0 * keep).long()
                + (rm.flatten(1).sum(1) if rm is not None else 0)
            ).clamp(min=0)
            if cfg.sampler == "random":
                score = torch.rand(B, T, A, generator=gen, device=dev)
            else:  # confidence (one_pass reveals all, any score works)
                score = torch.maximum(p, 1 - p)
            sel = _top(torch.where(masked, score, torch.full_like(score, -math.inf)).flatten(1), n).view(B, T, A)
        if stop_after is not None:
            sel = sel & (k <= stop_after).view(B, 1, 1)
        hit = torch.where(sel, hp, hit)
        vel = torch.where(sel, vp * hp, vel)
        off = torch.where(sel, op * hp, off)
        kn = kn | sel
        if rm is not None:
            kn = kn & ~rm
            hit, vel, off = (torch.where(rm, torch.zeros_like(x), x) for x in (hit, vel, off))
            if prev is not None:
                prev = prev * (~rm)
    if stop_after is None:
        assert kn.all(), "sampler left masked positions"
    model.train(was_training)
    return {"hit": hit, "vel": vel, "off": off, "known": kn}


def _pick(logits: torch.Tensor, rule: str, gen) -> torch.Tensor:
    if rule == "argmax":
        return logits.argmax(-1)
    flat = torch.softmax(logits, -1).view(-1, logits.shape[-1])
    return torch.multinomial(flat, 1, generator=gen).view(logits.shape[:-1])
