"""Conditional drum sampling with anticipated controls.

The sampler mirrors the training format (:mod:`drumgen.data.sequence`):
it feeds the prompt and the ``ANTICIPATE`` flag, then alternates between

* injecting every control triplet whose onset is within ``DELTA`` of the
  current time (the model "sees the future" of the other instruments), and
* sampling one drum triplet ``(time, duration, note)`` token by token.

Logits are constrained the same way the AMT sampler does: each position of a
triplet may only produce tokens of its type, times never go backwards, and
notes are restricted to the drum instrument (plus ``REST``).  The loop stops
when the sampled onset reaches ``end_ticks``, when the model emits eos, or
when ``max_events`` drum events have been produced.

The backbone (:mod:`drumgen.ar.backbone`) decides whether a text prompt is
fed, how AMT ids are shifted into the model's vocabulary, and whether an eos
token exists.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from anticipation import ops

from drumgen.ar.backbone import Backbone
from drumgen.ar.vocab import (
    ANTICIPATE,
    AUTOREGRESS,
    CONTROL_OFFSET,
    DELTA_TICKS,
    DRUM_INSTR,
    DUR_OFFSET,
    MAX_DUR,
    MAX_PITCH,
    MAX_TIME,
    NOTE_OFFSET,
    REST,
    SEPARATOR,
    TIME_OFFSET,
    TIME_RESOLUTION,
    VOCAB_SIZE,
    note_instrument,
)
from drumgen.data import drum_kit
from drumgen.data.sequence import build_inference_prefix, extract_drum_events
from drumgen.midillm.backbone import MIDI_LLM


@dataclass
class SampleConfig:
    top_p: float = 0.98
    temperature: float = 1.0
    max_events: int = 600
    delta_ticks: int = DELTA_TICKS
    fixed_duration: int | None = None  # force every drum duration (ticks); None = sample it
    allow_eos: bool = True
    seed: int | None = None
    kit: bool = False  # restrict drum notes to the 88 kit ids
    start_ticks: int = 0  # infilling: force REST padding up to here, then sample drums from this time
    mode: str = "anticipate"  # must match the training format: "anticipate" or "concat"
    # stop before the AMT part (mode flag + controls + drums) would exceed this many tokens;
    # required for models with learned positions (AMT: 1024)
    max_midi_tokens: int | None = None


_DRUM_NOTE_LO = NOTE_OFFSET + DRUM_INSTR * MAX_PITCH
_DRUM_NOTE_HI = _DRUM_NOTE_LO + MAX_PITCH


def _mask_for_position(logits: torch.Tensor, pos: int, current_time: int, cfg: SampleConfig) -> torch.Tensor:
    """Restrict AMT-space ``logits`` (length VOCAB_SIZE) to tokens valid at ``pos``."""
    mask = torch.full_like(logits, float("-inf"))
    if pos == 0:
        lo = TIME_OFFSET + current_time
        mask[lo : TIME_OFFSET + MAX_TIME] = 0
    elif pos == 1:
        if cfg.fixed_duration is not None:
            mask[DUR_OFFSET + cfg.fixed_duration] = 0
        else:
            mask[DUR_OFFSET : DUR_OFFSET + MAX_DUR] = 0
    else:
        if cfg.kit:
            mask[_DRUM_NOTE_LO : _DRUM_NOTE_LO + drum_kit.N_KIT_IDS] = 0
        else:
            mask[_DRUM_NOTE_LO:_DRUM_NOTE_HI] = 0
        mask[REST] = 0
    return logits + mask


def _nucleus(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, idx = torch.sort(logits, descending=True)
    cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove = cum > top_p
    remove[1:] = remove[:-1].clone()
    remove[0] = False
    logits = logits.clone()
    logits[idx[remove]] = float("-inf")
    return logits


class _Stepper:
    """Feeds tokens incrementally through the model with a KV cache."""

    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self.cache = None
        self.last_logits: torch.Tensor | None = None

    @torch.no_grad()
    def feed(self, ids: list[int]) -> torch.Tensor:
        x = torch.tensor([ids], device=self.device)
        out = self.model(input_ids=x, past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        self.last_logits = out.logits[0, -1].float()
        return self.last_logits


def stop_ticks(end_ticks: int, bpm: float) -> int:
    """Onset (10 ms ticks) at which sampling should stop: half a 16th note before the window end.

    ``generate_drums`` stops at the first sampled onset >= its ``end_ticks`` argument.  A window is cut at
    ``round(end * 100) - round(start * 100)`` ticks with the bar line kept, but ``Segment.end_ticks`` rounds the
    difference, so in ~11% of windows the final bar line falls on ``end_ticks - 1``.  Models without eos then place
    the next bar's downbeat there, the sampler accepts it (it is < ``end_ticks``) and the model piles hits on that
    tick until the token budget runs out.  A hit within the last half 16th belongs to the next bar on the labeller's
    grid, so sampling stops there.  Windows are whole bars at the
    constant tempo ``bpm``, so a 16th is ``60 / bpm / 4`` s.  Pass the result as ``generate_drums``' ``end_ticks``;
    the window length (``duration_s``) is unchanged.
    """
    if not bpm > 0:
        raise ValueError(f"bpm must be positive, got {bpm!r}")
    return math.ceil(round(end_ticks - TIME_RESOLUTION * 60 / bpm / 8, 6))


@torch.no_grad()
def generate_drums(
    model,
    tokenizer,
    prompt: str,
    controls: list[int],
    end_ticks: int,
    cfg: SampleConfig | None = None,
    *,
    prefix_drums: list[int] | None = None,
    return_body: bool = False,
    backbone: Backbone = MIDI_LLM,
    info: dict | None = None,
) -> list[int] | tuple[list[int], list[int]]:
    """Sample a drum part conditioned on ``prompt`` and non-drum ``controls``.

    ``controls`` are AMT events (not control-shifted) relative to time 0;
    ``end_ticks`` is the length of the window in 10 ms ticks.  Returns sorted
    drum events (and the raw AMT body when ``return_body``).  For
    overlap-and-continue inference, ``prefix_drums`` supplies known drum
    events before ``cfg.start_ticks``.  They are interleaved with anticipated
    controls exactly like training events and generation starts at the
    boundary instead of padding the prefix with REST-only events.
    Backbones without a text prompt ignore ``tokenizer`` and ``prompt``.
    If ``info`` is given, ``info["stop"]`` records why sampling ended: ``"end"``,
    ``"eos"``, ``"max_events"`` or ``"max_midi_tokens"``.
    """
    cfg = cfg or SampleConfig()
    gen = torch.Generator(device="cpu")
    if cfg.seed is not None:
        gen.manual_seed(cfg.seed)

    prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"] if backbone.text_prompt else []
    offset = backbone.offset  # AMT id -> model id
    stepper = _Stepper(model)
    if cfg.mode == "concat":
        # training format: AUTOREGRESS, all controls as plain events, a SEPARATOR triplet, then the drums
        head = ops.sort(list(controls)) + [SEPARATOR] * 3
        logits = stepper.feed(build_inference_prefix(prompt_ids, "concat", offset) + [t + offset for t in head])
        ctrl_triplets: list[list[int]] = []
        body: list[int] = [AUTOREGRESS]
    elif cfg.mode == "anticipate":
        logits = stepper.feed(build_inference_prefix(prompt_ids, "anticipate", offset))
        ctrl = ops.sort([t + CONTROL_OFFSET for t in controls])
        ctrl_triplets = [ctrl[i : i + 3] for i in range(0, len(ctrl), 3)]
        body = [ANTICIPATE]
    else:
        raise ValueError(f"unknown mode {cfg.mode!r}")
    ci = 0
    current_time = 0
    n_events = 0

    if cfg.max_midi_tokens is not None and cfg.mode != "anticipate":
        raise ValueError("max_midi_tokens counts the interleaved AMT part; it is supported only in anticipate mode")

    def fits(n_new: int) -> bool:
        return cfg.max_midi_tokens is None or len(body) + n_new <= cfg.max_midi_tokens

    reason: str | None = None  # why sampling stopped; None while it continues

    if prefix_drums and cfg.mode != "anticipate":
        raise ValueError("prefix_drums is currently supported only in anticipate mode")
    if prefix_drums and cfg.start_ticks <= 0:
        raise ValueError("prefix_drums requires start_ticks > 0")
    if prefix_drums:
        prefix_drums = ops.sort(prefix_drums)
        if any(t - TIME_OFFSET >= cfg.start_ticks for t in prefix_drums[0::3]):
            raise ValueError("every prefix drum onset must be before start_ticks")
        if any(note_instrument(n) != DRUM_INSTR for n in prefix_drums[2::3]):
            raise ValueError("prefix_drums must contain only drum events")

    if cfg.start_ticks > 0:
        # Force the known prefix (or training-time REST padding for legacy
        # infilling) and interleave controls under the same anticipation rule.
        forced = ops.pad(prefix_drums or [], end_time=cfg.start_ticks)
        forced_triplets = [forced[i : i + 3] for i in range(0, len(forced), 3)]
        for trip in forced_triplets:
            t = trip[0] - TIME_OFFSET
            pending = []
            while ci < len(ctrl_triplets) and (ctrl_triplets[ci][0] - CONTROL_OFFSET) - cfg.delta_ticks <= t:
                pending.extend(ctrl_triplets[ci])
                ci += 1
            if not fits(len(pending) + 3):
                reason = "max_midi_tokens"
                break
            body.extend(pending + trip)
            logits = stepper.feed([x + offset for x in pending + trip])
        current_time = cfg.start_ticks

    while reason is None and n_events < cfg.max_events:
        # inject every control whose onset is within delta of the current time
        pending: list[int] = []
        while ci < len(ctrl_triplets) and (ctrl_triplets[ci][0] - CONTROL_OFFSET) - cfg.delta_ticks <= current_time:
            pending.extend(ctrl_triplets[ci])
            ci += 1
        if not fits(len(pending) + 3):  # the controls plus one more drum triplet must fit
            reason = "max_midi_tokens"
            break
        if pending:
            body.extend(pending)
            logits = stepper.feed([t + offset for t in pending])

        triplet: list[int] = []
        stop = False
        for pos in range(3):
            amt_logits = logits[offset : offset + VOCAB_SIZE] / max(cfg.temperature, 1e-5)
            if pos == 0 and cfg.allow_eos and backbone.eos_id is not None and n_events > 0:
                eos_logit = logits[backbone.eos_id] / max(cfg.temperature, 1e-5)
            else:
                eos_logit = None
            masked = _mask_for_position(amt_logits, pos, current_time, cfg)
            if eos_logit is not None:
                masked = torch.cat([masked, eos_logit.view(1)])  # index VOCAB_SIZE == eos
            masked = _nucleus(masked, cfg.top_p)
            probs = F.softmax(masked, dim=-1).cpu()
            tok = int(torch.multinomial(probs, 1, generator=gen))
            if eos_logit is not None and tok == VOCAB_SIZE:
                stop, reason = True, "eos"
                break
            if pos == 0 and tok - TIME_OFFSET >= end_ticks:
                stop, reason = True, "end"
                break
            triplet.append(tok)
            logits = stepper.feed([tok + offset])
        if stop:
            break
        body.extend(triplet)
        current_time = triplet[0] - TIME_OFFSET
        if triplet[2] != REST:
            n_events += 1

    if info is not None:
        info["stop"] = reason or "max_events"
    drums = extract_drum_events(body)
    return (drums, body) if return_body else drums


def drums_from_body(body: list[int]) -> list[int]:
    """Convenience wrapper (kept for symmetry with training-side helpers)."""
    return extract_drum_events([t for t in body if t < SEPARATOR or t >= CONTROL_OFFSET])
