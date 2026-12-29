"""Classifier-free guidance (CFG) on the tag prefix, for AMT-Tag at inference. Nothing is retrained.

At every sampled token the model runs twice, on the same body: once after the request's prefix (cond) and once after
the unconditional prefix (uncond, by default the task-only prompt: all 12 slots NA, the prompt of the 15% task-only
training examples). The two logit vectors are combined as

    logits = l_uncond + scale * (l_cond - l_uncond)

and then sampled exactly as drumgen.ar.sampling does (temperature, position mask, top-p, multinomial with the same CPU
generator). scale 1 is the cond model alone (plain AMT-Tag), scale 0 the uncond model alone; MIDI-LLM (arXiv 2511.03942,
§4.2.3 and §5) uses this form with the task-only prompt as uncond, scale ~3 from scratch and 7+ for infilling.

Both prefixes are 12 ids long, so the two rows run as one batch of 2 with one KV cache and no padding; after the
prefix both rows get the same tokens (flag, injected accompaniment, sampled drums).

``generate_drums_cfg`` is ``drumgen.ar.sampling.generate_drums`` in anticipate mode, line for line, with the two-row
stepper and the combination step added; ``start_ticks`` / ``prefix_drums`` (overlap-and-continue, generate.py
--continue-bars and listen_song.py) force the same tokens into both rows. Not supported (AMT-Tag does not use them):
concat mode, eos (AMT has none).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from anticipation import ops

from drumgen.amt import tag_tokens as tt
from drumgen.ar.sampling import SampleConfig, _mask_for_position, _nucleus
from drumgen.ar.vocab import ANTICIPATE, CONTROL_OFFSET, DRUM_INSTR, REST, TIME_OFFSET, VOCAB_SIZE, note_instrument
from drumgen.data.sequence import build_inference_prefix, extract_drum_events


class _PairStepper:
    """``sampling._Stepper`` for two rows (cond, uncond) that share every token after their prefixes."""

    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self.cache = None

    @torch.no_grad()
    def feed(self, ids: list[int], ids_uncond: list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        ids_uncond = ids if ids_uncond is None else ids_uncond
        if len(ids_uncond) != len(ids):
            raise ValueError("the cond and uncond rows must stay the same length")
        x = torch.tensor([ids, ids_uncond], device=self.device)
        out = self.model(input_ids=x, past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        last = out.logits[:, -1].float()
        return last[0], last[1]


def combine(l_cond: torch.Tensor, l_uncond: torch.Tensor, scale: float) -> torch.Tensor:
    return l_uncond + scale * (l_cond - l_uncond)


@torch.no_grad()
def generate_drums_cfg(
    model,
    cond_ids: list[int],
    uncond_ids: list[int],
    controls: list[int],
    end_ticks: int,
    cfg: SampleConfig,
    scale: float,
    backbone,
    info: dict | None = None,
    prefix_drums: list[int] | None = None,
) -> tuple[list[int], list[int]]:
    """Sample a drum part with CFG between two prefixes; returns (sorted drum events, AMT body). As in the shared
    sampler, ``end_ticks`` is only where sampling stops; generate_body passes generate.stop_ticks.
    ``prefix_drums``: known drum events before ``cfg.start_ticks``, forced as the shared sampler forces them."""
    if cfg.mode != "anticipate":
        raise ValueError("CFG is implemented for anticipate mode only")
    if prefix_drums and cfg.start_ticks <= 0:
        raise ValueError("prefix_drums requires start_ticks > 0")
    if prefix_drums:
        prefix_drums = ops.sort(prefix_drums)
        if any(t - TIME_OFFSET >= cfg.start_ticks for t in prefix_drums[0::3]):
            raise ValueError("every prefix drum onset must be before start_ticks")
        if any(note_instrument(n) != DRUM_INSTR for n in prefix_drums[2::3]):
            raise ValueError("prefix_drums must contain only drum events")
    if cfg.allow_eos and backbone.eos_id is not None:
        raise ValueError("CFG sampling has no eos step: use a backbone without eos (AMT) or allow_eos=False")
    if len(cond_ids) != tt.N_PREFIX or len(uncond_ids) != tt.N_PREFIX:
        raise ValueError(f"both prefixes must be {tt.N_PREFIX} ids")
    gen = torch.Generator(device="cpu")
    if cfg.seed is not None:
        gen.manual_seed(cfg.seed)

    offset = backbone.offset  # AMT id -> model id
    stepper = _PairStepper(model)
    l_c, l_u = stepper.feed(
        build_inference_prefix(cond_ids, "anticipate", offset), build_inference_prefix(uncond_ids, "anticipate", offset)
    )
    ctrl = ops.sort([t + CONTROL_OFFSET for t in controls])
    ctrl_triplets = [ctrl[i : i + 3] for i in range(0, len(ctrl), 3)]
    body = [ANTICIPATE]
    ci = 0
    current_time = 0
    n_events = 0

    def fits(n_new: int) -> bool:
        return cfg.max_midi_tokens is None or len(body) + n_new <= cfg.max_midi_tokens

    reason: str | None = None
    if (
        cfg.start_ticks > 0
    ):  # as in sampling.generate_drums: the known prefix (or REST padding), controls interleaved as usual
        forced = ops.pad(prefix_drums or [], end_time=cfg.start_ticks)
        for i in range(0, len(forced), 3):
            trip = forced[i : i + 3]
            t = trip[0] - TIME_OFFSET
            pending = []
            while ci < len(ctrl_triplets) and (ctrl_triplets[ci][0] - CONTROL_OFFSET) - cfg.delta_ticks <= t:
                pending.extend(ctrl_triplets[ci])
                ci += 1
            if not fits(len(pending) + 3):
                reason = "max_midi_tokens"
                break
            body.extend(pending + trip)
            l_c, l_u = stepper.feed([x + offset for x in pending + trip])
        current_time = cfg.start_ticks

    while reason is None and n_events < cfg.max_events:
        pending: list[int] = []
        while ci < len(ctrl_triplets) and (ctrl_triplets[ci][0] - CONTROL_OFFSET) - cfg.delta_ticks <= current_time:
            pending.extend(ctrl_triplets[ci])
            ci += 1
        if not fits(len(pending) + 3):
            reason = "max_midi_tokens"
            break
        if pending:
            body.extend(pending)
            l_c, l_u = stepper.feed([t + offset for t in pending])

        triplet: list[int] = []
        stop = False
        for pos in range(3):
            logits = combine(l_c, l_u, scale)
            amt_logits = logits[offset : offset + VOCAB_SIZE] / max(cfg.temperature, 1e-5)
            masked = _mask_for_position(amt_logits, pos, current_time, cfg)
            masked = _nucleus(masked, cfg.top_p)
            probs = F.softmax(masked, dim=-1).cpu()
            tok = int(torch.multinomial(probs, 1, generator=gen))
            if pos == 0 and tok - TIME_OFFSET >= end_ticks:
                stop, reason = True, "end"
                break
            triplet.append(tok)
            l_c, l_u = stepper.feed([tok + offset])
        if stop:
            break
        body.extend(triplet)
        current_time = triplet[0] - TIME_OFFSET
        if triplet[2] != REST:
            n_events += 1

    if info is not None:
        info["stop"] = reason or "max_events"
    return extract_drum_events(body), body
