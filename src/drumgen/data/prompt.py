"""Structured text prompts.

MIDI-LLM was fine-tuned with a fixed system prefix followed by a caption and a
trailing space, then the MIDI tokens.  We keep the same shape but replace the
caption with a compact JSON object (as MIDI-LLM's TheoryTab downstream model
does).  Optional attributes are dropped at random during training so the model
can be conditioned on any subset at inference, and a small fraction of examples
carry only the task field to support classifier-free guidance.
"""

from __future__ import annotations

import json
import random

SYSTEM_PREFIX = (
    "You are a world-class drummer. Write a drum track for the given music according to the following description: "
)
TASK_GENERATE = "generate drums"


def format_prompt(
    *,
    task: str = TASK_GENERATE,
    tempo: float | None = None,
    time_signature: str | None = None,
    instruments: list[str] | None = None,
    tags: dict[str, int | str] | None = None,
    description: str | None = None,
) -> str:
    """Render the prompt string (prefix + JSON + trailing space) with the given fields.

    ``tags`` are extra string fields (e.g. genre, section, type) appended in
    sorted key order. ``description`` (a natural-language caption) is appended last as
    ``"description"``; None leaves the output unchanged.
    """
    obj: dict = {"task": (tags or {}).get("task", task)}
    if tempo is not None:
        obj["tempo"] = round(tempo)
    if time_signature:
        obj["time_signature"] = time_signature
    if instruments:
        obj["instruments"] = sorted(set(instruments))
    for k in sorted(tags or {}):
        if k == "task" or k.startswith("_") or tags[k] in (None, ""):
            continue
        obj[k] = tags[k]
    if description is not None:
        obj["description"] = description
    return SYSTEM_PREFIX + json.dumps(obj, separators=(", ", ": ")) + " "


def format_caption_prompt(caption: str) -> str:
    """Prefix + a natural-language caption + trailing space (the shape of MIDI-LLM's own SFT prompts)."""
    return SYSTEM_PREFIX + caption + " "


def sample_prompt(
    *,
    tempo: float,
    time_signature: str,
    instruments: list[str],
    rng: random.Random,
    attr_drop_prob: float = 0.3,
    task_only_prob: float = 0.15,
    tags: dict[str, int | str] | None = None,
    description: str | None = None,
) -> str:
    """Randomly drop optional attributes (training-time augmentation). ``description`` is never dropped."""
    if rng.random() < task_only_prob:
        return format_prompt(tags={"task": (tags or {}).get("task", TASK_GENERATE)})

    def keep() -> bool:
        return rng.random() >= attr_drop_prob

    return format_prompt(
        tempo=tempo if keep() else None,
        time_signature=time_signature if keep() else None,
        instruments=instruments if keep() else None,
        tags={k: v for k, v in (tags or {}).items() if k in ("task", "edit", "span") or keep()},
        description=description,
    )
