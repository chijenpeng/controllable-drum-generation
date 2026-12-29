"""The structured JSON prompt of a tag request on one window, as used by the tag-control protocol."""

from __future__ import annotations

from drumgen.data.prompt import TASK_GENERATE, format_prompt
from drumgen.data.segment import Segment
from drumgen.data.tags import TAGS, check_tags

#: Fields a request may leave out.
DROPPABLE = ("tempo", "time_signature", "instruments", "genre", *TAGS)


def request_prompt(seg: Segment, set_tags: dict | None = None, drop=(), task_only: bool = False) -> str:
    """The prompt of a request on ``seg`` (what MIDI-LLM reads; AMT-Tag reads its 12-slot view of it)."""
    if task_only:
        return format_prompt(tags={"task": TASK_GENERATE})
    bad = set(drop) - set(DROPPABLE)
    if bad:
        raise ValueError(f"cannot drop {sorted(bad)}; choose from {DROPPABLE}")
    tags = {**seg.tags, **(set_tags or {})}
    for k in drop:
        tags.pop(k, None)
    check_tags(tags)
    instruments = sorted(seg.controls)
    classes = [seg.instr_classes.get(i, "Unknown") for i in instruments]
    return format_prompt(
        tempo=None if "tempo" in drop else seg.bpm,
        time_signature=None if "time_signature" in drop else seg.time_signature,
        instruments=None if "instruments" in drop else classes,
        tags=tags,
    )
