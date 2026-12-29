"""Cut a song's event stream into fixed-length training windows."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from anticipation import ops

from drumgen.ar.vocab import TIME_OFFSET, TIME_RESOLUTION, note_instrument
from drumgen.data.midi_io import split_drums

_CONTROL_CLASS_PRIORITY = {
    name: rank
    for rank, name in enumerate(
        [
            "Bass",
            "Guitar",
            "Piano",
            "Chromatic Percussion",
            "Organ",
            "Strings",
            "Ensemble",
            "Brass",
            "Reed",
            "Pipe",
            "Synth Lead",
            "Synth Pad",
            "Synth Effects",
            "Ethnic",
            "Percussive",
            "Sound Effects",
        ]
    )
}


@dataclass
class Segment:
    """One training example before prompt construction and instrument dropout."""

    song_id: str
    split: str
    start: float  # seconds in the source song
    end: float
    bpm: float
    time_signature: str
    drums: list[int]  # AMT events, time-relative to ``start``
    controls: dict[int, list[int]]  # instrument -> AMT events (not control-shifted)
    instr_classes: dict[int, str] = field(default_factory=dict)
    tags: dict[str, int | str] = field(default_factory=dict)  # extra prompt fields (genre, controls, ...)
    caption: str | None = None  # canonical natural-language caption
    caption_facts: dict | None = None  # what compose_for_training needs to recompose a caption at load time

    @property
    def end_ticks(self) -> int:
        return round((self.end - self.start) * TIME_RESOLUTION)

    @property
    def n_drum_events(self) -> int:
        return len(self.drums) // 3

    @property
    def n_control_events(self) -> int:
        return sum(len(v) for v in self.controls.values()) // 3

    def to_dict(self) -> dict:
        d = asdict(self)
        d["controls"] = {str(k): v for k, v in self.controls.items()}
        d["instr_classes"] = {str(k): v for k, v in self.instr_classes.items()}
        for k in ("caption", "caption_facts"):  # omitted when unset: datasets without captions are unchanged
            if d[k] is None:
                del d[k]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Segment:
        d = dict(d)
        d["controls"] = {int(k): v for k, v in d["controls"].items()}
        d["instr_classes"] = {int(k): v for k, v in d.get("instr_classes", {}).items()}
        d.setdefault("tags", {})
        return cls(**d)


def _group_by_instrument(events: list[int]) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = {}
    for t, d, n in zip(events[0::3], events[1::3], events[2::3]):
        groups.setdefault(note_instrument(n), []).extend([t, d, n])
    return groups


def _evenly_spaced(events: list[int], n_events: int) -> list[int]:
    """Keep ``n_events`` triplets spread deterministically over time."""
    total = len(events) // 3
    if n_events >= total:
        return events
    if n_events <= 0:
        return []
    if n_events == 1:
        indices = [0]
    else:
        indices = [round(i * (total - 1) / (n_events - 1)) for i in range(n_events)]
    return [token for i in indices for token in events[3 * i : 3 * i + 3]]


def reduce_accompaniment(
    controls: list[int],
    instr_classes: dict[int, str],
    budget_events: int,
) -> list[int]:
    """Fit controls to a budget while retaining musically central tracks first.

    Complete tracks are retained in the frozen class-priority order.  If the
    next track only partly fits, its events are sampled evenly over the full
    window; lower-priority tracks are then dropped.  Drum events are handled
    separately and are never reduced.
    """
    groups = _group_by_instrument(controls)
    ordered = sorted(
        groups,
        key=lambda inst: (_CONTROL_CLASS_PRIORITY.get(instr_classes.get(inst, ""), 999), inst),
    )
    kept: list[int] = []
    remaining = max(0, budget_events)
    for inst in ordered:
        if remaining <= 0:
            break
        group = groups[inst]
        take = min(remaining, len(group) // 3)
        kept.extend(_evenly_spaced(group, take))
        remaining -= take
    return ops.sort(kept)


def segment_events(
    events: list[int],
    *,
    song_id: str,
    split: str,
    bpm: float,
    time_signature: str,
    instr_classes: dict[int, str],
    window_s: float = 20.0,
    hop_s: float = 10.0,
    max_events: int = 600,
    min_drum_events: int = 8,
    min_control_events: int = 8,
    tags: dict[str, str] | None = None,
    align_bars: bool = False,
    window_bars: int | None = None,
    hop_bars: int | None = None,
    return_audit: bool = False,
    total_s: float | None = None,
) -> list[Segment] | tuple[list[Segment], dict[str, int]]:
    """Slide a window over ``events`` and return the segments that pass the filters.

    Windows denser than ``max_events`` are shortened so that the token budget of
    the language model is respected (each event costs 3 tokens).  With
    ``align_bars`` every window starts on a bar line (assuming a constant tempo
    from time 0), so bar-based control tags and groove grids are phase-correct.
    ``window_bars`` switches from second-based lengths to an exact musical-bar
    contract; ``hop_bars`` defaults to ``window_bars``.  Bar-based segmentation
    currently requires the song's first tempo and meter to remain constant.
    ``total_s`` overrides the song length (default: the last onset), e.g. for an excerpt
    whose final bar ends in a held note or silence.
    """
    total = ops.max_time(events, seconds=True) if total_s is None else total_s
    segments: list[Segment] = []
    audit = {
        "candidate": 0,
        "incomplete_tail": 0,
        "overflow_reduced": 0,
        "overflow_discarded": 0,
        "content_filtered": 0,
        "kept": 0,
    }
    bar_s = None
    if window_bars is not None:
        if window_bars <= 0 or (hop_bars is not None and hop_bars <= 0):
            raise ValueError("window_bars and hop_bars must be positive")
        align_bars = True
    if align_bars:
        num, den = (int(v) for v in time_signature.split("/"))
        bar_s = 60.0 / bpm * 4 / den * num
    if window_bars is not None:
        window_s = window_bars * bar_s
        hop_s = (hop_bars or window_bars) * bar_s
    start = 0.0
    prev_start = float("-inf")
    while start < total:
        if bar_s:
            start = round(start / bar_s) * bar_s
            # always move forward: with very long bars (absurd tempo / meter) rounding could
            # otherwise snap back to the previous window forever
            if start <= prev_start:
                start = prev_start + bar_s
            if start >= total:
                break
        prev_start = start
        nominal_end = start + window_s
        if window_bars is not None and nominal_end > total + 1e-6:
            audit["incomplete_tail"] += 1
            break
        if window_bars is not None:
            audit["candidate"] += 1
        end = min(nominal_end, total)
        start_ticks = round(start * TIME_RESOLUTION)
        end_ticks = round(end * TIME_RESOLUTION)
        win = ops.clip(events, start_ticks, end_ticks, clip_duration=True, seconds=False)
        win = ops.translate(win, -start_ticks, seconds=False)
        if window_bars is not None:
            drums, others = split_drums(win)
            if len(drums) // 3 > max_events:
                audit["overflow_discarded"] += 1
                start += hop_s
                continue
            if len(win) // 3 > max_events:
                others = reduce_accompaniment(
                    others,
                    instr_classes,
                    max_events - len(drums) // 3,
                )
                audit["overflow_reduced"] += 1
        elif len(win) // 3 > max_events:
            # keep the first ``max_events`` events; end the window at the last onset
            win = win[: 3 * max_events]
            end = start + (win[-3] - TIME_OFFSET) / TIME_RESOLUTION
            drums, others = split_drums(win)
        else:
            drums, others = split_drums(win)
        if len(drums) // 3 >= min_drum_events and len(others) // 3 >= min_control_events:
            segments.append(
                Segment(
                    song_id=song_id,
                    split=split,
                    start=round(start, 3),
                    end=round(end, 3),
                    bpm=bpm,
                    time_signature=time_signature,
                    drums=drums,
                    controls=_group_by_instrument(others),
                    instr_classes={k: v for k, v in instr_classes.items()},
                    tags=dict(tags or {}),
                )
            )
            if window_bars is not None:
                audit["kept"] += 1
        elif window_bars is not None:
            audit["content_filtered"] += 1
        start += hop_s
    return (segments, audit) if return_audit else segments
