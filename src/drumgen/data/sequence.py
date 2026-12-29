"""Build ``(input_ids, labels)`` for MIDI-LLM from a drum/control segment.

Two conditioning formats are supported:

``anticipate`` (default)
    Non-drum notes become *anticipated controls* (shifted by ``CONTROL_OFFSET``)
    and are interleaved with the drum events so that each control is emitted
    ``DELTA`` seconds before its onset — exactly the AMT training rule.  The
    sequence starts with the ``ANTICIPATE`` flag.  Silent stretches of the drum
    part are padded with ``REST`` events once per second (``ops.pad``) so that
    all controls get consumed.

``concat``
    Controls are written as ordinary events, followed by a ``SEPARATOR`` triplet
    and the drum events.  Starts with ``AUTOREGRESS``.  Kept as an ablation.

In both cases labels are ``-100`` on the prompt, the mode flag and the control
tokens, so the loss is computed only on drum tokens (plus ``REST`` padding and
the final eos).

Sequences are built in AMT space and shifted by ``offset`` into the model's
input space: MIDI-LLM (the default) offsets AMT ids by the Llama vocabulary,
the official AMT checkpoints use them unshifted (see :mod:`drumgen.ar.backbone`).
"""

from __future__ import annotations

from typing import Literal

from anticipation import ops

from drumgen.ar.vocab import (
    ANTICIPATE,
    AUTOREGRESS,
    CONTROL_OFFSET,
    LLAMA_EOS_ID,
    LLAMA_VOCAB_SIZE,
    SEPARATOR,
    is_control_token,
)

Mode = Literal["anticipate", "concat"]
IGNORE_INDEX = -100


def interleave(drums: list[int], controls: list[int], end_ticks: int) -> list[int]:
    """Pad the drum events to ``end_ticks`` and interleave anticipated controls."""
    shifted = ops.sort([t + CONTROL_OFFSET for t in controls])
    padded = ops.pad(drums, end_time=end_ticks)
    tokens, leftover = ops.anticipate(padded, shifted)
    if leftover:  # controls after the last drum/rest event: append them in order
        tokens.extend(leftover)
    return tokens


def build_midi_tokens(drums: list[int], controls: list[int], end_ticks: int, mode: Mode) -> list[int]:
    """AMT-space token sequence (mode flag + body), before vocabulary shifting."""
    if mode == "anticipate":
        return [ANTICIPATE] + interleave(drums, controls, end_ticks)
    if mode == "concat":
        return [AUTOREGRESS] + ops.sort(controls) + [SEPARATOR] * 3 + drums
    raise ValueError(f"unknown mode {mode!r}")


def midi_labels(tokens: list[int], mode: Mode) -> list[int]:
    """Per-token labels for the AMT part: drum tokens are kept, controls masked."""
    labels = [IGNORE_INDEX]  # mode flag
    body = tokens[1:]
    if mode == "anticipate":
        labels += [IGNORE_INDEX if is_control_token(t) else t for t in body]
    else:
        sep = body.index(SEPARATOR)
        labels += [IGNORE_INDEX] * (sep + 3) + body[sep + 3 :]
    return labels


def build_training_sequence(
    prompt_ids: list[int],
    drums: list[int],
    controls: list[int],
    end_ticks: int,
    *,
    mode: Mode = "anticipate",
    eos_id: int | None = LLAMA_EOS_ID,
    offset: int = LLAMA_VOCAB_SIZE,
    max_midi_tokens: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return ``(input_ids, labels)`` in the model's vocabulary space.

    ``eos_id=None`` ends the sequence without an eos token.  ``max_midi_tokens``
    caps the AMT part (mode flag + body) independently of the prompt length, so
    backbones with and without a text prompt see the same music; a truncated
    sequence gets no eos because it did not end.
    """
    midi = build_midi_tokens(drums, controls, end_ticks, mode)
    labels_midi = midi_labels(midi, mode)
    truncated = max_midi_tokens is not None and len(midi) > max_midi_tokens
    if truncated:
        midi, labels_midi = midi[:max_midi_tokens], labels_midi[:max_midi_tokens]
    tail = [] if eos_id is None or truncated else [eos_id]
    input_ids = list(prompt_ids) + [t + offset for t in midi] + tail
    labels = (
        [IGNORE_INDEX] * len(prompt_ids)
        + [IGNORE_INDEX if l == IGNORE_INDEX else l + offset for l in labels_midi]
        + tail
    )
    assert len(input_ids) == len(labels)
    return input_ids, labels


def build_inference_prefix(
    prompt_ids: list[int], mode: Mode = "anticipate", offset: int = LLAMA_VOCAB_SIZE
) -> list[int]:
    """Prompt + mode flag; the sampler appends controls and drum events itself."""
    flag = ANTICIPATE if mode == "anticipate" else AUTOREGRESS
    return list(prompt_ids) + [flag + offset]


def extract_drum_events(midi_tokens: list[int]) -> list[int]:
    """Drop the mode flag, controls and rests from an AMT-space sequence.

    Returns the sorted drum events.  Tokens that are not part of a complete
    triplet (e.g. a trailing eos) are ignored.
    """
    body = list(midi_tokens)
    if body and body[0] in (ANTICIPATE, AUTOREGRESS):
        body = body[1:]
    body = [t for t in body if t < SEPARATOR]  # remove special / out-of-range tokens
    body = body[: 3 * (len(body) // 3)]
    events, _ = ops.split(body)
    return ops.sort(ops.unpad(events))
