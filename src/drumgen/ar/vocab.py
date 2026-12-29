"""Vocabulary constants shared by the data pipeline, training and sampling code.

MIDI-LLM appends the Anticipatory Music Transformer (AMT) vocabulary to the
Llama 3.2 text vocabulary.  All AMT ids are therefore shifted by
``LLAMA_VOCAB_SIZE`` inside the language model.  Everything in this package
works in *AMT space* (the ids the ``anticipation`` library understands) and
converts to *LLM space* only when building ``input_ids``.
"""

from __future__ import annotations

from anticipation.config import (  # noqa: F401  (re-exported)
    DELTA,
    MAX_DUR,
    MAX_INSTR,
    MAX_NOTE,
    MAX_PITCH,
    MAX_TIME,
    TIME_RESOLUTION,
)
from anticipation.vocab import (  # noqa: F401  (re-exported)
    ADUR_OFFSET,
    ANOTE_OFFSET,
    ANTICIPATE,
    ATIME_OFFSET,
    AUTOREGRESS,
    CONTROL_OFFSET,
    DUR_OFFSET,
    NOTE_OFFSET,
    REST,
    SEPARATOR,
    SPECIAL_OFFSET,
    TIME_OFFSET,
    VOCAB_SIZE,
)

#: Size of the Llama 3.2 text vocabulary; AMT ids are offset by this amount.
LLAMA_VOCAB_SIZE = 128_256
#: Total vocabulary of the released MIDI-LLM checkpoint (text + 55,030 MIDI ids).
MIDI_LLM_VOCAB_SIZE = 183_286
#: Llama ``<|end_of_text|>``; MIDI-LLM uses it as eos/pad.
LLAMA_EOS_ID = 128_001
#: AMT instrument index reserved for drums (General MIDI channel 10).
DRUM_INSTR = 128
#: Anticipation interval in 10 ms ticks (controls appear this far before onset).
DELTA_TICKS = DELTA * TIME_RESOLUTION


def to_llm(tok: int) -> int:
    """Shift an AMT token id into MIDI-LLM input space."""
    return tok + LLAMA_VOCAB_SIZE


def from_llm(tok: int) -> int:
    """Shift a MIDI-LLM token id back into AMT space."""
    return tok - LLAMA_VOCAB_SIZE


def is_control_token(tok: int) -> bool:
    """True for anticipated-control tokens (time, duration or note)."""
    return CONTROL_OFFSET <= tok < SPECIAL_OFFSET


def note_instrument(note_tok: int) -> int:
    """Instrument index of an event note token (AMT space, not control-shifted)."""
    return (note_tok - NOTE_OFFSET) // MAX_PITCH


def note_pitch(note_tok: int) -> int:
    """MIDI pitch of an event note token (AMT space, not control-shifted)."""
    return (note_tok - NOTE_OFFSET) % MAX_PITCH


def make_note(instrument: int, pitch: int) -> int:
    """Build an event note token from instrument and pitch."""
    return NOTE_OFFSET + instrument * MAX_PITCH + pitch
