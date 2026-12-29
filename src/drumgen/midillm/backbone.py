"""The MIDI-LLM backbone: AMT ids appended after the Llama text vocabulary, with a text prompt."""

from __future__ import annotations

from drumgen.ar.backbone import Backbone, register_backbone
from drumgen.ar.vocab import LLAMA_EOS_ID, LLAMA_VOCAB_SIZE, MIDI_LLM_VOCAB_SIZE

MIDI_LLM_REVISION = "8b82ab9ec144348900e9ea4623b123e0b12f60b3"  # configs/data/amt_baseline_inputs.json

MIDI_LLM = Backbone(
    name="midi-llm",
    default_model="slseanwu/MIDI-LLM_Llama-3.2-1B",
    offset=LLAMA_VOCAB_SIZE,
    eos_id=LLAMA_EOS_ID,
    pad_id=LLAMA_EOS_ID,
    text_prompt=True,
    vocab_size=MIDI_LLM_VOCAB_SIZE,
    embed_module="embed_tokens",
    default_revision=MIDI_LLM_REVISION,
)
register_backbone(MIDI_LLM)
