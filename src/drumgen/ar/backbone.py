"""Language-model backbones that share the AMT event vocabulary.

MIDI-LLM appends the AMT ids after the Llama text vocabulary and reads a text
prompt; the official Anticipatory Music Transformer checkpoints use AMT ids
directly and have no text input.  The rest of the package works in AMT space,
so a backbone only decides how AMT ids map to model ids, which special tokens
frame a sequence, and where LoRA and the trainable kit rows attach.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Every linear projection of a Llama block.
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
#: Every Conv1D projection of a GPT-2 block (``c_proj`` matches attention and MLP).
GPT2_ALL_LINEAR = ["c_attn", "c_proj", "c_fc"]


@dataclass(frozen=True)
class Backbone:
    name: str
    default_model: str
    offset: int  # AMT id -> model id
    eos_id: int | None  # model-space end-of-sequence id; None = the backbone has none
    pad_id: int  # model-space padding id (always attention-masked)
    text_prompt: bool  # reads a text prompt before the MIDI tokens
    vocab_size: int  # expected embedding rows
    embed_module: str  # input-embedding module name (PEFT ``trainable_token_indices``)
    # MIDI-LLM's lm_head is a separate matrix; AMT ties it to the input embedding.
    # Untying AMT on load gives both backbones the same adaptation structure:
    # LoRA on lm_head plus trainable kit rows on the input embedding.
    untie_embeddings: bool = False
    # Hub revision of default_model that the released adapters were trained on; None = not pinned.
    default_revision: str | None = None


#: name -> Backbone; each method's backbone module adds its own entries when imported.
BACKBONES: dict[str, Backbone] = {}


def register_backbone(backbone: Backbone) -> Backbone:
    BACKBONES[backbone.name] = backbone
    return backbone


def get_backbone(name: str) -> Backbone:
    if name not in BACKBONES:  # register the method backbones on first use (imported here to avoid a cycle)
        import drumgen.amt.backbone  # noqa: F401
        import drumgen.midillm.backbone  # noqa: F401
    try:
        return BACKBONES[name]
    except KeyError:
        raise ValueError(f"unknown backbone {name!r}; choose from {', '.join(BACKBONES)}") from None
