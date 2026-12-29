"""A drummer's kit with velocity layers, encoded as drum note ids.

The AMT vocabulary gives the drum instrument 128 "pitch" slots but no velocity.
We re-purpose those slots: every *articulation* of a standard kit gets
``N_LAYERS`` ids, one per velocity layer, so a token says both *which drum* and
*how hard*.  The sequence format (3 tokens per note) is unchanged.

Layout: ``slot(articulation, layer) = ARTICULATIONS.index(art) * N_LAYERS + layer``,
i.e. ids 0..87 of the drum block.  Every id is decoded back to a General MIDI
pitch and a representative velocity for rendering.

Source pitches (General MIDI and the Groove MIDI Dataset's Roland TD-11
numbers) are mapped onto the kit by ``SOURCE_TO_ART``; pitches that are not
part of a drum kit (tambourine, shakers, congas, cowbell, claps, …) are
dropped.
"""

from __future__ import annotations

from dataclasses import dataclass

from drumgen.ar.vocab import DRUM_INSTR, MAX_PITCH, NOTE_OFFSET, note_instrument, note_pitch

N_LAYERS = 4
#: velocity -> layer: 1-31 -> 0, 32-63 -> 1, 64-95 -> 2, 96-127 -> 3
LAYER_EDGES = (32, 64, 96)
#: representative velocity per layer when rendering
LAYER_VELOCITY = (24, 48, 80, 112)


@dataclass(frozen=True)
class Articulation:
    name: str
    gm_pitch: int  # pitch used when rendering back to General MIDI
    init_from: int  # GM pitch whose pretrained embedding seeds this articulation


# fmt: off
ARTICULATIONS: list[Articulation] = [
    Articulation("kick",            36, 36),
    Articulation("snare",           38, 38),
    # rim only (click on the hoop; Toontrack/Kontakt libs). Rimshot = snare at the top layer
    Articulation("snare_rim",       37, 37),
    Articulation("snare_xstick",    37, 37),   # cross/side stick click (also "rim only")
    Articulation("hh_pedal",        44, 44),
    Articulation("hh_closed_bow",   42, 42),
    Articulation("hh_closed_edge",  42, 42),
    Articulation("hh_open_bow",     46, 46),
    Articulation("hh_open_edge",    46, 46),
    Articulation("ride_bow",        51, 51),
    Articulation("ride_bell",       53, 53),
    Articulation("ride_edge",       51, 59),
    Articulation("crash1_bow",      49, 49),
    Articulation("crash1_edge",     49, 49),
    Articulation("crash2_bow",      57, 57),
    Articulation("crash2_edge",     57, 57),
    Articulation("china",           52, 52),
    Articulation("splash",          55, 55),
    Articulation("tom1",            48, 48),   # rack tom 1 (high)
    Articulation("tom2",            45, 45),   # rack tom 2
    Articulation("tom3",            43, 43),   # floor tom 1
    Articulation("tom4",            41, 41),   # floor tom 2 (low)
]
# fmt: on
ART_INDEX = {a.name: i for i, a in enumerate(ARTICULATIONS)}
N_KIT_IDS = len(ARTICULATIONS) * N_LAYERS  # 88

#: General MIDI / GMD source pitch -> articulation name.  Unlisted pitches are dropped.
SOURCE_TO_ART: dict[int, str] = {
    35: "kick",
    36: "kick",
    38: "snare",
    40: "snare",
    37: "snare_xstick",  # GM 40 = Electric Snare: a snare sound, not a rimshot
    44: "hh_pedal",
    42: "hh_closed_edge",
    22: "hh_closed_edge",
    46: "hh_open_bow",
    26: "hh_open_edge",
    51: "ride_bow",
    53: "ride_bell",
    59: "ride_edge",
    49: "crash1_edge",
    57: "crash2_edge",
    55: "splash",
    52: "china",
    50: "tom1",
    48: "tom1",
    47: "tom2",
    45: "tom2",
    43: "tom3",
    41: "tom4",
    58: "tom3",
}
#: GMD-specific numbers whose GM meaning differs (edge/rim articulations)
GMD_SOURCE_TO_ART: dict[int, str] = {
    **SOURCE_TO_ART,
    40: "snare",  # TD-11 "snare rim" hits are rimshots (p50 velocity 127, 40 % on the backbeat)
    42: "hh_closed_bow",
    22: "hh_closed_edge",
    46: "hh_open_bow",
    26: "hh_open_edge",
    49: "crash1_bow",
    55: "crash1_edge",
    57: "crash2_bow",
    52: "crash2_edge",
    51: "ride_bow",
    59: "ride_edge",
    53: "ride_bell",
    48: "tom1",
    50: "tom1",
    45: "tom2",
    47: "tom2",
    43: "tom3",
    58: "tom3",  # TD-11 has 3 toms
}


def velocity_layer(velocity: int) -> int:
    return sum(1 for e in LAYER_EDGES if velocity >= e)


def slot(art: str, layer: int) -> int:
    return ART_INDEX[art] * N_LAYERS + layer


def decode_slot(s: int) -> tuple[str, int]:
    """kit id -> (articulation name, layer)."""
    return ARTICULATIONS[s // N_LAYERS].name, s % N_LAYERS


def is_kit_slot(pitch: int) -> bool:
    return 0 <= pitch < N_KIT_IDS


def encode_hit(pitch: int, velocity: int, table: dict[int, str] = SOURCE_TO_ART) -> int | None:
    """Source (pitch, velocity) -> kit id, or None if the pitch is not a kit drum.

    A table value ``"art@L"`` forces velocity layer ``L`` regardless of the hit's velocity.
    """
    art = table.get(pitch)
    if art is None:
        return None
    if "@" in art:
        art, layer = art.split("@")
        return slot(art, int(layer))
    return slot(art, velocity_layer(velocity))


def decode_hit(s: int) -> tuple[int, int]:
    """kit id -> (GM pitch, velocity) for rendering."""
    art, layer = decode_slot(s)
    return ARTICULATIONS[ART_INDEX[art]].gm_pitch, LAYER_VELOCITY[layer]


def compound_to_kit(
    compound: list[int], table: dict[int, str] = SOURCE_TO_ART, fixed_velocity: int | None = None
) -> list[int]:
    """Rewrite the drum notes of an AMT *compound* stream (5 ints per note:
    time, duration, pitch, instrument, velocity) onto kit ids; drop non-kit drums.

    ``fixed_velocity`` collapses every hit onto one layer (velocity-free ablation
    with the same articulation vocabulary).
    """
    out: list[int] = []
    for i in range(0, len(compound), 5):
        t, d, p, inst, v = compound[i : i + 5]
        if inst == DRUM_INSTR:
            s = encode_hit(p, v if fixed_velocity is None else fixed_velocity, table)
            if s is None:
                continue
            p = s
        out.extend([t, d, p, inst, v])
    return out


def kit_events_to_gm(events: list[int]) -> tuple[list[int], list[int]]:
    """Decode kit ids in an AMT event list -> (events with GM drum pitches, layer per event).

    Non-drum events are passed through with layer -1.  Drum ids outside the kit
    range are kept as they are (layer -1).
    """
    out = list(events)
    layers: list[int] = []
    for i in range(2, len(out), 3):
        n = out[i]
        if n >= NOTE_OFFSET and note_instrument(n) == DRUM_INSTR and is_kit_slot(note_pitch(n)):
            gm, _ = decode_hit(note_pitch(n))
            layers.append(decode_slot(note_pitch(n))[1])
            out[i] = NOTE_OFFSET + DRUM_INSTR * MAX_PITCH + gm
        else:
            layers.append(-1)
    return out, layers


def kit_llm_token_ids(llama_vocab_size: int) -> list[int]:
    """All 88 kit ids in MIDI-LLM input space (for embedding init / trainable rows)."""
    base = llama_vocab_size + NOTE_OFFSET + DRUM_INSTR * MAX_PITCH
    return [base + s for s in range(N_KIT_IDS)]


def kit_init_pairs(llama_vocab_size: int) -> list[tuple[int, int]]:
    """(new id, source id) pairs: each kit id is initialised from its articulation's
    ``init_from`` GM pitch embedding in the pretrained drum block."""
    base = llama_vocab_size + NOTE_OFFSET + DRUM_INSTR * MAX_PITCH
    pairs = []
    for ai, art in enumerate(ARTICULATIONS):
        for layer in range(N_LAYERS):
            pairs.append((base + ai * N_LAYERS + layer, base + art.init_from))
    return pairs
