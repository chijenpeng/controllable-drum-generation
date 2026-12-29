import torch
from transformers import LlamaConfig, LlamaForCausalLM

from drumgen.ar.vocab import (
    DRUM_INSTR,
    DUR_OFFSET,
    LLAMA_VOCAB_SIZE,
    MIDI_LLM_VOCAB_SIZE,
    TIME_OFFSET,
    make_note,
    note_pitch,
)
from drumgen.data import drum_kit as dk
from drumgen.data.midi_io import events_to_midi, midi_to_events
from drumgen.eval.metrics import evaluate_pair, layer_accuracy


def test_layout_and_roundtrip():
    assert dk.N_KIT_IDS == 88 and dk.N_KIT_IDS <= 128
    assert [dk.velocity_layer(v) for v in (1, 31, 32, 63, 64, 95, 96, 127)] == [0, 0, 1, 1, 2, 2, 3, 3]
    for s in range(dk.N_KIT_IDS):
        art, layer = dk.decode_slot(s)
        assert dk.slot(art, layer) == s
        gm, vel = dk.decode_hit(s)
        assert 35 <= gm <= 59 and vel == dk.LAYER_VELOCITY[layer]
    # GM sources
    assert dk.decode_slot(dk.encode_hit(35, 100)) == ("kick", 3)
    assert dk.decode_slot(dk.encode_hit(42, 20)) == ("hh_closed_edge", 0)
    assert dk.decode_slot(dk.encode_hit(40, 70)) == ("snare", 2) and dk.decode_slot(
        dk.encode_hit(40, 120, dk.GMD_SOURCE_TO_ART)
    ) == ("snare", 3)
    assert dk.decode_slot(dk.encode_hit(50, 70)) == ("tom1", 2) and dk.decode_slot(dk.encode_hit(41, 70)) == ("tom4", 2)
    assert dk.encode_hit(54, 100) is None and dk.encode_hit(39, 100) is None  # tambourine, clap dropped
    # GMD sources
    assert dk.decode_slot(dk.encode_hit(22, 50, dk.GMD_SOURCE_TO_ART)) == ("hh_closed_edge", 1)
    assert dk.decode_slot(dk.encode_hit(42, 50, dk.GMD_SOURCE_TO_ART)) == ("hh_closed_bow", 1)
    assert dk.decode_slot(dk.encode_hit(55, 50, dk.GMD_SOURCE_TO_ART)) == ("crash1_edge", 1)
    assert dk.decode_slot(dk.encode_hit(58, 50, dk.GMD_SOURCE_TO_ART)) == ("tom3", 1)


def test_tokenize_with_kit_and_render(synthetic_slakh):
    track = next(synthetic_slakh.rglob("S00.mid"))
    ev = midi_to_events(track, instrument=DRUM_INSTR, kit_table=dk.SOURCE_TO_ART)
    pitches = {note_pitch(n) for n in ev[2::3]}
    assert pitches <= set(range(dk.N_KIT_IDS))
    arts = {dk.decode_slot(p_)[0] for p_ in pitches}
    assert arts == {"kick", "snare", "hh_closed_edge"}  # synthetic file: 36, 38, 42 at velocity 90 -> layer 2
    assert {dk.decode_slot(p_)[1] for p_ in pitches} == {2}
    mid = events_to_midi(ev, kit=True)
    notes = [(m.note, m.velocity) for tr in mid.tracks for m in tr if m.type == "note_on" and m.velocity > 0]
    assert {n for n, _ in notes} == {36, 38, 42} and {v for _, v in notes} == {dk.LAYER_VELOCITY[2]}
    custom = events_to_midi(ev, kit=True, kit_layer_velocities=(30, 60, 90, 120))
    velocities = {m.velocity for tr in custom.tracks for m in tr if m.type == "note_on" and m.velocity > 0}
    assert velocities == {90}


def test_layer_metrics():
    def hit(t, art, layer):
        return [TIME_OFFSET + round(t * 100), DUR_OFFSET + 1, make_note(DRUM_INSTR, dk.slot(art, layer))]

    ref = hit(0, "kick", 3) + hit(0.5, "hh_closed_edge", 1) + hit(1.0, "snare", 3)
    gen = hit(0, "kick", 3) + hit(0.5, "hh_closed_edge", 2) + hit(1.0, "snare", 0)
    acc, within = layer_accuracy(gen, ref, 0.05)
    assert abs(acc - 1 / 3) < 1e-9 and abs(within - 2 / 3) < 1e-9
    m = evaluate_pair(gen, ref, bpm=120, time_signature="4/4", duration_s=2, kit=True)
    assert m["onset_f1"] == 1.0 and m["f1_kick"] == 1.0  # decoded to GM before onset metrics
    assert abs(m["layer_acc"] - 1 / 3) < 1e-9


def test_kit_embedding_init_and_trainable_rows():
    from drumgen.ar.train import LoraSettings, init_kit_embeddings, wrap_lora

    cfg = LlamaConfig(
        vocab_size=MIDI_LLM_VOCAB_SIZE,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg)
    ids = dk.kit_llm_token_ids(LLAMA_VOCAB_SIZE)
    src_kick = model.get_input_embeddings().weight[LLAMA_VOCAB_SIZE + 11000 + 128 * 128 + 36].clone()
    init_kit_embeddings(model, noise=0.0)
    kick_l0 = model.get_input_embeddings().weight[ids[dk.slot("kick", 0)]]
    assert torch.allclose(kick_l0, src_kick)
    peft_model = wrap_lora(model, LoraSettings(r=2, alpha=4, target_modules=["q_proj"]), kit_vocab=True)
    names = [n for n, p_ in peft_model.named_parameters() if p_.requires_grad]
    assert any("trainable_tokens" in n for n in names) and any("lm_head" in n for n in names)
