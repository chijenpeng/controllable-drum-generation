import math

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from drumgen.ar.sampling import SampleConfig, generate_drums, stop_ticks
from drumgen.ar.vocab import (
    DRUM_INSTR,
    DUR_OFFSET,
    MIDI_LLM_VOCAB_SIZE,
    TIME_OFFSET,
    TIME_RESOLUTION,
    make_note,
    note_instrument,
)
from drumgen.eval.metrics import Hits, evaluate_pair, groove_matrix, onset_f1


def _drums(onsets_s, pitch=36, dur=1):
    ev = []
    for t in onsets_s:
        ev += [TIME_OFFSET + round(t * TIME_RESOLUTION), DUR_OFFSET + dur, make_note(DRUM_INSTR, pitch)]
    return ev


def test_onset_f1_tolerance():
    ref = _drums([0, 0.5, 1.0, 1.5])
    same = evaluate_pair(ref, ref, bpm=120, time_signature="4/4", duration_s=2)
    assert same["onset_f1"] == 1.0 and same["groove_sim"] == 1.0 and same["class_jsd"] == 0.0
    shifted = _drums([0.03, 0.53, 1.03, 1.53])
    assert evaluate_pair(shifted, ref, bpm=120, time_signature="4/4", duration_s=2)["onset_f1"] == 1.0
    far = _drums([0.2, 0.7, 1.2, 1.7])
    assert evaluate_pair(far, ref, bpm=120, time_signature="4/4", duration_s=2)["onset_f1"] == 0.0
    assert onset_f1(Hits.from_events([]).all_onsets(), Hits.from_events(ref).all_onsets(), 0.05)[2] == 0.0


def test_groove_matrix_shape_and_density():
    ref = _drums([0, 1.0], pitch=36) + _drums([0.5, 1.5], pitch=38)
    g = groove_matrix(Hits.from_events(ref), 120, "4/4", 4.0)
    assert g.shape == (2, 4, 16)
    assert g[0, 0].sum() == 2 and g[0, 1].sum() == 2  # kick on 1 & 3, snare on 2 & 4
    m = evaluate_pair(ref, ref + _drums([2.0, 3.0]), bpm=120, time_signature="4/4", duration_s=4)
    assert math.isclose(m["density_ratio"], 4 / 6)


class _Tok:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [128000, 5, 6, 7]}


def _tiny_model():
    cfg = LlamaConfig(
        vocab_size=MIDI_LLM_VOCAB_SIZE,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=4096,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).eval()


def test_sampler_respects_constraints():
    model = _tiny_model()
    controls = []
    for t in range(0, 400, 50):  # a bass note every 0.5 s for 4 s
        controls += [TIME_OFFSET + t, DUR_OFFSET + 40, make_note(33, 40)]
    drums, body = generate_drums(
        model,
        _Tok(),
        "p",
        controls,
        end_ticks=400,
        cfg=SampleConfig(max_events=12, seed=0, fixed_duration=1),
        return_body=True,
    )
    assert len(drums) % 3 == 0
    times = [t - TIME_OFFSET for t in drums[0::3]]
    assert times == sorted(times) and all(0 <= t < 400 for t in times)
    assert all(note_instrument(n) == DRUM_INSTR for n in drums[2::3])
    assert all(d == DUR_OFFSET + 1 for d in drums[1::3])
    n_ctrl = sum(1 for t in body if t >= 27513 and t < 55025) // 3
    assert n_ctrl <= len(controls) // 3


def test_sampler_concat_mode_returns_only_drums():
    model = _tiny_model()
    controls = []
    for t in range(0, 400, 50):
        controls += [TIME_OFFSET + t, DUR_OFFSET + 40, make_note(33, 40)]
    drums = generate_drums(
        model, _Tok(), "p", controls, end_ticks=400, cfg=SampleConfig(max_events=8, seed=0, kit=True, mode="concat")
    )
    assert all(note_instrument(n) == DRUM_INSTR for n in drums[2::3])
    assert all(0 <= t - TIME_OFFSET < 400 for t in drums[0::3])


def test_sampler_forces_drum_prefix_before_continuing():
    model = _tiny_model()
    controls = []
    for t in range(0, 800, 50):
        controls += [TIME_OFFSET + t, DUR_OFFSET + 40, make_note(33, 40)]
    prefix = _drums([0.0, 0.5, 1.0, 1.5], pitch=42)
    drums = generate_drums(
        model,
        _Tok(),
        "p",
        controls,
        end_ticks=800,
        cfg=SampleConfig(max_events=8, seed=0, fixed_duration=1, start_ticks=400),
        prefix_drums=prefix,
    )
    assert all(
        event in [tuple(drums[i : i + 3]) for i in range(0, len(drums), 3)]
        for event in [tuple(prefix[i : i + 3]) for i in range(0, len(prefix), 3)]
    )
    assert all(t - TIME_OFFSET < 400 for t in prefix[0::3])


def test_sampler_rejects_prefix_at_or_after_boundary():
    with pytest.raises(ValueError, match="before start_ticks"):
        generate_drums(
            _tiny_model(),
            _Tok(),
            "p",
            [],
            end_ticks=800,
            cfg=SampleConfig(max_events=1, seed=0, start_ticks=400),
            prefix_drums=_drums([4.0]),
        )


def test_class_onset_f1_penalises_swapped_instruments():
    from drumgen.eval.metrics import evaluate_pair

    kick_snare = _drums([0.0, 1.0], pitch=36) + _drums([0.5, 1.5], pitch=38)
    swapped = _drums([0.0, 1.0], pitch=38) + _drums([0.5, 1.5], pitch=36)
    kw = {"bpm": 120.0, "time_signature": "4/4", "duration_s": 2.0}
    same = evaluate_pair(kick_snare, kick_snare, **kw)
    swap = evaluate_pair(swapped, kick_snare, **kw)
    assert same["onset_f1"] == same["onset_f1_class"] == same["onset_f1_class_macro"] == 1.0
    assert swap["onset_f1"] == 1.0  # timing alone cannot see the swap
    assert swap["onset_f1_class"] == 0.0 and swap["onset_f1_class_macro"] == 0.0


def test_stop_ticks_is_half_a_sixteenth_before_the_end():
    # 120 bpm: a 16th is 12.5 ticks, half of it 6.25 -> ceil(800 - 6.25) = 794
    assert stop_ticks(800, 120) == 794
    assert stop_ticks(800, 60) == 788  # 16th = 25 ticks, 800 - 12.5 = 787.5 -> 788
    assert stop_ticks(1600, 100) == 1593  # 16th = 15 ticks, 1600 - 7.5 = 1592.5 -> 1593
    with pytest.raises(ValueError):
        stop_ticks(800, 0)


def test_stop_ticks_catches_a_downbeat_on_the_last_tick():
    # the bar line falls on end_ticks - 1: the old rule (stop at >= end_ticks) accepted it, the new one stops there
    end = 800
    assert end - 1 < end and end - 1 >= stop_ticks(end, 120)


def test_sampler_stops_before_the_stop_tick():
    model = _tiny_model()
    controls = []
    for t in range(0, 400, 50):
        controls += [TIME_OFFSET + t, DUR_OFFSET + 40, make_note(33, 40)]
    stop = stop_ticks(400, 120)
    for seed in range(4):
        drums = generate_drums(
            model, _Tok(), "p", controls, stop, cfg=SampleConfig(max_events=200, seed=seed, fixed_duration=1)
        )
        assert all(t - TIME_OFFSET < stop for t in drums[0::3])
