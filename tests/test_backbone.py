import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from drumgen.amt.backbone import AMT
from drumgen.ar.backbone import GPT2_ALL_LINEAR, get_backbone
from drumgen.ar.sampling import SampleConfig, generate_drums
from drumgen.ar.train import (
    LoraSettings,
    init_kit_embeddings,
    required_attn_implementation,
    untie_output_embeddings,
    wrap_lora,
)
from drumgen.ar.vocab import (
    ANTICIPATE,
    DRUM_INSTR,
    DUR_OFFSET,
    LLAMA_EOS_ID,
    SEPARATOR,
    TIME_OFFSET,
    VOCAB_SIZE,
    make_note,
    note_instrument,
)
from drumgen.data.dataset import AugmentConfig, PadCollator, SegmentDataset
from drumgen.data.segment import segment_events
from drumgen.data.sequence import IGNORE_INDEX, build_training_sequence
from drumgen.data.slakh import iter_track_dirs, load_song
from drumgen.midillm.backbone import MIDI_LLM


class _Tok:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [128000, 5, 6, 7]}


def _segments(root):
    song = load_song(next(iter_track_dirs(root))[1], "train", drum_duration_ticks=1)
    return segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=120,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_s=10,
        hop_s=10,
    )


def _tiny_gpt2():
    cfg = GPT2Config(vocab_size=VOCAB_SIZE, n_positions=1024, n_embd=16, n_layer=1, n_head=2, tie_word_embeddings=True)
    torch.manual_seed(0)
    return GPT2LMHeadModel(cfg).eval()


def test_get_backbone_rejects_unknown_names():
    assert get_backbone("amt") is AMT and get_backbone("midi-llm") is MIDI_LLM
    with pytest.raises(ValueError):
        get_backbone("gpt-4")


def test_amt_sequence_is_unshifted_without_prompt_or_eos(synthetic_slakh):
    seg = _segments(synthetic_slakh)[0]
    controls = [t for v in seg.controls.values() for t in v]
    ids, labels = build_training_sequence([], seg.drums, controls, seg.end_ticks, eos_id=None, offset=0)
    assert ids[0] == ANTICIPATE and labels[0] == IGNORE_INDEX
    assert len(ids) == len(labels) and max(ids[1:]) < SEPARATOR  # no prompt, no eos, AMT ids


def test_max_midi_tokens_caps_music_and_drops_eos(synthetic_slakh):
    seg = _segments(synthetic_slakh)[0]
    controls = [t for v in seg.controls.values() for t in v]
    prompt = [128000, 1, 2]
    ids, labels = build_training_sequence(prompt, seg.drums, controls, seg.end_ticks, max_midi_tokens=31)
    assert len(ids) == len(labels) == len(prompt) + 31
    assert LLAMA_EOS_ID not in ids[len(prompt) :]


def test_backbones_see_identical_music_and_loss_positions(synthetic_slakh):
    segs = _segments(synthetic_slakh)
    shared = {"prompt_style": "task_only", "append_eos": False, "max_midi_tokens": 1024}
    llm = SegmentDataset(segs, _Tok(), AugmentConfig(backbone="midi-llm", **shared), train=False)
    amt = SegmentDataset(segs, None, AugmentConfig(backbone="amt", **shared), train=False)
    a, b = llm[0], amt[0]
    n_prompt = len(a["input_ids"]) - len(b["input_ids"])
    assert n_prompt == 4  # the stub tokenizer's prompt
    assert [t - MIDI_LLM.offset for t in a["input_ids"][n_prompt:]] == b["input_ids"]
    assert [l if l == IGNORE_INDEX else l - MIDI_LLM.offset for l in a["labels"][n_prompt:]] == b["labels"]
    batch = PadCollator(pad_id=AMT.pad_id)([amt[0], amt[1]])
    assert int(batch["input_ids"].max()) < VOCAB_SIZE


def test_sampler_runs_on_amt_backbone_without_tokenizer():
    controls = []
    for t in range(0, 400, 50):
        controls += [TIME_OFFSET + t, DUR_OFFSET + 40, make_note(33, 40)]
    drums, body = generate_drums(
        _tiny_gpt2(),
        None,
        "",
        controls,
        end_ticks=400,
        return_body=True,
        cfg=SampleConfig(max_events=8, seed=0, fixed_duration=1, kit=True),
        backbone=AMT,
    )
    assert body[0] == ANTICIPATE and max(body) < VOCAB_SIZE
    assert all(note_instrument(n) == DRUM_INSTR for n in drums[2::3])
    assert all(0 <= t - TIME_OFFSET < 400 for t in drums[0::3])


def test_untied_gpt2_takes_lora_on_lm_head_and_kit_rows():
    model = _tiny_gpt2()
    untie_output_embeddings(model)
    assert model.lm_head.weight is not model.transformer.wte.weight
    assert torch.equal(model.lm_head.weight, model.transformer.wte.weight)
    init_kit_embeddings(model, offset=AMT.offset)
    peft_model = wrap_lora(
        model, LoraSettings(r=2, alpha=4, target_modules=list(GPT2_ALL_LINEAR)), kit_vocab=True, backbone=AMT
    )
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    assert trainable > 0
    out = peft_model(input_ids=torch.tensor([[ANTICIPATE, TIME_OFFSET, DUR_OFFSET + 1]]))
    assert out.logits.shape[-1] == VOCAB_SIZE


def test_inverse_layer_scaled_gpt2_always_loads_eager(tmp_path):
    for flag, requested, expected in ((True, "sdpa", "eager"), (True, None, "eager"), (False, "sdpa", "sdpa")):
        path = tmp_path / str(flag)
        GPT2Config(
            vocab_size=8, n_positions=8, n_embd=8, n_layer=1, n_head=2, scale_attn_by_inverse_layer_idx=flag
        ).save_pretrained(path)
        assert required_attn_implementation(str(path), requested) == expected


def test_sampler_stops_before_the_midi_token_cap():
    cfg = GPT2Config(vocab_size=VOCAB_SIZE, n_positions=48, n_embd=16, n_layer=1, n_head=2)
    torch.manual_seed(0)
    model = GPT2LMHeadModel(cfg).eval()
    controls = []
    for t in range(0, 400, 10):  # 40 accompaniment notes = 120 control tokens, far over the cap
        controls += [TIME_OFFSET + t, DUR_OFFSET + 5, make_note(33, 40)]
    info: dict = {}
    _, body = generate_drums(
        model,
        None,
        "",
        controls,
        end_ticks=400,
        return_body=True,
        info=info,
        backbone=AMT,
        cfg=SampleConfig(seed=0, kit=True, fixed_duration=1, max_midi_tokens=48),
    )
    assert len(body) <= 48 and info["stop"] == "max_midi_tokens"


def test_cap_reached_inside_the_forced_prefix_stops_sampling():
    cfg = GPT2Config(vocab_size=VOCAB_SIZE, n_positions=32, n_embd=16, n_layer=1, n_head=2)
    torch.manual_seed(0)
    model = GPT2LMHeadModel(cfg).eval()
    prefix = []
    for t in range(0, 200, 10):  # 20 known drum hits = 60 tokens, beyond the cap
        prefix += [TIME_OFFSET + t, DUR_OFFSET + 1, make_note(DRUM_INSTR, 0)]
    info: dict = {}
    _, body = generate_drums(
        model,
        None,
        "",
        [],
        end_ticks=400,
        return_body=True,
        info=info,
        backbone=AMT,
        prefix_drums=prefix,
        cfg=SampleConfig(seed=0, kit=True, start_ticks=200, max_midi_tokens=32),
    )
    assert len(body) <= 32 and info["stop"] == "max_midi_tokens"


def test_cap_is_rejected_in_concat_mode():
    with pytest.raises(ValueError):
        generate_drums(
            _tiny_gpt2(), None, "", [], end_ticks=100, backbone=AMT, cfg=SampleConfig(mode="concat", max_midi_tokens=64)
        )
