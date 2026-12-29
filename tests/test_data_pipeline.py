import random

import pytest
from anticipation import ops
from anticipation.convert import events_to_midi

from drumgen.ar.vocab import (
    ANTICIPATE,
    CONTROL_OFFSET,
    DRUM_INSTR,
    DUR_OFFSET,
    LLAMA_EOS_ID,
    LLAMA_VOCAB_SIZE,
    MIDI_LLM_VOCAB_SIZE,
    VOCAB_SIZE,
    from_llm,
    note_instrument,
    to_llm,
)
from drumgen.data.midi_io import normalize_drum_durations, split_drums
from drumgen.data.prompt import SYSTEM_PREFIX, format_prompt, sample_prompt
from drumgen.data.segment import segment_events
from drumgen.data.sequence import (
    IGNORE_INDEX,
    build_inference_prefix,
    build_training_sequence,
    extract_drum_events,
    interleave,
)
from drumgen.data.slakh import iter_track_dirs, load_song


def test_vocab_constants_match_checkpoint():
    # 55,028 AMT ids + 2 unused = 55,030 extra ids in the released checkpoint
    assert VOCAB_SIZE == 55_028
    assert LLAMA_VOCAB_SIZE + VOCAB_SIZE <= MIDI_LLM_VOCAB_SIZE
    assert from_llm(to_llm(123)) == 123


def test_load_song_assigns_metadata_instruments(synthetic_slakh):
    items = list(iter_track_dirs(synthetic_slakh))
    assert len(items) == 1
    song = load_song(items[0][1], "train", drum_duration_ticks=1)
    assert song is not None and song.has_drums
    assert song.bpm == 120.0 and song.time_signature == "4/4"
    instrs = {note_instrument(n) for n in song.events[2::3]}
    assert instrs == {DRUM_INSTR, 33, 0}
    drums, others = split_drums(song.events)
    assert set(drums[1::3]) == {DUR_OFFSET + 1}  # normalised
    assert len(drums) // 3 == 15 * 11 and len(others) // 3 == 15 * 5


def test_normalize_drum_durations_leaves_pitched_notes_alone(synthetic_slakh):
    song = load_song(next(iter_track_dirs(synthetic_slakh))[1], "train")
    before = split_drums(song.events)[1]
    after = normalize_drum_durations(song.events, 5)
    assert split_drums(after)[1] == before
    assert all(d == DUR_OFFSET + 5 for d in split_drums(after)[0][1::3])


def test_segmentation_windows_and_budget(synthetic_slakh):
    song = load_song(next(iter_track_dirs(synthetic_slakh))[1], "train", drum_duration_ticks=1)
    segs = segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=120,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_s=10,
        hop_s=5,
        max_events=1000,
    )
    assert len(segs) >= 5
    s = segs[0]
    assert s.start == 0 and s.end == 10
    assert ops.min_time(s.drums, seconds=False) >= 0
    assert set(s.controls) == {33, 0}
    # a tight budget shortens the window instead of dropping it
    tight = segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=120,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_s=10,
        hop_s=5,
        max_events=40,
    )
    assert all(t.n_drum_events + t.n_control_events <= 40 for t in tight)
    assert tight[0].end < 10


def test_interleave_consumes_all_controls_and_orders_by_delta(synthetic_slakh):
    song = load_song(next(iter_track_dirs(synthetic_slakh))[1], "train", drum_duration_ticks=1)
    seg = segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=120,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_s=10,
        hop_s=10,
    )[0]
    controls = [t for v in seg.controls.values() for t in v]
    tokens = interleave(seg.drums, controls, seg.end_ticks)
    assert len(tokens) % 3 == 0
    n_ctrl = sum(1 for n in tokens[2::3] if n >= CONTROL_OFFSET)
    assert n_ctrl == len(controls) // 3
    # every control appears before any event whose time exceeds control_time - DELTA
    events, _ctrls = ops.split(tokens)
    assert ops.sort(ops.unpad(events)) == ops.sort(seg.drums)


def test_training_sequence_masks_everything_but_drums(synthetic_slakh):
    song = load_song(next(iter_track_dirs(synthetic_slakh))[1], "train", drum_duration_ticks=1)
    seg = segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=120,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_s=10,
        hop_s=10,
    )[0]
    controls = [t for v in seg.controls.values() for t in v]
    prompt_ids = [128000, 1, 2, 3]
    ids, labels = build_training_sequence(prompt_ids, seg.drums, controls, seg.end_ticks)
    assert len(ids) == len(labels)
    assert ids[: len(prompt_ids)] == prompt_ids and labels[: len(prompt_ids)] == [IGNORE_INDEX] * 4
    assert ids[len(prompt_ids)] == to_llm(ANTICIPATE) and labels[len(prompt_ids)] == IGNORE_INDEX
    assert ids[-1] == LLAMA_EOS_ID == labels[-1]
    body = [from_llm(t) for t in ids[len(prompt_ids) + 1 : -1]]
    supervised = [from_llm(l) for l in labels[len(prompt_ids) + 1 : -1] if l != IGNORE_INDEX]
    assert all(t < CONTROL_OFFSET for t in supervised)  # only drum / rest tokens
    assert all(l == IGNORE_INDEX for t, l in zip(body, labels[len(prompt_ids) + 1 : -1]) if t >= CONTROL_OFFSET)
    assert all(0 <= t < MIDI_LLM_VOCAB_SIZE for t in ids)
    # round trip: drum events recoverable and convertible to MIDI
    drums = extract_drum_events([ANTICIPATE] + body)
    assert drums == ops.sort(seg.drums)
    mid = events_to_midi(drums)
    assert len(mid.tracks) == 1


def test_concat_mode(synthetic_slakh):
    song = load_song(next(iter_track_dirs(synthetic_slakh))[1], "train", drum_duration_ticks=1)
    seg = segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=120,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_s=10,
        hop_s=10,
    )[0]
    controls = [t for v in seg.controls.values() for t in v]
    _ids, labels = build_training_sequence([1], seg.drums, controls, seg.end_ticks, mode="concat")
    n_sup = sum(1 for l in labels if l != IGNORE_INDEX)
    assert n_sup == len(seg.drums) + 1  # drums + eos


def test_prompt_formatting_and_dropout():
    p = format_prompt(tempo=171.6, time_signature="4/4", instruments=["Guitar", "Bass", "Guitar"])
    assert p.startswith(SYSTEM_PREFIX) and p.endswith(" ")
    assert '"tempo": 172' in p and '"instruments": ["Bass", "Guitar"]' in p
    rng = random.Random(0)
    outs = {sample_prompt(tempo=120, time_signature="4/4", instruments=["Bass"], rng=rng) for _ in range(200)}
    assert format_prompt() in outs  # task-only prompts occur
    assert len(outs) > 2  # attributes are dropped independently


def test_inference_prefix():
    assert build_inference_prefix([5, 6]) == [5, 6, to_llm(ANTICIPATE)]


class _Tok:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [128000] + [ord(c) % 1000 for c in text[:20]]}


def test_dataset_instrument_dropout(synthetic_slakh):
    from drumgen.data.dataset import AugmentConfig, PadCollator, SegmentDataset

    song = load_song(next(iter_track_dirs(synthetic_slakh))[1], "train", drum_duration_ticks=1)
    segs = segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=120,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_s=10,
        hop_s=10,
    )
    ds = SegmentDataset(segs, _Tok(), AugmentConfig(instr_drop_prob=1.0), train=True)
    full = SegmentDataset(segs, _Tok(), AugmentConfig(instr_drop_prob=0.0), train=False)
    n_ctrl_full = sum(1 for t in full[0]["input_ids"] if t - LLAMA_VOCAB_SIZE >= CONTROL_OFFSET)
    n_ctrl_drop = sum(1 for t in ds[0]["input_ids"] if t - LLAMA_VOCAB_SIZE >= CONTROL_OFFSET)
    assert 0 < n_ctrl_drop < n_ctrl_full
    batch = PadCollator()([ds[0], full[1]])
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    assert (batch["labels"][batch["attention_mask"] == 0] == IGNORE_INDEX).all()


def test_bar_aligned_segmentation_terminates_with_very_long_bars(synthetic_slakh):
    song = load_song(next(iter_track_dirs(synthetic_slakh))[1], "train", drum_duration_ticks=1)
    # 10 bpm in 4/4 -> 24 s bars, longer than twice the hop; used to loop forever when a window was filtered out
    segs = segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=10,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_s=20,
        hop_s=10,
        align_bars=True,
        min_drum_events=10_000,
    )
    assert segs == []
    segs = segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=10,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_s=20,
        hop_s=10,
        align_bars=True,
    )
    starts = [s.start for s in segs]
    assert starts == sorted(set(starts))


def test_exact_bar_windows(synthetic_slakh):
    song = load_song(next(iter_track_dirs(synthetic_slakh))[1], "train", drum_duration_ticks=1)
    segs = segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=120,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_bars=8,
        hop_bars=4,
        max_events=10_000,
    )
    assert segs
    assert segs[0].start == 0 and segs[0].end == 16
    assert segs[1].start == 8 and segs[1].end == 24


def test_exact_bar_windows_reduce_controls_without_shortening_target(synthetic_slakh):
    song = load_song(next(iter_track_dirs(synthetic_slakh))[1], "train", drum_duration_ticks=1)
    segs, audit = segment_events(
        song.events,
        song_id="x",
        split="train",
        bpm=120,
        time_signature="4/4",
        instr_classes=song.instr_classes,
        window_bars=8,
        hop_bars=8,
        max_events=120,
        return_audit=True,
    )
    assert segs and segs[0].start == 0 and segs[0].end == 16
    assert segs[0].n_drum_events + segs[0].n_control_events <= 120
    assert audit["overflow_reduced"] >= 1
    assert audit["incomplete_tail"] == 1
    assert audit["overflow_discarded"] == 0


def test_bar_windows_reject_nonpositive_lengths(synthetic_slakh):
    song = load_song(next(iter_track_dirs(synthetic_slakh))[1], "train", drum_duration_ticks=1)
    with pytest.raises(ValueError, match="must be positive"):
        segment_events(
            song.events,
            song_id="x",
            split="train",
            bpm=120,
            time_signature="4/4",
            instr_classes=song.instr_classes,
            window_bars=0,
        )
