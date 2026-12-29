"""Test 3: safety. The prefix ids can never be sampled (kit on and off, every triplet position), and
extract_drum_events returns exactly the drums on the full sequence (prefix + flag + music) and on the body."""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import unittest
from types import SimpleNamespace

import torch
from anticipation import ops

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import generate as amt_generate
from drumgen.amt import tag_tokens as tt
from drumgen.data.prompt import format_prompt
from drumgen.data.sequence import build_training_sequence, extract_drum_events
from drumgen.ar.sampling import SampleConfig, _mask_for_position, generate_drums
from drumgen.ar.vocab import (
    ANTICIPATE,
    CONTROL_OFFSET,
    DRUM_INSTR,
    MAX_TIME,
    TIME_OFFSET,
    VOCAB_SIZE,
    note_instrument,
    note_pitch,
)

K = tt.N_PREFIX


class PrefersPrefix(torch.nn.Module):
    """A stand-in LM whose logits put +50 on every prefix id (they would win every draw if allowed)."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        g = torch.Generator().manual_seed(0)
        base = torch.randn(VOCAB_SIZE, generator=g)
        base[TIME_OFFSET : TIME_OFFSET + MAX_TIME] = -0.01 * torch.arange(MAX_TIME, dtype=torch.float)  # short steps
        base[list(tt.PREFIX_IDS)] = 50.0
        self.base = base
        self.fed = []

    def forward(self, input_ids, past_key_values=None, use_cache=True):
        self.fed.append(input_ids[0].tolist())
        return SimpleNamespace(
            logits=self.base.expand(1, input_ids.shape[1], VOCAB_SIZE), past_key_values=past_key_values
        )


class Safety(unittest.TestCase):
    def test_prefix_ids_are_masked_at_every_position(self):
        ids = torch.tensor(tt.PREFIX_IDS)
        n = 0
        for kit in (True, False):
            for fixed in (None, 1):
                cfg = SampleConfig(kit=kit, fixed_duration=fixed)
                for pos in (0, 1, 2):  # time, duration, note
                    for now in (0, 777, MAX_TIME - 1):
                        mask = _mask_for_position(torch.zeros(VOCAB_SIZE), pos, now, cfg)
                        self.assertTrue(torch.isneginf(mask[ids]).all(), (kit, fixed, pos, now))
                        self.assertTrue(torch.isfinite(mask).any())
                        n += 1
        self.assertEqual(
            amt_backbone.AMT_TAG.offset, 0
        )  # the sampler masks logits[0:55028], which holds every prefix id
        self.assertTrue(all(i < VOCAB_SIZE for i in tt.PREFIX_IDS))
        C.note(f"test 3: 82 prefix ids masked in all {n} (kit on/off x duration free/fixed x time/dur/note x 3 times)")

    def test_sampler_never_emits_prefix_ids(self):
        seg = C.val_segments(step=50)[3]
        prompt = format_prompt(tempo=seg.bpm, time_signature=seg.time_signature, tags=seg.tags)
        controls = [t for i in sorted(seg.controls) for t in seg.controls[i]]
        events = {}
        for kit in (True, False):
            model = PrefersPrefix()
            drums, body = generate_drums(
                model,
                amt_backbone.PrefixTokenizer(),
                prompt,
                controls,
                seg.end_ticks,
                SampleConfig(kit=kit, seed=0, max_events=40, max_midi_tokens=1012),
                return_body=True,
                backbone=amt_backbone.AMT_TAG,
            )
            self.assertEqual(model.fed[0], tt.prompt_to_ids(prompt) + [ANTICIPATE])  # prefix + flag fed first
            self.assertFalse(set(body) & set(tt.PREFIX_IDS))
            self.assertGreater(len(drums), 0)
            self.assertEqual(drums, extract_drum_events(body))
            self.assertTrue(all(note_instrument(n) == DRUM_INSTR for n in drums[2::3]))
            if kit:
                self.assertTrue(all(note_pitch(n) < 88 for n in drums[2::3]))
            events[kit] = (len(drums) // 3, len(body))
        C.note(
            f"test 3: sampler with a model that puts +50 on the prefix ids: no prefix id in the body "
            f"(kit on: {events[True][0]} events / {events[True][1]} tokens, kit off: {events[False][0]} / "
            f"{events[False][1]})"
        )
        # amt.generate refuses kit=False and decodes only the body
        with self.assertRaises(AssertionError):
            amt_generate.generate_body(PrefersPrefix(), seg, prompt, SampleConfig(kit=False))
        res = amt_generate.generate_body(PrefersPrefix(), seg, prompt, SampleConfig(kit=True, seed=1, max_events=40))
        self.assertEqual(res["prefix"], tt.prompt_to_ids(prompt))
        self.assertEqual(res["body"][0], ANTICIPATE)
        self.assertEqual(res["drums"], extract_drum_events(res["body"]))

    def test_extract_drum_events_full_sequence_and_body(self):
        segs = C.val_segments()
        prefix_ids = set(tt.PREFIX_IDS)
        n = 0
        for seg in segs:
            classes = [seg.instr_classes.get(i, "Unknown") for i in sorted(seg.controls)]
            prompt = format_prompt(tempo=seg.bpm, time_signature=seg.time_signature, instruments=classes, tags=seg.tags)
            controls = [t for i in sorted(seg.controls) for t in seg.controls[i]]
            # music never uses a prefix id (drums, and accompaniment as it appears after the control shift)
            self.assertFalse((set(seg.drums) | {t + CONTROL_OFFSET for t in controls}) & prefix_ids)
            ids, _ = build_training_sequence(
                tt.prompt_to_ids(prompt),
                seg.drums,
                controls,
                seg.end_ticks,
                eos_id=None,
                offset=0,
                max_midi_tokens=1012,
            )
            truth = ops.sort(seg.drums)
            self.assertEqual(extract_drum_events(ids), truth)  # full sequence: prefix + flag + music
            self.assertEqual(extract_drum_events(ids[K:]), truth)  # body: flag + music
            n += 1
        C.note(f"test 3: extract_drum_events = the window's drums on {n:,} windows (full sequence and body)")


if __name__ == "__main__":
    unittest.main()
