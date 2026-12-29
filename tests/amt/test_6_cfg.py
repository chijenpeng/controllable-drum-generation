"""Test 6: CFG sampling (cfg_sampling.py) on CPU, fp32, with a trained AMT-Tag adapter (skipped if it is missing).

- Logits: the two-row stepper's rows equal two one-row ``sampling._Stepper`` runs (cond prefix, uncond prefix) after the
  prefix and after a stretch of shared body tokens.
- scale 1 = plain AMT-Tag: same seed, same body token for token as the shared sampler with the full prompt.
- scale 0 = the uncond model: same body as the shared sampler with the task-only prompt.
- scale 3 runs through generate_body's checks (clean [ANTICIPATE] + music body).
- per-tag CFG (cfg_drop): the uncond prefix differs from the request's only in the dropped slot and equals the prompt
  with that field left out; scale 0 = plain AMT-Tag on that prompt, scale 1 = plain AMT-Tag on the request.
- continuation (start_ticks / prefix_drums): 2 bars forced. With the window's own drums as prefix, scale 1 = the shared
  sampler on the request with the same prefix; with REST padding (no prefix_drums, where the request matters), scale 1 =
  the shared sampler on the request and scale 0 = the same on another request.
Windows: the first two of the frozen tag-control table, at most 24 drum events each.
"""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import json
import unittest

import torch

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import tag_tokens as tt
from drumgen.amt.cfg_sampling import _PairStepper, generate_drums_cfg
from drumgen.amt.generate import drop_slots, generate_body, request_prompt, stop_ticks
from drumgen.data.dataset import LazySegments
from drumgen.data.sequence import build_inference_prefix
from drumgen.ar.sampling import SampleConfig, _Stepper, generate_drums
from drumgen.ar.vocab import TIME_OFFSET
from drumgen.paths import DATA_DIR, EVAL_SETS, REPO_ROOT

ADAPTER = REPO_ROOT / "checkpoints" / "amt_tag"
TABLE = EVAL_SETS / "tag_control" / "windows.json"
VAL = DATA_DIR / "processed" / "gigamidi22k_4bar_v2tags" / "validation.jsonl"
MAX_EVENTS = 24


def scfg(seed: int) -> SampleConfig:
    return SampleConfig(
        top_p=0.98, temperature=1.0, kit=True, allow_eos=False, max_events=MAX_EVENTS, seed=seed, max_midi_tokens=1012
    )


@unittest.skipUnless(
    (ADAPTER / "adapter_config.json").is_file() and VAL.is_file(),
    "needs the AMT-Tag adapter and the v2tags validation file",
)
class CfgSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        C.need_amt_weights()
        from drumgen.ar.train import TrainConfig

        torch.manual_seed(0)
        cfg = TrainConfig.from_yaml(C.AMT_TAG_YAML, {"dtype": "float32"})
        cls.model = amt_backbone.load_amt_tag_adapter(ADAPTER, cfg, "cpu")
        segs = LazySegments.from_file(VAL)
        windows = json.loads(TABLE.read_text(encoding="utf-8"))[:2]
        cls.cases = [(w["window"] * 1000, segs[w["index"]]) for w in windows]

    def test_logits_rows_equal_single_runs(self):
        seed, seg = self.cases[0]
        cond = tt.prompt_to_ids(request_prompt(seg))
        uncond = tt.prompt_to_ids(request_prompt(seg, task_only=True))
        self.assertNotEqual(cond, uncond)
        body = generate_body(self.model, seg, request_prompt(seg), scfg(seed))["body"]
        pair, one_c, one_u = _PairStepper(self.model), _Stepper(self.model), _Stepper(self.model)
        lc, lu = pair.feed(
            build_inference_prefix(cond, "anticipate", 0), build_inference_prefix(uncond, "anticipate", 0)
        )
        rc, ru = (
            one_c.feed(build_inference_prefix(cond, "anticipate", 0)),
            one_u.feed(build_inference_prefix(uncond, "anticipate", 0)),
        )
        diffs = [float((lc - rc).abs().max()), float((lu - ru).abs().max())]
        chunk = body[1:61]
        lc, lu = pair.feed(chunk)
        rc, ru = one_c.feed(chunk), one_u.feed(chunk)
        diffs += [float((lc - rc).abs().max()), float((lu - ru).abs().max())]
        C.note(
            "max |logit diff| pair vs single (prefix cond, uncond; +60 tokens cond, uncond):",
            " ".join(f"{d:.2e}" for d in diffs),
        )
        self.assertLess(max(diffs), 1e-3)
        self.assertGreater(float((lc - lu).abs().max()), 1e-2, "cond and uncond rows should differ")

    def test_scale_1_is_plain_and_scale_0_is_task_only(self):
        for seed, seg in self.cases:
            full, task = request_prompt(seg), request_prompt(seg, task_only=True)
            plain = generate_body(self.model, seg, full, scfg(seed))
            s1 = generate_body(self.model, seg, full, scfg(seed), cfg_scale=1.0)
            task_run = generate_body(self.model, seg, task, scfg(seed))
            s0 = generate_body(self.model, seg, full, scfg(seed), cfg_scale=0.0)
            s3 = generate_body(self.model, seg, full, scfg(seed), cfg_scale=3.0)
            C.note(
                f"window seed {seed}: plain {len(plain['body'])} tokens ({plain['stop']}), scale 1 same: "
                f"{s1['body'] == plain['body']}; "
                f"task-only {len(task_run['body'])}, scale 0 same: {s0['body'] == task_run['body']}; "
                f"scale 3 {len(s3['drums']) // 3} events, differs from plain: {s3['body'] != plain['body']}"
            )
            self.assertEqual(s1["body"], plain["body"])
            self.assertEqual(s1["stop"], plain["stop"])
            self.assertEqual(s0["body"], task_run["body"])
            self.assertEqual(s0["stop"], task_run["stop"])

    def test_per_tag_drop(self):
        seg0 = self.cases[0][1]
        cond = tt.prompt_to_ids(request_prompt(seg0))
        uncond = drop_slots(cond, ("density",))
        self.assertEqual([tt.SLOTS[i] for i, (a, b) in enumerate(zip(cond, uncond)) if a != b], ["density"])
        self.assertEqual(uncond, tt.prompt_to_ids(request_prompt(seg0, drop=["density"])))
        with self.assertRaises(ValueError):
            drop_slots(cond, ("instruments",))  # no slot: AMT does not read it
        with self.assertRaises(ValueError):
            generate_body(self.model, seg0, request_prompt(seg0), scfg(0), cfg_drop=("density",))  # no cfg_scale
        distinct = 0
        for seed, seg in self.cases:  # request density 5, as the protocol asks; uncond = the same request, density NA
            req, no_density = request_prompt(seg, {"density": 5}), request_prompt(seg, {"density": 5}, ["density"])
            plain = generate_body(self.model, seg, req, scfg(seed))
            plain_drop = generate_body(self.model, seg, no_density, scfg(seed))
            s1 = generate_body(self.model, seg, req, scfg(seed), cfg_scale=1.0, cfg_drop=("density",))
            s0 = generate_body(self.model, seg, req, scfg(seed), cfg_scale=0.0, cfg_drop=("density",))
            distinct += plain_drop["body"] != plain["body"]
            C.note(
                f"per-tag (density) window seed {seed}: scale 1 = plain: {s1['body'] == plain['body']}; scale 0 = "
                f"density-NA prompt: {s0['body'] == plain_drop['body']} (that prompt's output differs from the "
                f"request's: {plain_drop['body'] != plain['body']})"
            )
            self.assertEqual(s1["body"], plain["body"])
            self.assertEqual(s0["body"], plain_drop["body"])
        self.assertGreater(distinct, 0, "no window tells the density-NA prompt from the request: weak check")

    def test_prefix_continuation(self):
        """start_ticks (listen_song.py's continuation), 2 bars forced. With the window's own first 2 bars as
        prefix_drums: scale 1 = the shared sampler on the request with the same prefix. A 2-bar drum prefix makes the
        model play the same whatever the request, so the two rows are told apart with the REST padding the samplers
        force when there is no prefix_drums (the same forcing code): scale 1 = the shared sampler on the request,
        scale 0 = the same on another request (density 5, intensity 5, ride), which there plays differently."""
        distinct = 0
        for seed, seg in self.cases:
            num, den = (int(v) for v in seg.time_signature.split("/"))
            start = 2 * round(60.0 / seg.bpm * 4 / den * num * 100)
            prefix = [
                x
                for t, d, n in zip(seg.drums[0::3], seg.drums[1::3], seg.drums[2::3])
                if t - TIME_OFFSET < start
                for x in (t, d, n)
            ]
            self.assertTrue(prefix, "the window has no drums in its first 2 bars")
            controls = [t for i in sorted(seg.controls) for t in seg.controls[i]]
            full = request_prompt(seg)
            other = request_prompt(seg, {"density": 5, "intensity": 5, "timekeeper": "ride"})

            def repo(prompt, pre):
                c = scfg(seed)
                c.start_ticks = start
                return generate_drums(
                    self.model,
                    amt_backbone.PrefixTokenizer(),
                    prompt,
                    controls,
                    stop_ticks(seg),
                    c,
                    prefix_drums=pre,
                    return_body=True,
                    backbone=amt_backbone.AMT_TAG,
                )[1]

            def cfg(scale, pre):
                c = scfg(seed)
                c.start_ticks = start
                return generate_drums_cfg(
                    self.model,
                    tt.prompt_to_ids(full),
                    tt.prompt_to_ids(other),
                    controls,
                    stop_ticks(seg),
                    c,
                    scale,
                    amt_backbone.AMT_TAG,
                    prefix_drums=pre,
                )[1]

            with_prefix = repo(full, prefix)
            rest_full, rest_other = repo(full, None), repo(other, None)
            checks = {
                "prefix, scale 1 = request": cfg(1.0, prefix) == with_prefix,
                "REST, scale 1 = request": cfg(1.0, None) == rest_full,
                "REST, scale 0 = other request": cfg(0.0, None) == rest_other,
            }
            distinct += rest_full != rest_other
            C.note(
                f"continuation window seed {seed}: {len(prefix) // 3} prefix drum events before tick {start}; "
                f"{checks}; the two requests differ after REST padding: {rest_full != rest_other}"
            )
            self.assertTrue(all(checks.values()), checks)
        self.assertGreater(distinct, 0, "no window tells the two requests apart: weak check")


if __name__ == "__main__":
    unittest.main(verbosity=2)
