"""Test 7: the stop rule (amt.generate.stop_ticks, cut_at_stop) on CPU, fp32, with a trained AMT-Tag adapter.

- stop_ticks: the first onset at or after half a 16th (60 / bpm / 8 s) before the window end; by h
and on made-up windows, and
  on every reference-match and tag-control window, which must be 4 whole bars at their bpm for that 16th to be the
  labeller's grid.
- cut_at_stop = stopping there: the shared sampler stopping at end_ticks, cut by cut_at_stop, gives exactly the body,
  drums and stop reason of generate_body with the same seed; the same for CFG (generate_drums_cfg at end_ticks vs
  generate_body with cfg_scale 3).
Windows: reference-match windows whose bar line is end_ticks - 1, where events pile up at the end, until two plain
outputs and one CFG output are cut (at most 8 windows).
"""

import amt_common as C  # noqa: I001  (first: CPU only, paths)

import json
import time
import unittest
from types import SimpleNamespace

import torch

from drumgen.amt import backbone as amt_backbone
from drumgen.amt import eval_quality
from drumgen.amt import generate as g
from drumgen.amt import tag_tokens as tt
from drumgen.amt.cfg_sampling import generate_drums_cfg
from drumgen.data.dataset import LazySegments
from drumgen.data.sequence import extract_drum_events
from drumgen.ar.sampling import SampleConfig, generate_drums
from drumgen.paths import EVAL_SETS, REPO_ROOT

ADAPTER = REPO_ROOT / "checkpoints" / "amt_tag"
TABLE = EVAL_SETS / "tag_control" / "windows.json"
VAL = eval_quality.VAL


def scfg(seed: int) -> SampleConfig:  # the protocol's sampling
    return SampleConfig(
        top_p=0.98, temperature=1.0, kit=True, allow_eos=False, max_events=600, seed=seed, max_midi_tokens=g.MAX_BODY
    )


def bar_line_offset(seg) -> int:
    """Where the window was cut minus end_ticks."""
    return round(seg.end * 100) - round(seg.start * 100) - seg.end_ticks


@unittest.skipUnless(VAL.is_file(), "needs the v2tags validation file")
class StopTicks(unittest.TestCase):
    def test_by_hand(self):
        for bpm, end, want in [(120, 800, 794), (125, 800, 794), (100, 960, 953), (90, 1067, 1059), (200, 480, 477)]:
            seg = SimpleNamespace(bpm=bpm, end_ticks=end, song_id="x", start=0.0)
            self.assertEqual(g.stop_ticks(seg), want, (bpm, end))
        with self.assertRaises(ValueError):
            g.stop_ticks(SimpleNamespace(bpm=0, end_ticks=800, song_id="x", start=0.0))

    def test_eval_windows_are_whole_bars(self):
        segs = LazySegments.from_file(VAL)
        idx = eval_quality.select_windows(segs, 150)
        idx += [w["index"] for w in json.loads(TABLE.read_text(encoding="utf-8"))]
        worst = 0.0
        for i in idx:
            s = segs[i]
            num, den = (int(v) for v in s.time_signature.split("/"))
            bar = 100 * 60 / s.bpm * 4 / den * num
            sixteenth = 100 * 60 / s.bpm / 4
            worst = max(worst, abs(s.end_ticks - 4 * bar))
            self.assertAlmostEqual(bar / sixteenth, round(num * 16 / den), delta=1e-6)  # drum_labels' n_slots
            stop = g.stop_ticks(s)
            self.assertTrue(s.end_ticks - sixteenth / 2 <= stop < s.end_ticks - sixteenth / 2 + 1, (i, stop))
        C.note(f"{len(idx)} windows: |end_ticks - 4 bars| at most {worst:.2f} ticks")
        self.assertLessEqual(worst, 0.5 + 0.1 + 1e-6)  # end_ticks is rounded; start and end are stored to 1 ms


@unittest.skipUnless(
    (ADAPTER / "adapter_config.json").is_file() and VAL.is_file(),
    "needs the AMT-Tag adapter and the v2tags validation file",
)
class CutEqualsStop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        C.need_amt_weights()
        from drumgen.ar.train import TrainConfig

        torch.manual_seed(0)
        cfg = TrainConfig.from_yaml(C.AMT_TAG_YAML, {"dtype": "float32"})
        cls.model = amt_backbone.load_amt_tag_adapter(ADAPTER, cfg, "cpu")
        segs = LazySegments.from_file(VAL)
        cls.cases = [(i, segs[i]) for i in eval_quality.select_windows(segs, 150) if bar_line_offset(segs[i]) == -1]

    def check(self, old_body: list[int], old_stop: str, new: dict) -> bool:
        cut, was_cut = g.cut_at_stop(old_body, new["stop_ticks"])
        self.assertEqual(new["body"], cut)
        self.assertEqual(new["drums"], extract_drum_events(cut))
        self.assertEqual(new["stop"], "end" if was_cut else old_stop)
        return was_cut

    def test_plain_and_cfg(self):
        """Pairs on the windows in order, plain until two outputs are cut and CFG w3 until one is (each sampler must
        be checked on a cut, not only on outputs the stop leaves alone)."""
        self.assertGreater(len(self.cases), 0)
        n_cut = n_cfg_cut = 0
        for i, seg in self.cases[:8]:
            t0 = time.time()
            prompt = g.request_prompt(seg)
            controls = [t for k in sorted(seg.controls) for t in seg.controls[k]]
            msg = f"window {i}, stop at {g.stop_ticks(seg)} of {seg.end_ticks}:"
            if n_cut < 2:
                info: dict = {}
                _, old = generate_drums(
                    self.model,
                    amt_backbone.PrefixTokenizer(),
                    prompt,
                    controls,
                    seg.end_ticks,
                    scfg(1000 * i),
                    return_body=True,
                    backbone=amt_backbone.AMT_TAG,
                    info=info,
                )
                new = g.generate_body(self.model, seg, prompt, scfg(1000 * i))
                was_cut = self.check(old, info["stop"], new)
                n_cut += was_cut
                msg += f" plain old {len(old)} tokens ({info['stop']}), "
                f"new {len(new['body'])} ({new['stop']}), cut {was_cut};"
            if n_cfg_cut < 1:
                cond = tt.prompt_to_ids(prompt)
                uncond = tt.prompt_to_ids(g.request_prompt(seg, task_only=True))
                info = {}
                _, old_c = generate_drums_cfg(
                    self.model,
                    cond,
                    uncond,
                    controls,
                    seg.end_ticks,
                    scfg(1000 * i),
                    3.0,
                    amt_backbone.AMT_TAG,
                    info=info,
                )
                new_c = g.generate_body(self.model, seg, prompt, scfg(1000 * i), cfg_scale=3.0)
                was_cut = self.check(old_c, info["stop"], new_c)
                n_cfg_cut += was_cut
                msg += f" CFG w3 old {len(old_c)} ({info['stop']}), "
                f"new {len(new_c['body'])} ({new_c['stop']}), cut {was_cut}"
            C.note(msg + f" ({time.time() - t0:.0f}s)")
            if n_cut >= 2 and n_cfg_cut >= 1:
                break
        self.assertGreater(n_cut, 0, "no plain output was cut: the check is trivial")
        self.assertGreater(n_cfg_cut, 0, "no CFG output was cut: the check is trivial")


if __name__ == "__main__":
    unittest.main(verbosity=2)
