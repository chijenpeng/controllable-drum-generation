import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from _masked_util import make_dir

from drumgen.ar.vocab import TIME_OFFSET, TIME_RESOLUTION
from drumgen.data import drum_kit
from drumgen.diffusion.data import A, ShardDataset, T
from drumgen.diffusion.export import TICKS_PER_BEAT, grid_notes, grid_to_events, grid_to_midi
from drumgen.eval.metrics import Hits, evaluate_pair

ROOT = Path(__file__).parents[1]


def random_grid(seed=0):
    rng = np.random.default_rng(seed)
    hit = (rng.random((T, A)) < 0.05).astype(np.uint8)
    vel = (rng.integers(0, 4, (T, A)) * hit).astype(np.uint8)
    off = (rng.integers(0, 8, (T, A)) * hit).astype(np.int8)
    dur = rng.uniform(0.02, 0.06, T) * np.repeat([1, 1.2, 0.9, 1.5], 48)  # tempo changes between bars
    step_s = np.concatenate([[100.0], 100.0 + np.cumsum(dur)]).astype(np.float32)
    return hit, vel, off, step_s


def midi_notes(mid):
    """(seconds, pitch, velocity) of the note-ons, at the fixed 120 bpm of the export."""
    t, out = 0, []
    for m in mid.tracks[0]:
        t += m.time
        if m.type == "note_on":
            out.append((t / (2 * TICKS_PER_BEAT), m.note, m.velocity))
    return out


def test_midi_roundtrip_matches_formula_within_1ms():
    hit, vel, off, step_s = random_grid()
    got = sorted(midi_notes(grid_to_midi(hit, vel, off, step_s)))
    s64 = step_s.astype(np.float64)
    want = []
    for k, a in zip(*np.nonzero(hit)):
        t = s64[k] + (off[k, a] + 0.5) / 8 * (s64[k + 1] - s64[k]) - s64[0]
        art = drum_kit.ARTICULATIONS[a]
        want.append((t, art.gm_pitch, drum_kit.LAYER_VELOCITY[vel[k, a]]))
    want.sort()
    assert len(got) == len(want) == int(hit.sum())
    for (tg, pg, vg), (tw, pw, vw) in zip(
        sorted(got, key=lambda x: (round(x[0], 4), x[1])), sorted(want, key=lambda x: (round(x[0], 4), x[1]))
    ):
        assert abs(tg - tw) < 1e-3 and (pg, vg) == (pw, vw)


def test_events_are_scoreable_by_metrics():
    hit, vel, off, step_s = random_grid(1)
    ev = grid_to_events(hit, vel, off, step_s)
    assert len(ev) == 3 * int(hit.sum())
    hits = Hits.from_events(drum_kit.kit_events_to_gm(ev)[0])
    assert hits.n == int(hit.sum())
    notes = grid_notes(hit, vel, off, step_s)
    assert all(abs((e - TIME_OFFSET) / TIME_RESOLUTION - n[0]) <= 0.005 + 1e-9 for e, n in zip(ev[0::3], notes))
    m = evaluate_pair(ev, ev, bpm=120, time_signature="4/4", duration_s=float(step_s[-1] - step_s[0]), kit=True)
    assert m["onset_f1_class"] == 1.0
    # swapping kick <-> snare at the right times scores zero in the class-matched F1
    sw = hit.copy()
    sw[:, [0, 1]] = sw[:, [1, 0]]
    ev2 = grid_to_events(sw, np.where(sw, 1, 0).astype(np.uint8), off, step_s)
    m2 = evaluate_pair(ev2, ev, bpm=120, time_signature="4/4", duration_s=10.0, kit=True)
    assert m2["onset_f1_class"] < m["onset_f1_class"]


def test_scripts_evaluate_accepts_exported_manifest(tmp_path):
    ds = ShardDataset(make_dir(tmp_path / "d", 4, 2), "train")
    rows = []
    for i in range(3):
        w = ds[i]
        g = [w[k].numpy() for k in ("hit", "vel", "off")]
        ev = grid_to_events(*g, w["step_s"].numpy())
        rows.append(
            {
                "gen": ev,
                "ref": ev,
                "bpm": 60 / float(w["beat_s"][0]),
                "time_signature": "4/4",
                "duration_s": 8.0,
                "kit": True,
                "ref_kit": True,
                "dir": f"w{i}",
                "song_id": "synth",
                "tags": {},
            }
        )
    man = tmp_path / "manifest.jsonl"
    man.write_text("".join(json.dumps(r) + "\n" for r in rows))
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "eval" / "evaluate.py"), "--manifest", str(man)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])},
    )
    assert r.returncode == 0, r.stderr
    assert (
        "onset_f1" in r.stdout
        and json.load(open(tmp_path / "metrics.json"))["aggregate"]["onset_f1_class"]["mean"] == 1.0
    )


def test_centred_grid_times_are_relative_to_the_window_start_not_step_s0():
    """grid format v0.1 (shift 0.5): step_s[0] is half a step before the window start; a quantized hit is in bin 4."""
    step = 0.04
    step_s = np.arange(T + 1) * step - 0.5 * step + 100.0  # window starts at 100.0
    hit = np.zeros((T, A), np.uint8)
    off = np.zeros((T, A), np.int8)
    vel = np.zeros((T, A), np.uint8)
    for k in (0, 5, 48):  # grid points 0, 5, 48 -> t = 0, 0.2, 1.92 s
        hit[k, 0], off[k, 0] = 1, 4
    ts = [t for t, _, _ in grid_notes(hit, vel, off, step_s, shift=0.5)]
    assert np.allclose(ts, [0.0 + step / 16, 0.2 + step / 16, 1.92 + step / 16], atol=1e-5)
    assert np.allclose([t for t, _, _ in grid_notes(hit, vel, off, step_s)], np.array(ts) + step / 2, atol=1e-5)
    off[0, 0] = 0  # 0.45 step before the start: clamped to 0, never negative
    hit0 = hit.copy()
    hit0[5:, 0] = 0
    assert grid_notes(hit0, vel, off, step_s, shift=0.5)[0][0] == 0.0
    assert all(e >= TIME_OFFSET for e in grid_to_events(hit0, vel, off, step_s, 0.5)[0::3])
    assert grid_to_midi(hit0, vel, off, step_s, 0.5).tracks[0]
