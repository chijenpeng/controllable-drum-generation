import numpy as np
import pytest
import torch

from drumgen.data.drum_kit import ARTICULATIONS
from drumgen.diffusion import evaluation as masked_eval
from drumgen.diffusion.decoded import decoded_stats, matched_pairs, pool
from drumgen.eval.metrics import _match

T, A, STEP = 192, 22, 0.1
STEP_S = np.arange(T + 1) * STEP


def grid(notes):
    """notes: (step, art, layer, off) -> hit, vel, off int arrays [T, A]."""
    hit, vel, off = (np.zeros((T, A), dtype=np.int64) for _ in range(3))
    for k, a, layer, o in notes:
        hit[k, a], vel[k, a], off[k, a] = 1, layer, o
    return hit, vel, off


# time of a hit = step * 0.1 + (off + 0.5) / 8 * 0.1
GEN = grid(
    [
        (10, 0, 1, 4),  # art 0: 1.05625 s, layer 1
        (30, 0, 1, 0),  # art 0: 3.00625 s, no gold within 50 ms (gold at 3.10625)
        (50, 1, 2, 3),  # art 1: 5.04375 s, identical to gold
        (60, 1, 0, 7),
    ]
)  # art 1: 6.09375 s, gold 6.08125
REF = grid(
    [
        (10, 0, 2, 2),  # art 0: 1.03125 s, layer 2 -> matched (25 ms), velocity wrong, same cell, offset differs by 2
        (31, 0, 1, 0),  # art 0: 3.10625 s
        (50, 1, 2, 3),
        (60, 1, 0, 6),
    ]
)  # offset differs by 1 -> 12.5 ms


def test_matched_pairs_matches_metrics_match():
    assert matched_pairs([0.0, 0.04], [0.03], 0.05) == [(0, 0)]  # greedy: the first gen hit takes the gold hit
    assert matched_pairs([0.0, 1.0], [0.5], 0.05) == []
    assert matched_pairs([], [1.0], 0.05) == [] and matched_pairs([1.0], [], 0.05) == []
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = np.sort(rng.uniform(0, 2, rng.integers(0, 12))), np.sort(rng.uniform(0, 2, rng.integers(0, 12)))
        pairs = matched_pairs(a, b, 0.05)
        assert len(pairs) == _match(a, b, 0.05)
        assert len({i for i, _ in pairs}) == len(pairs) == len({j for _, j in pairs})
        assert all(abs(a[i] - b[j]) <= 0.05 for i, j in pairs)


def test_decoded_stats_hand_computed():
    s = decoded_stats(*GEN, *REF, STEP_S, 0.0)
    assert s["n_matched"] == 3 and s["n_vel_correct"] == 2
    assert s["sum_abs_timing_err_ms"] == pytest.approx(25.0 + 0.0 + 12.5)
    assert list(s["n_matched_art"][:3]) == [1, 2, 0] and list(s["n_vel_correct_art"][:3]) == [0, 2, 0]
    assert s["sum_abs_err_ms_art"][0] == pytest.approx(25.0) and s["sum_abs_err_ms_art"][1] == pytest.approx(12.5)
    assert s["n_cells_both"] == 3  # (10, 0), (50, 1), (60, 1); steps 30 / 31 differ
    assert s["n_cell_vel_correct"] == 2 and s["n_cell_off_correct"] == 1 and s["sum_abs_off_bins"] == 3


def test_pool_ratios_and_per_articulation():
    empty = decoded_stats(*grid([]), *grid([]), STEP_S, 0.0)
    p = pool([decoded_stats(*GEN, *REF, STEP_S, 0.0), decoded_stats(*GEN, *REF, STEP_S, 0.0), empty])
    assert p["n_matched"] == 6 and p["n_cells_both"] == 6
    assert p["vel_acc_matched"] == pytest.approx(2 / 3)
    assert p["mean_abs_timing_err_ms_matched"] == pytest.approx(37.5 / 3)
    assert p["vel_acc_cell"] == pytest.approx(2 / 3) and p["off_acc_cell"] == pytest.approx(1 / 3)
    assert p["mean_abs_off_bins_cell"] == pytest.approx(1.0)
    pa = p["per_articulation"]
    assert pa[ARTICULATIONS[0].name] == {
        "n_matched": 2,
        "vel_acc_matched": 0.0,
        "mean_abs_timing_err_ms_matched": pytest.approx(25.0),
    }
    assert pa[ARTICULATIONS[1].name]["vel_acc_matched"] == 1.0
    assert pa[ARTICULATIONS[1].name]["mean_abs_timing_err_ms_matched"] == pytest.approx(6.25)
    assert pa[ARTICULATIONS[5].name]["vel_acc_matched"] is None
    nothing = pool([empty])
    assert (
        nothing["vel_acc_matched"] is None
        and nothing["off_acc_cell"] is None
        and nothing["mean_abs_off_bins_cell"] is None
    )


@pytest.mark.parametrize("shift", [0.0, 0.5])
def test_matched_counts_agree_with_f1_matching(shift):
    rng = np.random.default_rng(1)
    step_s = STEP_S * (1 + 0.1 * np.sin(np.arange(T + 1) / 7.0))  # non-uniform steps
    for _ in range(5):
        g = [rng.random((T, A)) < 0.05, rng.integers(0, 3, (T, A)), rng.integers(0, 8, (T, A))]
        r = [rng.random((T, A)) < 0.05, rng.integers(0, 3, (T, A)), rng.integers(0, 8, (T, A))]
        g[0], r[0] = g[0].astype(np.int64), r[0].astype(np.int64)
        s = decoded_stats(*g, *r, step_s, shift)
        tg, tr = masked_eval.art_times(*g, step_s, shift), masked_eval.art_times(*r, step_s, shift)
        assert list(s["n_matched_art"]) == [_match(a, b, masked_eval.TOL) for a, b in zip(tg, tr)]
        assert s["n_matched"] == int(s["n_matched_art"].sum())


def _fake_batch(g, r):
    t = lambda x: torch.as_tensor(np.asarray(x))[None]
    gen = {k: t(v) for k, v in zip(("hit", "vel", "off"), g)}
    w = {**{k: t(v) for k, v in zip(("hit", "vel", "off"), r)}, "step_s": t(STEP_S), "beat_s": torch.full((1, 1), 0.5)}
    return gen, w


def test_score_and_summarize_decoded_flag():
    gen, w = _fake_batch(GEN, REF)
    plain = masked_eval.score(gen, 0, w, masked_eval.TOL, 0.0)
    assert "decoded" not in plain
    dec = masked_eval.score(gen, 0, w, masked_eval.TOL, 0.0, decoded=True)
    assert dec["n_gen"] == plain["n_gen"] and dec["art_counts"] == plain["art_counts"]
    assert dec["decoded"]["n_matched"] == sum(tp for tp, _, _ in dec["art_counts"]) == 3
    res = {"rows": [dec], "swap_rows": [], "time": 1.0}
    s = masked_eval.summarize(res, 1)
    assert s["decoded"]["vel_acc_matched"] == pytest.approx(2 / 3) and s["decoded"]["off_acc_cell"] == pytest.approx(
        1 / 3
    )
    s_plain = masked_eval.summarize({"rows": [plain], "swap_rows": [], "time": 1.0}, 1)
    assert "decoded" not in s_plain
    assert {k: v for k, v in s.items() if k != "decoded"} == s_plain
