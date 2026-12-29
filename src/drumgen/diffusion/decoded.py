"""Decoded-output metrics: velocity and micro-timing quality on the hits that the onset F1 already matches.

``metrics._match`` only counts matches. Here the same greedy one-to-one matching (per articulation, on the times
``export.grid_notes`` decodes, tolerance ``tol`` seconds) also returns WHICH pairs matched, so that on those pairs we
can score the velocity layer (exact) and the absolute timing error in ms. The same-cell stats compare grid cells where
generated and gold both hit (same step, same articulation): velocity layer, offset bin, |offset difference| in bins.

``decoded_stats`` returns SUMS for one window; ``pool`` adds them over windows and forms the ratios.
"""

from __future__ import annotations

import numpy as np

from drumgen.data.drum_kit import ARTICULATIONS
from drumgen.diffusion.export import grid_notes

A = len(ARTICULATIONS)


def matched_pairs(t_gen, t_ref, tol: float) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of two sorted onset arrays, identical to ``metrics._match`` but returning the pairs
    (i, j)."""
    i = j = 0
    pairs = []
    while i < len(t_gen) and j < len(t_ref):
        d = t_gen[i] - t_ref[j]
        if abs(d) <= tol:
            pairs.append((i, j))
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return pairs


def _by_art(hit, vel, off, step_s, shift: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per articulation: (times, velocity layers), times sorted as ``evaluation.art_times`` builds them."""
    t, v = [[] for _ in range(A)], [[] for _ in range(A)]
    for time_s, a, layer in grid_notes(hit, vel, off, step_s, shift):
        t[a].append(time_s)
        v[a].append(layer)
    return [(np.array(x, dtype=np.float64), np.array(y, dtype=np.int64)) for x, y in zip(t, v)]


def decoded_stats(
    gen_hit, gen_vel, gen_off, ref_hit, ref_vel, ref_off, step_s, shift: float = 0.0, tol: float = 0.05
) -> dict:
    """Sums for ONE window (pool them with ``pool``). Keys: n_matched, n_vel_correct, sum_abs_timing_err_ms,
    n_matched_art / n_vel_correct_art / sum_abs_err_ms_art ([A] arrays), n_cells_both, n_cell_vel_correct,
    n_cell_off_correct,
    sum_abs_off_bins."""
    gen, ref = _by_art(gen_hit, gen_vel, gen_off, step_s, shift), _by_art(ref_hit, ref_vel, ref_off, step_s, shift)
    n_m, n_v, s_e = np.zeros(A, np.int64), np.zeros(A, np.int64), np.zeros(A, np.float64)
    for a, ((tg, vg), (tr, vr)) in enumerate(zip(gen, ref)):
        pairs = matched_pairs(tg, tr, tol)
        if not pairs:
            continue
        ii, jj = (np.array(x) for x in zip(*pairs))
        n_m[a] = len(pairs)
        n_v[a] = int((vg[ii] == vr[jj]).sum())
        s_e[a] = float(np.abs(tg[ii] - tr[jj]).sum() * 1000.0)
    both = np.asarray(gen_hit).astype(bool) & np.asarray(ref_hit).astype(bool)
    go, ro = np.asarray(gen_off)[both].astype(np.int64), np.asarray(ref_off)[both].astype(np.int64)
    return {
        "n_matched": int(n_m.sum()),
        "n_vel_correct": int(n_v.sum()),
        "sum_abs_timing_err_ms": float(s_e.sum()),
        "n_matched_art": n_m,
        "n_vel_correct_art": n_v,
        "sum_abs_err_ms_art": s_e,
        "n_cells_both": int(both.sum()),
        "n_cell_vel_correct": int((np.asarray(gen_vel)[both] == np.asarray(ref_vel)[both]).sum()),
        "n_cell_off_correct": int((go == ro).sum()),
        "sum_abs_off_bins": int(np.abs(go - ro).sum()),
    }


def _ratio(num, den):
    return float(num / den) if den else None


def pool(stats: list[dict]) -> dict:
    """Sum ``decoded_stats`` dicts over windows and form the ratios (None when nothing matched)."""
    s = {k: sum(d[k] for d in stats) for k in stats[0]}
    out = {
        "n_matched": int(s["n_matched"]),
        "n_cells_both": int(s["n_cells_both"]),
        "vel_acc_matched": _ratio(s["n_vel_correct"], s["n_matched"]),
        "mean_abs_timing_err_ms_matched": _ratio(s["sum_abs_timing_err_ms"], s["n_matched"]),
        "vel_acc_cell": _ratio(s["n_cell_vel_correct"], s["n_cells_both"]),
        "off_acc_cell": _ratio(s["n_cell_off_correct"], s["n_cells_both"]),
        "mean_abs_off_bins_cell": _ratio(s["sum_abs_off_bins"], s["n_cells_both"]),
    }
    out["per_articulation"] = {
        a.name: {
            "n_matched": int(s["n_matched_art"][i]),
            "vel_acc_matched": _ratio(s["n_vel_correct_art"][i], s["n_matched_art"][i]),
            "mean_abs_timing_err_ms_matched": _ratio(s["sum_abs_err_ms_art"][i], s["n_matched_art"][i]),
        }
        for i, a in enumerate(ARTICULATIONS)
    }
    return out
