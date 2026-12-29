"""Song-level tune / holdout split of the validation set, and helpers to restrict evaluation to a split."""

from __future__ import annotations

import json

import numpy as np


def split_songs(song_ids: list[str], seed: int = 0) -> dict:
    """song_ids: one entry per window (dataset order). Songs are shuffled with ``seed`` and cut in half
    (ceil half -> tune). Returns {"tune": {"songs": [...], "windows": [...]}, "holdout": {...}}."""
    songs = sorted(set(song_ids))
    perm = np.random.default_rng(seed).permutation(len(songs))
    n_tune = (len(songs) + 1) // 2
    tune = {songs[i] for i in perm[:n_tune]}
    out = {k: {"songs": [], "windows": []} for k in ("tune", "holdout")}
    for s in songs:
        out["tune" if s in tune else "holdout"]["songs"].append(s)
    for i, s in enumerate(song_ids):
        out["tune" if s in tune else "holdout"]["windows"].append(i)
    return out


def load_split(path: str, which: str) -> dict:
    """-> {"songs": [...], "windows": [...]} of ``which`` (tune | holdout)."""
    return json.load(open(path))[which]


def spread(indices: list[int], n: int | None) -> list[int]:
    """Up to n indices spread evenly over the (sorted) list; all of them if n is None or large enough."""
    idx = sorted(indices)
    if n is None or n >= len(idx):
        return idx
    return [idx[int(i)] for i in np.linspace(0, len(idx) - 1, n).round()]
