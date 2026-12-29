"""Grid shards (spec: docs/grid_format.md): memory-mapped npz loader, tag encoding, synthetic shard generator.

A shard is ``*.npz`` (hit, vel, off, acc, step_s, beat_s stacked over N windows) plus a same-named ``*.jsonl`` with one
line per window (``split``, ``tags``, ...). ``off`` is the micro-timing bin (0..7), not an on/off flag.
"""

from __future__ import annotations

import argparse
import json
import struct
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from drumgen.data.drum_kit import ARTICULATIONS, N_LAYERS
from drumgen.data.drum_labels import CONTROL_KEYS, FEEL_ORDER, GROOVES, SUB_ORDER, TK_VALUES

T, BAR, N_BARS = 192, 48, 4  # steps per window / per bar / bars per window
A = len(ARTICULATIONS)  # 22
N_VEL, N_OFF, ACC_DIM = N_LAYERS, 8, 56
TAG_FIELDS = tuple(CONTROL_KEYS)
TAG_VALUES = {
    "groove": GROOVES,
    "density": (1, 2, 3, 4, 5),
    "intensity": (1, 2, 3, 4, 5),
    "fills": (1, 2, 3),
    "crashes": (1, 2, 3),
    "timekeeper": TK_VALUES,
    "subdivision": SUB_ORDER,
    "feel": FEEL_ORDER,
}
assert set(TAG_FIELDS) == set(TAG_VALUES)


def tag_index(tags: dict) -> list[int]:
    """drum_labels tags -> one index per field; 0 = NULL (None / missing), else 1 + position in TAG_VALUES."""
    out = []
    for f in TAG_FIELDS:
        v = tags.get(f)
        out.append(0 if v is None else 1 + TAG_VALUES[f].index(v))
    return out


def open_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Memory-map every member of an uncompressed ``np.savez`` file (random access, no RAM copy).
    A compressed file (``savez_compressed``) cannot be mapped and is loaded fully."""
    out = {}
    with zipfile.ZipFile(path) as z, open(path, "rb") as f:
        for info in z.infolist():
            if info.compress_type != zipfile.ZIP_STORED:
                return dict(np.load(path))
            f.seek(info.header_offset)
            n, m = struct.unpack("<HH", f.read(30)[26:30])
            f.seek(info.header_offset + 30 + n + m)
            ver = np.lib.format.read_magic(f)
            read = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
            shape, _, dtype = read(f)
            out[info.filename.removesuffix(".npy")] = np.memmap(path, dtype, "r", offset=f.tell(), shape=shape)
    return out


class ShardDataset(Dataset):
    """All windows of one split over ``data_dir/*.npz``. Arrays stay uint8/int8 on disk and in the batch; the
    training loop converts to int64 on the device. Memmaps are opened lazily, so DataLoader workers are cheap."""

    def __init__(self, data_dir: str | Path, split: str | None = None):
        self.paths = sorted(Path(data_dir).glob("*.npz"))
        if not self.paths:
            raise FileNotFoundError(f"no *.npz shards in {data_dir}")
        shard, row, tags = [], [], []
        for s, p in enumerate(self.paths):
            for r, line in enumerate(open(p.with_suffix(".jsonl"))):
                rec = json.loads(line)
                if split is None or rec["split"] == split:
                    shard.append(s), row.append(r), tags.append(tag_index(rec["tags"]))
        self.shard, self.row = np.array(shard, np.int32), np.array(row, np.int32)
        self.tags = np.array(tags, np.int8).reshape(-1, len(TAG_FIELDS))
        self._open: dict[int, dict] = {}

    def __len__(self) -> int:
        return len(self.shard)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        s, r = int(self.shard[i]), int(self.row[i])
        if s not in self._open:
            self._open[s] = open_npz(self.paths[s])
        z = self._open[s]
        item = {k: torch.from_numpy(np.array(z[k][r])) for k in ("hit", "vel", "off", "acc", "step_s", "beat_s")}
        item["tags"] = torch.from_numpy(self.tags[i].astype(np.int64))
        return item


def to_device(batch: dict, device) -> dict:
    """uint8/int8 grids -> int64 (acc -> float32) on the device."""
    out = {k: v.to(device).long() for k, v in batch.items() if k in ("hit", "vel", "off", "tags")}
    out["acc"] = batch["acc"].to(device).float()
    out["beat_s"], out["step_s"] = batch["beat_s"].to(device).float(), batch["step_s"].to(device).float()
    return out


# ---- synthetic shards (tests and CPU smoke runs): a rock-ish kit with tags consistent with the pattern -------------
def make_synthetic_shard(path: str | Path, n: int = 64, seed: int = 0, split: str = "train") -> Path:
    """Write ``path.npz`` + ``path.jsonl`` with n windows that follow the grid_format.md spec exactly."""
    path = Path(path)
    rng = np.random.default_rng(seed)
    idx = {a.name: i for i, a in enumerate(ARTICULATIONS)}
    hit = np.zeros((n, T, A), np.uint8)
    vel, off = np.zeros_like(hit), np.zeros((n, T, A), np.int8)
    acc = np.zeros((n, T, ACC_DIM), np.uint8)
    step_s, beat_s, recs = np.zeros((n, T + 1), np.float32), np.zeros((n, N_BARS), np.float32), []
    steps = np.arange(T)
    for w in range(n):
        beat = 60.0 / rng.uniform(70, 160)
        beat_s[w] = beat * (1 + 0.05 * np.arange(N_BARS) * (rng.random() < 0.3))  # sometimes a tempo ramp
        dur = np.repeat(beat_s[w] / 12, BAR)
        start = rng.uniform(0, 100)
        step_s[w] = start + np.concatenate([[0], np.cumsum(dur)])
        sixteenth = rng.random() < 0.5
        pos = steps % BAR
        patt = {
            "kick": (pos % 24 == 0) | ((pos % 12 == 0) & (rng.random(T) < 0.15)),
            "snare": (pos % 24 == 12),
            "hh_closed_bow": (pos % (3 if sixteenth else 6) == 0),
        }
        fill = rng.random() < 0.3
        if fill:
            patt["tom1"] = (steps >= T - 12) & (steps % 3 == 0)
            patt["snare"] = patt["snare"] & (steps < T - 12)
        if rng.random() < 0.5:
            patt["crash1_bow"] = steps == 0
        for name, m in patt.items():
            a = idx[name]
            hit[w, m, a] = 1
            vel[w, m, a] = np.clip(rng.integers(1, 4) + (name == "snare"), 0, N_VEL - 1)
            off[w, m, a] = rng.choice([3, 4, 4, 4], size=int(m.sum()))
        acc[w, :, 4] = np.minimum(hit[w, :, 0] * rng.integers(1, 4), 3)  # "bass" follows the kick
        acc[w, :, 16 + 4] = np.convolve(acc[w, :, 4], np.ones(12), "same") > 0
        pc = rng.integers(0, 12)
        acc[w, steps % 12 == 0, 32 + pc] = 1
        acc[w, :, 44 + pc] = 1
        n_hits = int(hit[w].sum())
        recs.append(
            {
                "song_id": f"synth{seed}",
                "split": split,
                "bar_index": w,
                "start_s": float(step_s[w, 0]),
                "end_s": float(step_s[w, -1]),
                "bpm_local": float(60 / beat_s[w, 0]),
                "tags": {
                    "groove": "straight" if rng.random() > 0.1 else None,
                    "fills": 3 if fill else 1,
                    "density": int(np.clip(n_hits // 20, 1, 5)),
                    "intensity": int(rng.integers(2, 4)),
                    "crashes": 2 if "crash1_bow" in patt else 1,
                    "timekeeper": "hihat",
                    "subdivision": "16th" if sixteenth else "8th",
                    "feel": "normal",
                },
            }
        )
    np.savez(path.with_suffix(".npz"), hit=hit, vel=vel, off=off, acc=acc, step_s=step_s, beat_s=beat_s)
    path.with_suffix(".jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path.with_suffix(".npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="write synthetic grid shards (train/validation) for smoke tests")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--val", type=int, default=64)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    make_synthetic_shard(Path(a.out) / "train_000", a.n, seed=0, split="train")
    make_synthetic_shard(Path(a.out) / "val_000", a.val, seed=1, split="validation")
