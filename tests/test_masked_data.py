import json

import numpy as np
import pytest
from _masked_util import make_dir

from drumgen.diffusion.data import (
    ACC_DIM,
    TAG_FIELDS,
    TAG_VALUES,
    A,
    ShardDataset,
    T,
    make_synthetic_shard,
    open_npz,
    tag_index,
)


def test_synthetic_shard_matches_grid_format(tmp_path):
    p = make_synthetic_shard(tmp_path / "s", n=12, seed=3)
    z = np.load(p)
    n = 12
    want = {
        "hit": ((n, T, A), np.uint8),
        "vel": ((n, T, A), np.uint8),
        "off": ((n, T, A), np.int8),
        "acc": ((n, T, ACC_DIM), np.uint8),
        "step_s": ((n, T + 1), np.float32),
        "beat_s": ((n, 4), np.float32),
    }
    for k, (shape, dt) in want.items():
        assert z[k].shape == shape and z[k].dtype == dt, k
    assert set(z.files) == set(want)
    hit, vel, off = z["hit"], z["vel"], z["off"]
    assert hit.max() == 1 and hit.sum() > 0
    assert (vel[hit == 0] == 0).all() and (off[hit == 0] == 0).all()
    assert vel.max() <= 3 and off.min() >= 0 and off.max() <= 7
    assert (np.diff(z["step_s"], axis=1) > 0).all()
    assert z["acc"][..., :16].max() <= 3 and z["acc"][..., 16:].max() <= 1
    recs = [json.loads(line) for line in open(tmp_path / "s.jsonl")]
    assert len(recs) == n
    for r in recs:
        assert {"song_id", "split", "bar_index", "start_s", "end_s", "bpm_local", "tags"} <= set(r)
        assert set(r["tags"]) == set(TAG_FIELDS)


def test_loader_is_lazy_and_filters_split(tmp_path):
    root = make_dir(tmp_path / "d", 10, 6)
    z = open_npz(root / "train_000.npz")
    assert isinstance(z["hit"], np.memmap) and z["hit"].shape == (10, T, A)
    ref = np.load(root / "train_000.npz")
    np.testing.assert_array_equal(z["acc"], ref["acc"])
    tr, va = ShardDataset(root, "train"), ShardDataset(root, "validation")
    assert (len(tr), len(va), len(ShardDataset(root))) == (10, 6, 16)
    item = tr[3]
    assert item["hit"].shape == (T, A) and item["tags"].shape == (len(TAG_FIELDS),)
    np.testing.assert_array_equal(item["hit"].numpy(), ref["hit"][3])


def test_compressed_shard_falls_back(tmp_path):
    root = make_dir(tmp_path / "d", 4, 2)
    z = dict(np.load(root / "train_000.npz"))
    np.savez_compressed(root / "train_000.npz", **z)
    assert ShardDataset(root, "train")[1]["hit"].shape == (T, A)


def test_tag_index_null_and_values():
    assert tag_index({}) == [0] * len(TAG_FIELDS)
    idx = tag_index({"groove": "swing", "density": 5, "feel": "half-time"})
    assert idx[TAG_FIELDS.index("groove")] == 1 + TAG_VALUES["groove"].index("swing")
    assert idx[TAG_FIELDS.index("density")] == 5
    with pytest.raises(ValueError):
        tag_index({"groove": "polka"})
