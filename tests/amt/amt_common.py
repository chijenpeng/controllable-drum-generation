"""Shared setup of the AMT / parser CPU tests. Every test module here imports it first.

- CPU only: CUDA_VISIBLE_DEVICES is set to "-1" before torch is imported; the Hugging Face libraries are offline.
- Data: the validation windows in $AMT_TAG_VAL, by default data/processed/gigamidi22k_4bar_untagged/validation.jsonl.
  Every window gets synthetic valid tags, seeded by its line number. With AMT_TAG_SYNTH=0 the
  file's own tags are kept and validated. Tests that need the file are skipped when it is missing.
- Tests that need the AMT base model are skipped when it is not in the local Hugging Face cache.
- Temporary data dirs (train.jsonl + validation.jsonl, written as bytes) live in the system temp folder and are
  removed at exit.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import atexit  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import unittest  # noqa: E402
from bisect import bisect_right  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

from drumgen.amt import backbone as amt_backbone  # noqa: E402  (registers amt-tag)
from drumgen.amt import tag_tokens as tt  # noqa: E402
from drumgen.data.dataset import SegmentDataset  # noqa: E402
from drumgen.paths import CONFIGS, DATA_DIR, REPO_ROOT  # noqa: E402

# the tests start the CLIs as subprocesses: make the package importable there too
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT / "src"), os.environ.get("PYTHONPATH", "")) if p)

VAL_JSONL = Path(
    os.environ.get("AMT_TAG_VAL") or DATA_DIR / "processed" / "gigamidi22k_4bar_untagged" / "validation.jsonl"
)
SYNTH = os.environ.get("AMT_TAG_SYNTH", "1") != "0"
AMT_TAG_YAML = CONFIGS / "amt" / "amt_tag.yaml"
BASELINE_YAML = CONFIGS / "amt" / "amt_baseline.yaml"

# Reference rules written from the specification, independent of tag_tokens' own implementation.
TEMPO_EDGES = list(range(70, 200, 10)) + [200, 240, 280]  # bin = number of edges <= round(bpm)
METER_REF = {"4/4": 0, "2/4": 1, "3/4": 2, "1/4": 3, "1/8": 3, "6/8": 4, "12/8": 4, "9/8": 4, "6/4": 4}  # else 5


def ref_tempo_bin(bpm_int: int) -> str:
    return tt.TEMPO_BINS[bisect_right(TEMPO_EDGES, bpm_int)]


def ref_meter(ts: str) -> str:
    return tt.METER_CLASSES[METER_REF.get(ts, 5)]


def ref_prefix(tempo, time_signature, tags: dict) -> list[int]:
    """Expected 12 ids from the raw fields (None = absent), with the reference rules above."""
    vals = {
        "tempo": None if tempo is None else ref_tempo_bin(round(tempo)),
        "time_signature": ref_meter(time_signature) if time_signature else None,
        **{k: tags.get(k) for k in (*tt.TAGS, "genre")},
    }
    return [tt.START_ID] + [tt.SLOT_IDS[s][vals[s]] for s in tt.SLOTS[1:]]


def synth_tags(line: int) -> dict:
    """Valid tags for one window: each of the 8 tags present with p 0.85, genre with p 0.35."""
    rng = random.Random(7_000_003 + line)
    tags = {}
    for k, values in tt.TAG_VALUES.items():
        if rng.random() < 0.85:
            tags[k] = rng.choice(values)
    if rng.random() < 0.35:
        tags["genre"] = rng.choice(tt.KNOWN_GENRES)
    return tags


@lru_cache(maxsize=None)
def val_dicts() -> tuple:
    if not VAL_JSONL.is_file():
        raise unittest.SkipTest(f"needs the validation windows ({VAL_JSONL}); set AMT_TAG_VAL")
    raw = VAL_JSONL.read_bytes()
    lines = raw.split(b"\n")
    if lines[-1] != b"" or b"\r" in raw:
        raise AssertionError(f"{VAL_JSONL}: expected '\\n'-terminated lines")
    out = []
    for i, line in enumerate(lines[:-1]):
        d = json.loads(line)
        if SYNTH:
            d["tags"] = synth_tags(i)
        else:
            tt.check_tags(d["tags"])
        out.append(d)
    return tuple(out)


def val_segments(step: int = 1) -> list:
    from drumgen.data.segment import Segment

    return [Segment.from_dict({**d, "tags": dict(d["tags"])}) for d in val_dicts()[::step]]


def _size(d: dict) -> int:
    return len(d["drums"]) + sum(len(v) for v in d["controls"].values())


def _write(path: Path, dicts) -> None:
    path.write_bytes(b"".join(json.dumps(d, separators=(",", ":")).encode("utf-8") + b"\n" for d in dicts))


def _tempdir(prefix: str) -> Path:
    path = Path(tempfile.mkdtemp(prefix=prefix))
    atexit.register(shutil.rmtree, path, True)
    return path


@lru_cache(maxsize=None)
def short_dicts() -> tuple:
    """The 12 smallest windows (fewest drum + accompaniment tokens), in file order."""
    keep = sorted(sorted(range(len(val_dicts())), key=lambda i: _size(val_dicts()[i]))[:12])
    return tuple(val_dicts()[i] for i in keep)


@lru_cache(maxsize=None)
def dev_data_dir() -> Path:
    """train.jsonl: 8 short windows; validation.jsonl: every val window (with the test tags)."""
    path = _tempdir("amt_tag_dev_")
    _write(path / "train.jsonl", short_dicts()[:8])
    _write(path / "validation.jsonl", val_dicts())
    return path


@lru_cache(maxsize=None)
def tiny_data_dir() -> Path:
    """train.jsonl: 8 short windows; validation.jsonl: 4 other short windows (for CPU training)."""
    path = _tempdir("amt_tag_tiny_")
    _write(path / "train.jsonl", short_dicts()[:8])
    _write(path / "validation.jsonl", short_dicts()[8:])
    return path


def need_amt_snapshot() -> Path:
    """The cached snapshot of the pinned AMT base; skips the test when there is none."""
    try:
        return Path(amt_backbone.resolve_model(amt_backbone.AMT_REPO))
    except Exception as e:  # noqa: BLE001  huggingface_hub raises several types when offline
        raise unittest.SkipTest(
            f"needs {amt_backbone.AMT_REPO}@{amt_backbone.AMT_REVISION[:7]} in the Hugging Face cache"
        ) from e


def need_amt_weights() -> None:
    """Skips the test unless the cached snapshot holds the model weights."""
    snapshot = need_amt_snapshot()
    if not any((snapshot / n).is_file() for n in ("model.safetensors", "pytorch_model.bin")):
        raise unittest.SkipTest(f"needs the weights of {amt_backbone.AMT_REPO} in the Hugging Face cache")


def amt_tag_config(**overrides):
    """configs/amt/amt_tag.yaml with overrides, checked and model-pinned by drumgen.amt.backbone.prepare_config."""
    from drumgen.ar.train import TrainConfig

    need_amt_snapshot()
    return amt_backbone.prepare_config(TrainConfig.from_yaml(AMT_TAG_YAML, overrides))


def baseline_config(**overrides):
    from drumgen.ar.train import TrainConfig

    return TrainConfig.from_yaml(BASELINE_YAML, overrides)


@lru_cache(maxsize=None)
def amt_tag_aug():
    """The AugmentConfig that build_datasets makes from configs/amt/amt_tag.yaml."""
    from drumgen.ar.train import build_datasets

    data = str(dev_data_dir())
    return build_datasets(amt_tag_config(data_dir=data, eval_data_dirs=[data]), amt_backbone.PrefixTokenizer())[0].cfg


@lru_cache(maxsize=None)
def baseline_aug():
    """The AugmentConfig that build_datasets makes from configs/amt/amt_baseline.yaml."""
    from drumgen.ar.train import build_datasets

    data = str(dev_data_dir())
    return build_datasets(baseline_config(data_dir=data, eval_data_dirs=[data]), None)[0].cfg


class Seeded(SegmentDataset):
    """SegmentDataset with a fixed RNG per item, also in training mode (rng_base + index)."""

    def __init__(self, segments, tokenizer, cfg, train: bool = True, rng_base: int = 12_345):
        super().__init__(segments, tokenizer, cfg, seed=0, train=train)
        self.rng_base = rng_base

    def _rng(self, idx: int) -> random.Random:
        return random.Random(self.rng_base + idx)


#: Command prefix for scripts that pick their own device (tests run on the CPU only).
PYTHON_ON_CPU = [sys.executable, "-B", str(Path(__file__).with_name("run_on_cpu.py"))]


#: Command prefix for scripts that pick their own device (tests run on the CPU only).
PYTHON_ON_CPU = [sys.executable, "-B", str(Path(__file__).with_name("run_on_cpu.py"))]


def note(*parts) -> None:
    """Print a result line (shown in the unittest output)."""
    print("  [amt_tag] " + " ".join(str(p) for p in parts), flush=True)
