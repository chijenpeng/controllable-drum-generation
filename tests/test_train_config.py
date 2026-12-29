from pathlib import Path

import pytest

from drumgen.ar.train import TrainConfig, data_files, parse_overrides


def test_config_roundtrip_and_overrides(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text("learning_rate: 1.0e-4\nlora:\n  r: 4\n  alpha: 8\n")
    cfg = TrainConfig.from_yaml(p, parse_overrides(["lora.r=16", "max_steps=5", "report_to=[none]"]))
    assert cfg.learning_rate == 1e-4
    assert cfg.lora.r == 16 and cfg.lora.alpha == 8
    assert cfg.max_steps == 5 and cfg.report_to == ["none"]
    assert "lora" in cfg.to_dict()


def test_shipped_configs_parse():
    for path in sorted(Path("configs/midillm").glob("*.yaml")):
        cfg = TrainConfig.from_yaml(path)
        assert cfg.mode in ("anticipate", "concat")
    cfg = TrainConfig.from_yaml(Path("configs/midillm") / "gigamidi20k_4bar_recut_1gpu.yaml")
    assert cfg.data_dir == "data/recut_v0/train" and cfg.limit_eval == 1000


def test_eval_data_dirs_are_eval_only(tmp_path: Path):
    train_dir, val_dir = tmp_path / "train_build", tmp_path / "val_build"
    train_dir.mkdir()
    val_dir.mkdir()
    (train_dir / "train.jsonl").write_text("{}\n")
    (val_dir / "validation.jsonl").write_text("{}\n")
    cfg = TrainConfig(data_dir=str(train_dir), eval_data_dirs=[str(val_dir)])
    train_files, eval_files = data_files(cfg)
    assert train_files == [(train_dir / "train.jsonl", 1)]
    assert eval_files == [(val_dir / "validation.jsonl", 1)]
    with pytest.raises(FileNotFoundError):
        data_files(TrainConfig(data_dir=str(train_dir), eval_data_dirs=[str(train_dir)]))


def test_limit_eval_takes_an_even_spread_over_the_validation_file(tmp_path: Path):
    from drumgen.ar.train import build_datasets
    from drumgen.data.dataset import write_segments
    from drumgen.data.segment import Segment

    # 20 songs x 5 windows, ordered by song as in a real build
    segs = [
        Segment(
            song_id=f"song{s:02d}",
            split="validation",
            start=10.0 * w,
            end=10.0 * w + 20,
            bpm=120,
            time_signature="4/4",
            drums=[1, 1, 1],
            controls={33: [1, 1, 1]},
        )
        for s in range(20)
        for w in range(5)
    ]
    train_dir, val_dir = tmp_path / "train_build", tmp_path / "val_build"
    train_dir.mkdir()
    val_dir.mkdir()
    write_segments(train_dir / "train.jsonl", segs[:5])
    write_segments(val_dir / "validation.jsonl", segs)

    class Tok:  # build_datasets only passes the tokenizer on
        pass

    cfg = TrainConfig(data_dir=str(train_dir), eval_data_dirs=[str(val_dir)], limit_eval=10)
    _, eval_ds = build_datasets(cfg, Tok())
    picked = [eval_ds.segments[i].song_id for i in range(len(eval_ds.segments))]
    assert len(picked) == 10 and len(set(picked)) == 10  # head(10) would be 2 songs
    assert picked == sorted(picked)
    _, again = build_datasets(cfg, Tok())
    assert [again.segments[i].song_id for i in range(10)] == picked  # deterministic


def test_early_stopping_callback_is_optional():
    from transformers import EarlyStoppingCallback

    from drumgen.ar.train import make_callbacks

    assert TrainConfig().early_stopping_patience is None
    assert make_callbacks(TrainConfig(), has_eval=True) == []
    cfg = TrainConfig(early_stopping_patience=6)
    (cb,) = make_callbacks(cfg, has_eval=True)
    assert isinstance(cb, EarlyStoppingCallback) and cb.early_stopping_patience == 6
    with pytest.raises(ValueError):
        make_callbacks(cfg, has_eval=False)
