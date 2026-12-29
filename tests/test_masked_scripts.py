import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from _masked_util import make_dir, tiny_yaml

ROOT = Path(__file__).parents[1]
ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]),
    "CUDA_VISIBLE_DEVICES": "",
}


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, env=ENV, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_resume_refuses_a_weights_only_checkpoint(tmp_path):
    """The released model.pt holds only "model" and "cfg": it loads for inference and init_from, not for --resume."""
    data, out = make_dir(tmp_path / "d", 16, 8), tmp_path / "out"
    cfg = tiny_yaml(tmp_path / "c.yaml", data, out, steps=2)
    train = ROOT / "scripts" / "diffusion" / "train.py"
    run(train, "--config", cfg, "--cpu")
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    torch.save({k: ck[k] for k in ("model", "cfg")}, out / "last.pt")
    r = subprocess.run(
        [sys.executable, str(train), "--config", str(cfg), "--cpu", "--resume"],
        capture_output=True,
        text=True,
        env=ENV,
        cwd=ROOT,
    )
    assert r.returncode != 0 and "cannot be resumed: it has no opt, step, best" in r.stderr
    init = out / "released.pt"
    (out / "last.pt").rename(init)
    log = run(train, "--config", cfg, "--cpu", "--set", f"init_from={init}", f"output_dir={tmp_path / 'next'}")
    assert f"initialised from {init}" in log


def test_train_resume_sample_eval(tmp_path):
    data, out = make_dir(tmp_path / "d", 16, 8), tmp_path / "out"
    cfg = tiny_yaml(tmp_path / "c.yaml", data, out, steps=4)
    log = run(ROOT / "scripts" / "diffusion" / "train.py", "--config", cfg, "--cpu")
    assert "parameters:" in log and (out / "best.pt").exists() and (out / "last.pt").exists()
    assert json.load(open(out / "summary.json"))["steps"] == 4
    log = run(
        ROOT / "scripts" / "diffusion" / "train.py", "--config", cfg, "--cpu", "--resume", "--set", "train.steps=6"
    )
    assert "resumed from step 4" in log and json.load(open(out / "summary.json"))["steps"] == 6
    run(
        ROOT / "scripts" / "diffusion" / "sample.py",
        "--ckpt",
        out / "last.pt",
        "--data-dir",
        data,
        "--n",
        "3",
        "--steps",
        "2",
        "--out",
        tmp_path / "samples",
        "--cpu",
    )
    assert len(list((tmp_path / "samples").glob("*_gen.mid"))) == 3
    res = tmp_path / "eval.json"
    log = run(
        ROOT / "scripts" / "diffusion" / "eval.py",
        "--ckpt",
        out / "last.pt",
        "--data-dir",
        data,
        "--n",
        "6",
        "--ks",
        "1",
        "2",
        "--batch-size",
        "3",
        "--out",
        res,
        "--cpu",
    )
    r = json.load(open(res))["results"]
    assert set(r) == {"one_pass_K1", "random_K2", "confidence_K2", "balanced_K2"}
    assert "swap" in r["balanced_K2"] and len(r["balanced_K2"]["per_articulation"]) == 22
