"""v2 additions: self-conditioning input, remask (correctness) head + sampler option, label smoothing,
scripts (tiny CPU)."""

import json

import numpy as np
import pytest
import torch
from _masked_util import CFG, TINY, batch, make_dir, tiny_model, tiny_yaml
from test_masked_scripts import ROOT, run

from drumgen.diffusion.data import A, T
from drumgen.diffusion.loss import masked_loss, self_cond_input, training_loss
from drumgen.diffusion.model import MASK, MaskedDrumModel, ModelConfig, init_from_checkpoint
from drumgen.diffusion.sample import SampleConfig, sample


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    return batch(make_dir(tmp_path_factory.mktemp("d")), 4)


def cfg(**kw):
    return ModelConfig(**{**TINY.__dict__, **kw})


def fwd(m, b, **kw):
    return m(b["hit"] * 0 + MASK, b["vel"], b["off"], b["acc"], b["tags"], b["beat_s"], **kw)


def test_self_cond_identity_at_init_and_active_after_perturbation(setup, tmp_path):
    base = tiny_model()
    sc = MaskedDrumModel(cfg(self_cond=True)).eval()
    torch.save({"model": base.state_dict()}, tmp_path / "b.pt")
    missing = init_from_checkpoint(sc, str(tmp_path / "b.pt"), "cpu")
    assert missing == ["sc_in.weight"]
    prev = torch.rand(4, T, A)
    for a, b in zip(fwd(base, setup), fwd(sc, setup, prev_p=prev)):
        assert torch.allclose(a, b, atol=1e-6)
    torch.nn.init.normal_(sc.sc_in.weight, std=0.1)
    assert not torch.allclose(fwd(sc, setup)[0], fwd(sc, setup, prev_p=prev)[0], atol=1e-5)
    # prev_p is only read at MASK cells
    state = setup["hit"] + 1
    a = sc(state, setup["vel"], setup["off"], setup["acc"], setup["tags"], setup["beat_s"], prev_p=prev)
    b = sc(state, setup["vel"], setup["off"], setup["acc"], setup["tags"], setup["beat_s"])
    assert torch.allclose(a[0], b[0], atol=1e-6)
    # a model without sc_in ignores prev_p
    assert torch.allclose(fwd(base, setup, prev_p=prev)[0], fwd(base, setup)[0])


def test_self_cond_training_loss_trains_sc_in(setup):
    torch.manual_seed(0)
    m = MaskedDrumModel(cfg(self_cond=True)).train()
    c = {**CFG, "train": {"self_cond_p": 1.0}}
    loss, st = training_loss(m, setup, c, torch.Generator().manual_seed(0))
    loss.backward()
    assert m.sc_in.weight.grad.abs().sum() > 0 and torch.isfinite(loss)
    prev = self_cond_input(
        m, setup["hit"] * 0, setup["vel"], setup["off"], setup, setup["tags"], 0.0, torch.Generator().manual_seed(0)
    )
    assert float(prev.abs().sum()) == 0  # p = 0 -> no window gets a previous prediction
    prev = self_cond_input(m, setup["hit"] * 0, setup["vel"], setup["off"], setup, setup["tags"], None)
    assert ((prev > 0) & (prev < 1)).all()
    l_off, _ = training_loss(m.eval(), setup, c, torch.Generator().manual_seed(0), train=False, sc_mode="off")
    l_all, _ = training_loss(m, setup, c, torch.Generator().manual_seed(0), train=False, sc_mode="all")
    assert torch.isfinite(l_off) and torch.isfinite(l_all)


def test_sampler_self_cond_uses_previous_prediction(setup):
    torch.manual_seed(1)
    m = MaskedDrumModel(cfg(self_cond=True)).eval()
    torch.nn.init.normal_(m.sc_in.weight, std=0.5)
    a = sample(m, setup, SampleConfig("balanced", 4, seed=0))
    b = sample(m, setup, SampleConfig("balanced", 4, seed=0, self_cond=False))
    assert a["known"].all() and not torch.equal(a["hit"], b["hit"])
    m0 = tiny_model()
    assert torch.equal(
        sample(m0, setup, SampleConfig("balanced", 4, seed=0))["hit"],
        sample(m0, setup, SampleConfig("balanced", 4, seed=0, self_cond=False))["hit"],
    )


def test_remask_head_and_sampler_option(setup):
    torch.manual_seed(2)
    m = MaskedDrumModel(cfg(remask=True)).eval()
    state = setup["hit"] + 1
    out = m(state, setup["vel"], setup["off"], setup["acc"], setup["tags"], setup["beat_s"], want_remask=True)
    assert len(out) == 4 and out[3].shape == (4, T, A)
    assert len(m(state, setup["vel"], setup["off"], setup["acc"], setup["tags"], setup["beat_s"])) == 3
    base = sample(m, setup, SampleConfig("balanced", 6, seed=0))
    tr = []
    rm = sample(m, setup, SampleConfig("balanced", 6, seed=0, remask_n=20), trace=tr)
    assert rm["known"].all() and not torch.equal(base["hit"], rm["hit"])
    assert (rm["vel"][rm["hit"] == 0] == 0).all() and (rm["off"][rm["hit"] == 0] == 0).all()
    for kind in ("random", "confidence"):  # the non-balanced samplers share the option
        r = sample(m, setup, SampleConfig(kind, 6, seed=0, remask_n=20))
        assert r["known"].all()
    with pytest.raises(AssertionError):
        sample(tiny_model(), setup, SampleConfig("balanced", 4, remask_n=5))
    # known (gold) cells are never remasked
    known = (torch.zeros(4, T, A, dtype=torch.bool), setup["hit"], setup["vel"], setup["off"])
    known[0][:, :48] = True
    k = sample(m, setup, SampleConfig("balanced", 6, seed=0, remask_n=50), known=known)
    assert (k["hit"][:, :48] == setup["hit"][:, :48]).all()


def test_label_smoothing_changes_only_vel_off(setup):
    m = tiny_model()
    mask = torch.ones_like(setup["hit"], dtype=torch.bool)
    out = m(setup["hit"] * 0, setup["vel"], setup["off"], setup["acc"], setup["tags"], setup["beat_s"])
    _, s0 = masked_loss(out, setup["hit"], setup["vel"], setup["off"], mask)
    _, s1 = masked_loss(out, setup["hit"], setup["vel"], setup["off"], mask, label_smoothing=0.1)
    assert s0["hit"] == s1["hit"] and s0["vel"] != s1["vel"] and s0["off"] != s1["off"]


def test_train_scripts_selfcond_and_remask(tmp_path):
    data, out = make_dir(tmp_path / "d", 16, 12), tmp_path / "out"
    base = tiny_yaml(tmp_path / "c.yaml", data, out, steps=2)
    run(ROOT / "scripts" / "diffusion" / "train.py", "--config", base, "--cpu")
    split = tmp_path / "split.json"
    run(ROOT / "scripts" / "diffusion" / "split_val.py", "--data-dir", data, "--out", split)
    o2 = tmp_path / "sc"
    log = run(
        ROOT / "scripts" / "diffusion" / "train.py",
        "--config",
        base,
        "--cpu",
        "--set",
        f"output_dir={o2}",
        f"init_from={out / 'last.pt'}",
        "model.self_cond=true",
        "train.self_cond_p=0.5",
        "loss.label_smoothing=0.1",
        "train.film_lr_mult=3",
        "train.steps=3",
        f"val_subset={{split_file: {split}, which: tune}}",
        "train.eval_windows=6",
    )
    assert "initialised from" in log and "val_hit_nosc" in log and (o2 / "last.pt").exists()
    o3 = tmp_path / "rm"
    log = run(
        ROOT / "scripts" / "diffusion" / "train_remask.py",
        "--config",
        base,
        "--cpu",
        "--set",
        f"output_dir={o3}",
        f"init_from={o2 / 'last.pt'}",
        "model.self_cond=true",
        f"val_subset={{split_file: {split}, which: tune}}",
        "remask={steps: 2, accum: 2, eval_every: 2, val_windows: 4, probe_n: 8, rounds: 3, warmup: 1}",
    )
    assert "trainable (remask head)" in log and (o3 / "last.pt").exists()
    s = json.load(open(o3 / "summary.json"))
    assert 0.0 <= s["final"]["val_auroc_wrong"] <= 1.0 and s["final"]["val_n_committed"] > 0
    res = tmp_path / "e.json"
    run(
        ROOT / "scripts" / "diffusion" / "eval.py",
        "--ckpt",
        o3 / "last.pt",
        "--data-dir",
        data,
        "--n",
        "4",
        "--ks",
        "4",
        "--samplers",
        "balanced",
        "--no-swap",
        "--cpu",
        "--threads",
        "1",
        "--remask-n",
        "5",
        "--decoded",
        "--out",
        res,
    )
    assert "decoded" in json.load(open(res))["results"]["balanced_K4"]


def test_art_pos_weights_and_logitadj_script(tmp_path):
    from drumgen.diffusion.loss import art_pos_weights

    w = art_pos_weights([0.02, 0.005, 0.0, 0.0001])
    assert w[0] == 1.0 and abs(w[1] - 2.0) < 1e-9 and w[2] == 1.0 and w[3] == 8.0  # sqrt(0.02/0.005)=2, clipped at 8
    data, out = make_dir(tmp_path / "d", 16, 8), tmp_path / "out"
    base = tiny_yaml(tmp_path / "c.yaml", data, out, steps=2)
    o2 = tmp_path / "la"
    log = run(
        ROOT / "scripts" / "diffusion" / "train.py",
        "--config",
        base,
        "--cpu",
        "--set",
        f"output_dir={o2}",
        "loss.pos_weight_art=true",
    )
    assert "per-articulation pos_weight" in log
    assert len(json.load(open(o2 / "logit_bias.json"))) == A


def test_subset_file_eval_and_pair_stats(tmp_path):
    data, out = make_dir(tmp_path / "d", 16, 12), tmp_path / "out"
    run(
        ROOT / "scripts" / "diffusion" / "train.py",
        "--config",
        tiny_yaml(tmp_path / "c.yaml", data, out, steps=2),
        "--cpu",
    )
    from drumgen.diffusion.data import ShardDataset

    n = len(ShardDataset(data, "validation"))
    sub = tmp_path / "subset.json"
    sub.write_text(json.dumps({"n_total": n, "windows": [{"index": i, "song_id": "synth1"} for i in (1, 4, 7, 10)]}))
    res = tmp_path / "e.json"
    rows = tmp_path / "rows.npz"
    run(
        ROOT / "scripts" / "diffusion" / "eval.py",
        "--ckpt",
        out / "last.pt",
        "--data-dir",
        data,
        "--split",
        "validation",
        "--subset-file",
        sub,
        "--ks",
        "2",
        "--samplers",
        "balanced",
        "--seeds",
        "0",
        "1",
        "--no-swap",
        "--cpu",
        "--threads",
        "1",
        "--dump-rows",
        rows,
        "--out",
        res,
    )
    j = json.load(open(res))
    assert j["n"] == 4 and np.load(rows)["balanced_K2_s0"].shape[0] == 4
    stats = run(
        ROOT / "scripts" / "diffusion" / "pair_stats.py",
        "--a",
        rows,
        "--b",
        rows,
        "--prefix-a",
        "balanced_K2",
        "--prefix-b",
        "balanced_K2",
        "--data-dir",
        data,
        "--subset-file",
        sub,
        "--split",
        "validation",
    )
    assert "d_mean" in stats
