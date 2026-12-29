"""v1 additions: FiLM identity init, sampler options (quota rounding, field guidance, logit bias, stop_after),
sampler-aligned training states, song-level split, v1 training script options (CPU, tiny)."""

import json

import numpy as np
import pytest
import torch
from _masked_util import CFG, TINY, batch, make_dir, tiny_model, tiny_yaml
from test_masked_scripts import ROOT, run

from drumgen.diffusion.data import TAG_FIELDS, A, T, make_synthetic_shard
from drumgen.diffusion.eval_split import split_songs, spread
from drumgen.diffusion.loss import aligned_states, training_loss
from drumgen.diffusion.model import MASK, MaskedDrumModel, ModelConfig, init_from_checkpoint
from drumgen.diffusion.sample import SampleConfig, parse_field_guidance, sample


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    return batch(make_dir(tmp_path_factory.mktemp("d")), 4)


def fwd(m, b, tags=None):
    return m(b["hit"] + 1, b["vel"], b["off"], b["acc"], b["tags"] if tags is None else tags, b["beat_s"])


def test_film_is_identity_at_init_and_responds_after_training_step(setup, tmp_path):
    base = tiny_model()
    film = MaskedDrumModel(ModelConfig(**{**TINY.__dict__, "film": True})).eval()
    torch.save({"model": base.state_dict()}, tmp_path / "v0.pt")
    missing = init_from_checkpoint(film, str(tmp_path / "v0.pt"), "cpu")
    assert missing and all(".film." in k or k.startswith("cond_mlp.") for k in missing)
    for a, b in zip(fwd(base, setup), fwd(film, setup)):
        assert torch.allclose(a, b, atol=1e-6)
    # not a dead path: with non-zero FiLM weights the tags change the logits differently from the prefix-only model
    for blk in film.blocks:
        torch.nn.init.normal_(blk.film.weight, std=0.05)
    assert not torch.allclose(fwd(base, setup)[0], fwd(film, setup)[0], atol=1e-4)
    t0 = torch.zeros_like(setup["tags"])
    assert not torch.allclose(fwd(film, setup)[0], fwd(film, setup, t0)[0])


def test_film_gets_gradients_on_second_step():
    m = MaskedDrumModel(ModelConfig(**{**TINY.__dict__, "film": True}))
    assert all(float(b.film.weight.detach().abs().sum()) == 0 for b in m.blocks)
    x = torch.randn(2, 5, TINY.d_model)
    cond = torch.randn(2, TINY.d_model)
    m.blocks[0](x, cond).sum().backward()
    assert m.blocks[0].film.weight.grad.abs().sum() > 0  # zero weights still receive gradient (adaLN-Zero)


def test_defaults_unchanged_and_extra_key(setup):
    m = tiny_model()
    sc = SampleConfig("balanced", 4, seed=3)
    a, b = (
        sample(m, setup, sc),
        sample(m, setup, SampleConfig("balanced", 4, seed=3, quota_rounding="round", field_guidance={})),
    )
    assert all(torch.equal(a[k], b[k]) for k in ("hit", "vel", "off")) and a["known"].all()


@pytest.mark.parametrize("rounding", ["stochastic", "carry"])
def test_quota_rounding_runs_and_traces(setup, rounding):
    m = tiny_model()
    tr: list = []
    out = sample(m, setup, SampleConfig("balanced", 6, seed=1, quota_rounding=rounding), trace=tr)
    assert len(tr) == 6 and out["known"].all()
    for r in tr:
        assert (r["n_pos"] >= 0).all() and (r["n_pos"] <= r["budget"]).all()
    tr0: list = []
    sample(m, setup, SampleConfig("balanced", 6, seed=1), trace=tr0)
    assert len(tr0) == 6


def test_carry_beats_round_on_small_quotas():
    """A quota of 0.3 per round rounds to 0 every round with `round`; carry realises about quota * rounds."""
    from drumgen.diffusion.sample import _balanced_select

    B = 1
    masked = torch.ones(B, 100, A, dtype=torch.bool)
    hp = torch.zeros(B, 100, A, dtype=torch.long)
    hp[:, :30, :] = 1  # 30% predicted positive
    p = torch.rand(B, 100, A)
    tot = {}
    for rounding in ("round", "carry"):
        carry, got = torch.zeros(B, A), 0.0
        mk = masked.clone()
        for _ in range(10):  # budget 1 per round -> expected pos quota 0.3
            budget = torch.ones(B, A, dtype=torch.long)
            sel = _balanced_select(p, hp, mk, budget, rounding, carry, torch.Generator().manual_seed(0))
            got += float((sel & (hp == 1)).sum())
            mk = mk & ~sel
        tot[rounding] = got
    assert tot["round"] == 0 and 2.0 * A <= tot["carry"] <= 4.0 * A  # ~3 per articulation


def test_stochastic_rounding_is_unbiased():
    from drumgen.diffusion.sample import _quota

    e = torch.full((20000,), 0.3)
    n = _quota(e, "stochastic", None, torch.Generator().manual_seed(0)).float().mean()
    assert abs(float(n) - 0.3) < 0.01


def test_field_guidance_changes_only_with_g_and_matches_formula(setup):
    m = tiny_model()
    f = TAG_FIELDS.index("crashes")
    sc0 = SampleConfig("one_pass", 1, seed=0)
    from drumgen.diffusion.sample import _logits

    cfg_g = SampleConfig("one_pass", 1, field_guidance={"crashes": 2.0})
    st = torch.zeros_like(setup["hit"])
    hl, _, _ = _logits(m, st, setup["vel"], setup["off"], setup["acc"], setup["tags"], setup["beat_s"], cfg_g)
    full = m(st, setup["vel"], setup["off"], setup["acc"], setup["tags"], setup["beat_s"])[0]
    t = setup["tags"].clone()
    t[:, f] = 0
    nul = m(st, setup["vel"], setup["off"], setup["acc"], t, setup["beat_s"])[0]
    assert torch.allclose(hl, full + 2.0 * (full - nul), atol=1e-5)
    # g = 0 and an untouched field -> identical to no guidance
    z = sample(m, setup, SampleConfig("one_pass", 1, field_guidance={"crashes": 0.0}))
    assert torch.equal(z["hit"], sample(m, setup, sc0)["hit"])
    # combined with all-tag CFG: base logits are the conditional ones
    cfg_c = SampleConfig("one_pass", 1, guidance_scale=1.5, field_guidance={"crashes": 1.0})
    hc, _, _ = _logits(m, st, setup["vel"], setup["off"], setup["acc"], setup["tags"], setup["beat_s"], cfg_c)
    unc = m(st, setup["vel"], setup["off"], setup["acc"], torch.zeros_like(setup["tags"]), setup["beat_s"])[0]
    assert torch.allclose(hc, unc + 1.5 * (full - unc) + 1.0 * (full - nul), atol=1e-5)


def test_parse_field_guidance():
    assert parse_field_guidance("crashes=2,fills=1.5") == {"crashes": 2.0, "fills": 1.5}
    assert parse_field_guidance("") == {} and parse_field_guidance(None) == {}
    with pytest.raises(AssertionError):
        parse_field_guidance("nope=1")


def test_logit_bias_shifts_counts(setup):
    m = tiny_model()
    up = sample(m, setup, SampleConfig("one_pass", 1, seed=0, logit_bias=tuple([8.0] * A)))
    dn = sample(m, setup, SampleConfig("one_pass", 1, seed=0, logit_bias=tuple([-8.0] * A)))
    assert up["hit"].sum() > 100 * dn["hit"].sum()


def test_stop_after_partial_reveal(setup):
    m = tiny_model()
    stop = torch.tensor([1, 2, 3, 3])
    out = sample(m, setup, SampleConfig("balanced", 4, seed=2), stop_after=stop)
    frac = out["known"].flatten(1).float().mean(1)
    assert 0 < float(frac[0]) < float(frac[1]) < float(frac[2]) < 1.0 and abs(float(frac[2]) - float(frac[3])) < 0.05
    assert (out["hit"][~out["known"]] == 0).all()
    full = sample(m, setup, SampleConfig("balanced", 4, seed=2))
    # window 3 stopped after 3 of 4 rounds equals the full run's state after 3 rounds -> its known hits are a subset
    assert (full["hit"][out["known"]] == out["hit"][out["known"]]).all()


def test_aligned_training_loss(setup):
    m, frozen = tiny_model(1), tiny_model(2)
    st, v, o, mask = aligned_states(frozen, setup, setup["tags"], 4, torch.Generator().manual_seed(0))
    assert st.shape == (4, T, A) and ((st == MASK) == mask).all() and mask.any() and (~mask).any()
    cfg = {**CFG, "align": {"frac": 0.5, "rounds": 4}}
    loss, stats = training_loss(m, setup, cfg, torch.Generator().manual_seed(0), frozen=frozen)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in frozen.parameters())
    assert all(p.grad is None for p in frozen.parameters())  # frozen model is not trained through
    l0, _ = training_loss(m, setup, CFG, torch.Generator().manual_seed(0))  # no frozen -> plain path
    assert torch.isfinite(l0)


def test_split_songs_and_spread():
    ids = [f"s{i // 4}" for i in range(80)]
    sp = split_songs(ids, 0)
    assert len(sp["tune"]["songs"]) == 10 and len(sp["holdout"]["songs"]) == 10
    assert not set(sp["tune"]["songs"]) & set(sp["holdout"]["songs"])
    assert sorted(sp["tune"]["windows"] + sp["holdout"]["windows"]) == list(range(80))
    assert all(ids[i] in set(sp["tune"]["songs"]) for i in sp["tune"]["windows"])
    assert split_songs(ids, 0) == sp and split_songs(ids, 1) != sp
    assert spread(list(range(100)), 5) == [0, 25, 50, 74, 99]


def test_train_script_v1_options(tmp_path):
    data, out = make_dir(tmp_path / "d", 16, 8), tmp_path / "out"
    base = tiny_yaml(tmp_path / "c.yaml", data, out, steps=2)
    run(ROOT / "scripts" / "diffusion" / "train.py", "--config", base, "--cpu")
    v0 = out / "last.pt"
    split = tmp_path / "split.json"
    run(ROOT / "scripts" / "diffusion" / "split_val.py", "--data-dir", data, "--out", split)
    sp = json.load(open(split))
    assert len(sp["tune"]["windows"]) + len(sp["holdout"]["windows"]) == 8
    out2 = tmp_path / "out_film_align"
    log = run(
        ROOT / "scripts" / "diffusion" / "train.py",
        "--config",
        base,
        "--cpu",
        "--set",
        f"output_dir={out2}",
        f"init_from={v0}",
        "model.film=true",
        "train.film_lr_mult=3",
        "train.grad_accum=2",
        f"align={{frac: 0.5, rounds: 3, ckpt: {v0}}}",
        f"val_subset={{split_file: {split}, which: tune}}",
        "train.steps=3",
    )
    assert "initialised from" in log and "sampler-aligned" in log and (out2 / "best.pt").exists()
    assert json.load(open(out2 / "summary.json"))["steps"] == 3


def test_eval_and_diagnostic_scripts_on_tiny_model(tmp_path):
    data, out = make_dir(tmp_path / "d", 16, 12), tmp_path / "out"
    run(
        ROOT / "scripts" / "diffusion" / "train.py",
        "--config",
        tiny_yaml(tmp_path / "c.yaml", data, out, steps=2),
        "--cpu",
    )
    ck, split = out / "last.pt", tmp_path / "split.json"
    run(ROOT / "scripts" / "diffusion" / "split_val.py", "--data-dir", data, "--out", split)
    res = tmp_path / "e.json"
    run(
        ROOT / "scripts" / "diffusion" / "eval.py",
        "--ckpt",
        ck,
        "--data-dir",
        data,
        "--windows-from",
        f"{split}:tune:5",
        "--ks",
        "2",
        "--samplers",
        "balanced",
        "--seeds",
        "0",
        "1",
        "--no-swap",
        "--batch-size",
        "3",
        "--field-guidance",
        "crashes=1,fills=1",
        "--quota-rounding",
        "carry",
        "--cpu",
        "--threads",
        "1",
        "--out",
        res,
    )
    r = json.load(open(res))["results"]
    assert {"balanced_K2_s0", "balanced_K2_s1", "balanced_K2_mean"} <= set(r)
    assert 0 <= r["balanced_K2_mean"]["onset_f1_micro"] <= 1 and r["balanced_K2_s0"]["onset_f1_micro"] >= 0
    bias = tmp_path / "b.json"
    bias.write_text(json.dumps({"tom1": 1.5}))
    run(
        ROOT / "scripts" / "diffusion" / "eval.py",
        "--ckpt",
        ck,
        "--data-dir",
        data,
        "--n",
        "4",
        "--ks",
        "2",
        "--samplers",
        "balanced",
        "--no-swap",
        "--logit-bias",
        bias,
        "--cpu",
    )
    m = tmp_path / "mass.json"
    run(
        ROOT / "scripts" / "diffusion" / "tag_sweep.py",
        "mass",
        "--ckpt",
        ck,
        "--data-dir",
        data,
        "--split-file",
        split,
        "--out",
        m,
        "--tags",
        "fills",
        "crashes",
        "--n",
        "4",
        "--threads",
        "1",
    )
    mj = json.load(open(m))
    assert set(mj["tags"]) == {"fills", "crashes"} and "delta_vs_ref" in mj["tags"]["fills"]["values"]["3"]
    q = tmp_path / "q.json"
    run(
        ROOT / "scripts" / "diffusion" / "tag_sweep.py",
        "quota",
        "--ckpt",
        ck,
        "--data-dir",
        data,
        "--split-file",
        split,
        "--out",
        q,
        "--n",
        "4",
        "--steps",
        "3",
        "--threads",
        "1",
    )
    qj = json.load(open(q))
    assert set(qj) >= {"round", "stochastic", "carry"} and len(qj["round"]["rounds"]) == 3


def test_fit_bias_script_tiny(tmp_path):
    data, out = make_dir(tmp_path / "d", 16, 8), tmp_path / "out"
    for k in (2, 3, 4):  # 4 val songs -> tune has 2 -> two halves
        make_synthetic_shard(data / f"val_00{k}", 8, seed=k, split="validation")
    run(
        ROOT / "scripts" / "diffusion" / "train.py",
        "--config",
        tiny_yaml(tmp_path / "c.yaml", data, out, steps=2),
        "--cpu",
    )
    split, res = tmp_path / "split.json", tmp_path / "bias.json"
    run(ROOT / "scripts" / "diffusion" / "split_val.py", "--data-dir", data, "--out", split)
    run(
        ROOT / "scripts" / "diffusion" / "fit_bias.py",
        "--ckpt",
        out / "last.pt",
        "--data-dir",
        data,
        "--split-file",
        split,
        "--arts",
        "tom1",
        "--n-fit",
        "4",
        "--n-check",
        "4",
        "--iters",
        "2",
        "--seeds",
        "0",
        "--steps",
        "2",
        "--threads",
        "1",
        "--out",
        res,
    )
    r = json.load(open(res))
    assert set(r["bias"]) == {"tom1"} and len(r["history"]) == 2 and {"fit", "check"} <= set(r)
    assert set(json.load(open(str(res).replace(".json", "_bias.json")))) == {"tom1"}


def test_pair_stats_script(tmp_path):
    data = make_dir(tmp_path / "d", 16, 8)
    for k in (2, 3, 4):
        make_synthetic_shard(data / f"val_00{k}", 8, seed=k, split="validation")
    split = tmp_path / "split.json"
    run(ROOT / "scripts" / "diffusion" / "split_val.py", "--data-dir", data, "--out", split)
    n = len(json.load(open(split))["holdout"]["windows"])
    rng = np.random.default_rng(0)

    def rows(shift):
        r = np.zeros((n, 6))
        r[:, 0] = np.clip(rng.random(n) * 0.2 + shift, 0, 1)
        r[:, 1], r[:, 2], r[:, 3] = 40 * r[:, 0], 50, 50
        return r

    np.savez(tmp_path / "a.npz", balanced_K4_s0=rows(0.4), balanced_K4_s1=rows(0.4))
    np.savez(tmp_path / "b.npz", balanced_K4_s0=rows(0.5), balanced_K4_s1=rows(0.5))
    out = tmp_path / "s.json"
    run(
        ROOT / "scripts" / "diffusion" / "pair_stats.py",
        "--a",
        tmp_path / "a.npz",
        "--b",
        tmp_path / "b.npz",
        "--data-dir",
        data,
        "--windows-from",
        f"{split}:holdout",
        "--out",
        out,
    )
    r = json.load(open(out))
    assert (
        r["n_songs"] == 2
        and r["d_mean"]["point"] > 0.05
        and r["d_mean"]["ci95"][0] < r["d_mean"]["point"] < r["d_mean"]["ci95"][1]
    )
