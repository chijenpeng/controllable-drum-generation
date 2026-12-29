import torch
from _masked_util import CFG, TINY, batch, make_dir, tiny_model

from drumgen.diffusion.data import N_OFF, N_VEL, TAG_FIELDS, A, T
from drumgen.diffusion.loss import drop_tags, masked_loss, sample_mask, training_loss
from drumgen.diffusion.model import MaskedDrumModel, ModelConfig


def fwd(m, b, state=None, tags=None, vel=None):
    state = b["hit"] + 1 if state is None else state
    return m(
        state, b["vel"] if vel is None else vel, b["off"], b["acc"], b["tags"] if tags is None else tags, b["beat_s"]
    )


def test_shapes_and_default_param_count(tmp_path):
    b = batch(make_dir(tmp_path / "d"), 3)
    hl, vl, ol = fwd(tiny_model(), b)
    assert hl.shape == (3, T, A) and vl.shape == (3, T, A, N_VEL) and ol.shape == (3, T, A, N_OFF)
    full = MaskedDrumModel(ModelConfig())
    assert 14e6 < full.n_params() < 18e6


def test_articulation_specific_state_embeddings(tmp_path):
    """Kick-ON and snare-ON at the same step must give different tokens (a shared table would sum identically)."""
    b = batch(make_dir(tmp_path / "d"), 1)
    m = tiny_model()
    s1, s2 = torch.ones(1, T, A, dtype=torch.long), torch.ones(1, T, A, dtype=torch.long)
    s1[0, 5, 0], s2[0, 5, 1] = 2, 2
    assert not torch.allclose(fwd(m, b, s1)[0], fwd(m, b, s2)[0])


def test_masked_positions_show_only_mask(tmp_path):
    """vel / offset values at MASK and OFF positions must not reach the output; at ON positions they do."""
    b = batch(make_dir(tmp_path / "d"), 2)
    m = tiny_model()
    state = torch.zeros_like(b["hit"])
    state[:, :10] = 2
    other = (b["vel"] + 1) % 4
    a = fwd(m, b, state)[0]
    assert not torch.allclose(a, fwd(m, b, state, vel=other)[0], atol=1e-7)  # ON positions read vel
    state_off = torch.where(state == 2, torch.ones_like(state), state)
    assert torch.allclose(fwd(m, b, state_off)[0], fwd(m, b, state_off, vel=other)[0], atol=1e-6)


def test_tag_dropout_null_path(tmp_path):
    b = batch(make_dir(tmp_path / "d"), 4)
    t = b["tags"].clone().fill_(2)
    assert (drop_tags(t, 1.0, 0.0) == 0).all()
    assert (drop_tags(t, 0.0, 0.0) == t).all()
    big = torch.full((4000, len(TAG_FIELDS)), 2)
    d = drop_tags(big, 0.10, 0.05, torch.Generator().manual_seed(0))
    row_null = (d == 0).all(1).float().mean()
    assert 0.08 < row_null < 0.14  # whole-window NULL ~ 0.10 + 0.05^8
    assert 0.12 < (d == 0).float().mean() < 0.17  # ~0.10 + 0.9 * 0.05
    m = tiny_model()
    assert not torch.allclose(fwd(m, b)[0], fwd(m, b, tags=torch.zeros_like(b["tags"]))[0])


def test_sample_mask_properties():
    hit = torch.zeros(512, T, A, dtype=torch.long)
    g = torch.Generator().manual_seed(0)
    assert sample_mask(hit, 1.0, 0.1, g).all()
    mask = sample_mask(hit, 0.0, 0.1, g)
    assert mask.flatten(1).any(1).all()
    assert 0.5 < mask.float().mean() < 0.75  # E[cos(pi t / 2)] = 2/pi
    assert mask.float().mean((1, 2)).std() > 0.2  # shared level varies over windows
    assert sample_mask(hit, 0.0, 0.1, torch.Generator().manual_seed(1)).equal(
        sample_mask(hit, 0.0, 0.1, torch.Generator().manual_seed(1))
    )


def test_loss_only_on_masked_positions(tmp_path):
    b = batch(make_dir(tmp_path / "d"), 4)
    hit, vel, off = b["hit"], b["vel"], b["off"]
    g = torch.Generator().manual_seed(0)
    out = tuple(torch.randn(*s, generator=g) for s in ((4, T, A), (4, T, A, N_VEL), (4, T, A, N_OFF)))
    mask = torch.rand(4, T, A, generator=g) < 0.4
    base, st = masked_loss(out, hit, vel, off, mask)
    # change gold only at unmasked positions -> identical loss
    hit2 = torch.where(mask, hit, 1 - hit)
    vel2 = torch.where(mask, vel, (vel + 1) % 4)
    off2 = torch.where(mask, off, (off + 3) % 8)
    assert torch.allclose(base, masked_loss(out, hit2, vel2, off2, mask)[0])
    # vel / off: only the gold hits count -> changing them where hit == 0 changes nothing
    vel3 = torch.where(hit == 1, vel, (vel + 2) % 4)
    assert torch.allclose(base, masked_loss(out, hit, vel3, off, mask)[0])
    # but changing a masked gold hit's velocity does
    idx = (mask & (hit == 1)).nonzero()[0]
    vel4 = vel.clone()
    vel4[tuple(idx)] = (vel4[tuple(idx)] + 1) % 4
    assert not torch.allclose(base, masked_loss(out, hit, vel4, off, mask)[0])
    # per-articulation counts only over masked positions
    assert st["tp"].shape == (A,) and (st["tp"] <= st["pred"]).all() and (st["tp"] <= st["gold"]).all()
    assert int(st["pred"].sum()) == int(((out[0] > 0) & mask).sum())
    # pos_weight scales the positive term
    assert masked_loss(out, hit, vel, off, mask, pos_weight=5.0)[1]["hit"] > st["hit"]


def test_few_training_steps_run(tmp_path):
    b = batch(make_dir(tmp_path / "d"), 4)
    m = tiny_model().train()
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    g = torch.Generator().manual_seed(0)
    for _ in range(3):
        loss, st = training_loss(m, b, CFG, g)
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        opt.step()
    assert torch.isfinite(loss) and TINY.n_layers == 2
