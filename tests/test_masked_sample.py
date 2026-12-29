import math

import pytest
import torch
from _masked_util import batch, make_dir, tiny_model

from drumgen.diffusion.data import N_OFF, N_VEL, A, T
from drumgen.diffusion.model import MASK
from drumgen.diffusion.sample import SAMPLERS, SampleConfig, sample


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    return batch(make_dir(tmp_path_factory.mktemp("d")), 3), tiny_model()


def spy(model):
    """Record the (state, tags) of every model call."""
    calls, orig = [], model.forward

    def wrapped(state, vel, off, acc, tags, beat_s):
        calls.append((state.clone(), tags.clone()))
        return orig(state, vel, off, acc, tags, beat_s)

    model.forward = wrapped
    return calls


@pytest.mark.parametrize("sampler", SAMPLERS)
@pytest.mark.parametrize("hit_rule", ["sample", "threshold"])
def test_reveals_everything_and_never_changes_revealed(setup, sampler, hit_rule):
    b, _ = setup
    K = 4
    m = tiny_model()
    calls = spy(m)
    out = sample(m, b, SampleConfig(sampler, K, hit_rule, seed=1))
    n_calls = 1 if sampler == "one_pass" else K
    assert len(calls) == n_calls
    assert (calls[0][0] == MASK).all()  # starts from all-MASK
    masked_counts = [(c[0] == MASK).flatten(1).sum(1) for c in calls]
    for prev, nxt in zip(calls, calls[1:]):
        shown = prev[0] != MASK
        assert torch.equal(prev[0][shown], nxt[0][shown])  # revealed positions never change
        assert ((nxt[0] != MASK) | (prev[0] == MASK)).all()  # and never get re-masked
    if n_calls > 1:
        assert all((a > c).all() or (a == c).all() for a, c in zip(masked_counts, masked_counts[1:]))
    assert out["hit"].shape == (3, T, A) and out["hit"].max() <= 1
    assert (out["vel"][out["hit"] == 0] == 0).all() and (out["off"][out["hit"] == 0] == 0).all()
    assert out["vel"].max() < N_VEL and out["off"].max() < N_OFF


@pytest.mark.parametrize("sampler", ["random", "confidence"])
def test_cosine_budget(setup, sampler):
    b, _ = setup
    m = tiny_model()
    calls = spy(m)
    K = 5
    sample(m, b, SampleConfig(sampler, K))
    for k, (state, _) in enumerate(calls):  # masked count before step k+1
        want = round(T * A * math.cos(math.pi / 2 * k / K)) if k else T * A
        assert ((state == MASK).flatten(1).sum(1) == want).all()


@pytest.mark.parametrize("sampler", SAMPLERS)
def test_inpainting_keeps_known_positions(setup, sampler):
    b, model = setup
    g = torch.Generator().manual_seed(0)
    known = torch.rand(3, T, A, generator=g) < 0.3
    known[:, :48] = True  # first bar given, as for continuation
    m = tiny_model()
    calls = spy(m)
    out = sample(m, b, SampleConfig(sampler, 3, seed=2), known=(known, b["hit"], b["vel"], b["off"]))
    for k in ("hit", "vel", "off"):
        assert torch.equal(out[k][known], b[k][known])
    assert ((calls[0][0] == MASK) == ~known).all()  # known positions are visible from the start


@pytest.mark.parametrize("sampler", SAMPLERS)
def test_deterministic_given_seed(setup, sampler):
    b, model = setup
    sc = SampleConfig(sampler, 3, seed=7, vel_rule="sample")
    a, c = sample(model, b, sc), sample(model, b, sc)
    assert all(torch.equal(a[k], c[k]) for k in a)
    d = sample(model, b, SampleConfig(sampler, 3, seed=8, vel_rule="sample"))
    assert any(not torch.equal(a[k], d[k]) for k in a)


class Stub(torch.nn.Module):
    """Fixed hit probabilities: articulation 0 has 30 % positives, articulation 1 has 5 %."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        pos = torch.zeros(T, A, dtype=torch.bool)
        pos[: int(0.3 * T), 0] = True
        pos[: int(0.05 * T), 1] = True
        u = torch.rand(T, A, generator=torch.Generator().manual_seed(0))
        p = torch.where(pos, 0.6 + 0.3 * u, 0.01 + 0.09 * u)  # positives are less confident than negatives
        self.logit = torch.log(p / (1 - p))

    def forward(self, state, vel, off, acc, tags, beat_s):
        B = state.shape[0]
        return (self.logit.expand(B, T, A), torch.zeros(B, T, A, N_VEL), torch.zeros(B, T, A, N_OFF))


def test_balanced_reveals_positives_in_proportion(setup):
    b, _ = setup
    stub = Stub()
    calls = spy(stub)
    sample(stub, b, SampleConfig("balanced", 2, "threshold"))
    state2 = calls[1][0][0]  # after step 1 of 2
    shown = state2 != MASK
    for a, frac in ((0, 0.3), (1, 0.05)):
        n_shown = int(shown[:, a].sum())
        n_pos = int((state2[:, a] == 2).sum())
        assert n_shown == round(T * (1 - math.cos(math.pi / 4)))
        assert abs(n_pos / n_shown - frac) < 0.04
    # MaskGIT confidence, by contrast, reveals the (more confident) negatives first: no positives at all
    stub2 = Stub()
    calls2 = spy(stub2)
    sample(stub2, b, SampleConfig("confidence", 2, "threshold"))
    assert (calls2[1][0][:, :, :2] == 2).sum() == 0
