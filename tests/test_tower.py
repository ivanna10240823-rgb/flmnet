r"""The FLMNet tower: shapes and parameter counts, initialization, gate source, recalibration,
the step-0 analytic volume, and the embedding layer of ``SingleTower``."""
import math

import pytest

torch = pytest.importorskip("torch")

from flmnet.config import Config  # noqa: E402
from flmnet.tower import (FieldLocalTower, SingleTower, analytic_step0_chain_ratio,  # noqa: E402
                          analytic_step0_std_z, h_from_Cd, validate_spec)
from flmnet.train import CHAIN_RATIO_BAND, STD_Z_BAND  # noqa: E402
from flmnet.variant import (GateSpec, expected_params_flocal, field_local_k,  # noqa: E402
                            field_local_shapes, flocal_flops_per_sample)
from masked_reference import perturb  # noqa: E402

C_REAL, D_REAL = 39, 10
WORLD, C_W = "frappe", 10      # a registered dataset without numeric fields, for SingleTower


def _tower(C=4, d=4, L=3, M=1, seed=110000, dtype=torch.float64):
    torch.manual_seed(seed)
    return FieldLocalTower("cpu", C=C, d=d, L=L, M=M).to(dtype).eval()


def _cfg(**kw):
    base = dict(data="/dev/null", blind_test=True, world=WORLD, L=2, M=1, kappa=0.0, C=C_W, d=D_REAL,
                emb_init_std=0.01)
    base.update(kw)
    return Config(**base).check()


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    return SingleTower(C_W, [7] * C_W, _cfg(**kw), "cpu")


# ----------------------------------------------------------------------------- shapes
def test_h_and_k_are_computed():
    assert h_from_Cd(39, 10) == 390
    assert field_local_k(39, 390, 5) == 50
    with pytest.raises(ValueError, match="not divisible"):
        field_local_k(7, 10, 1)


@pytest.mark.parametrize("C,d,L,M", [(39, 10, 4, 5), (22, 10, 3, 5), (13, 128, 2, 5), (10, 10, 2, 13),
                                     (7, 16, 2, 13), (4, 4, 3, 1)])
def test_param_count_matches_the_formula(C, d, L, M):
    torch.manual_seed(0)
    t = FieldLocalTower("cpu", C=C, d=d, L=L, M=M)
    h, k = C * d, field_local_k(C, C * d, M)
    want = L * (C * k * d + C * k + h * C * k + h) + (h + 1) + 2 * 2 * C * C + 2 * C
    assert t.n_params() == expected_params_flocal(L, M, C, d) == want
    assert t.flops_per_sample() == flocal_flops_per_sample(L, M, C, d) == \
        L * (C * k * d + C * k * h) + h + 2 * C * C * d
    assert {n: tuple(p.shape) for n, p in t.named_parameters()} == field_local_shapes(L, M, C, d)


def test_shape_check_catches_an_extra_parameter():
    t = _tower()
    t.extra = torch.nn.Parameter(torch.zeros(3))
    with pytest.raises(AssertionError, match="differ from the expected"):
        t.assert_shapes()


def test_shape_check_catches_the_wrong_dataset():
    with pytest.raises(AssertionError, match="dataset has C=5"):
        _tower().assert_shapes(C=5)


def test_initialization_check_passes_and_catches_nonzero_biases():
    t = _tower(dtype=torch.float32)
    t.assert_shapes(factory=True)
    with torch.no_grad():
        t.c[0][0] = 0.5
    with pytest.raises(AssertionError, match="must start at zero"):
        t.assert_shapes(factory=True)
    t = _tower(dtype=torch.float32)
    with torch.no_grad():
        t.beta_fg[0, 0] = 0.1
    with pytest.raises(AssertionError, match="beta_fg must start at zero"):
        t.assert_shapes(factory=True)


def test_initialization_check_catches_a_wrong_spread():
    torch.manual_seed(1)
    t = FieldLocalTower("cpu", C=C_REAL, d=D_REAL, L=2, M=5)
    with torch.no_grad():
        t.U[0].mul_(14.0)
    with pytest.raises(AssertionError, match="U.0 initial std"):
        t.assert_shapes(factory=True)


@pytest.mark.parametrize("bad", ["src=self", "init=ours", "flocal=0", "fgate=0", "fgroups=1", "fdepth=1",
                                 "act=softplus", "gbody=deep"])
def test_only_the_released_spec_is_accepted(bad):
    with pytest.raises(ValueError):
        GateSpec.parse(bad)


def test_spec_string_and_tag():
    spec = GateSpec.parse("src=glob,init=author,flocal=1,fgate=1,fgroups=2,fdepth=2")
    assert spec == GateSpec() == GateSpec.parse("")
    assert spec.tag() == "glob-author-flocal-fg-fgg2-fgd2"
    assert GateSpec.parse(str(spec)) == spec


# ----------------------------------------------------------------------------- gate source
def test_gate_source_check_passes_and_leaves_no_side_effect():
    t = _tower()
    before = {k: v.clone() for k, v in t.state_dict().items()}
    assert t.assert_gate_source() is False
    for k, v in t.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_gate_source_check_catches_a_gate_that_reads_the_carrier():
    t = _tower()
    orig = t._clean_chain

    def carrier_chain(xp, fs, want_r=False):
        B = int(xp.shape[0])
        x = xp
        gs, e1s = [], []
        for li in range(t.L):
            r = torch.relu(t._gate_body(li, x.view(B, t.C, t.d)))
            g = t._mix(li, r.reshape(B, -1))
            e1 = 1.0 + g
            if fs[li] is not None:
                e1 = e1 * fs[li]
            x = x * e1
            gs.append(g)
            e1s.append(e1)
        return t._readout(x), x, gs, e1s, None

    t._clean_chain = carrier_chain
    try:
        with pytest.raises(AssertionError, match="do not read x_0"):
            t.assert_gate_source()
    finally:
        t._clean_chain = orig


# ----------------------------------------------------------------------------- recalibration
def test_recalibration_groups_match_a_handwritten_block_form():
    C, d = 3, 4
    t = perturb(_tower(C=C, d=d, L=2))
    x = torch.randn(5, t.h, generator=torch.Generator().manual_seed(11), dtype=torch.float64)
    Hf = t.fgroups
    with torch.no_grad():
        got = t._x0p(x).view(5, C, d)
        x0c = x.view(5, C, d)
        W = t.Wfg[0]
        dh = d // Hf
        want = torch.empty_like(x0c)
        for f in range(C):
            for q in range(d):
                acc = torch.zeros(5, dtype=torch.float64)
                for fp in range(C):
                    acc = acc + W[q // dh, f, fp] * x0c[:, fp, q]
                want[:, f, q] = x0c[:, f, q] * (1.0 + t.beta_fg[0, f] * acc)
    assert torch.allclose(got, want, atol=1e-14, rtol=0)
    with torch.no_grad():
        t.Wfg[0, 0].zero_()
        got2 = t._x0p(x).view(5, C, d)
    assert not torch.equal(got2[:, :, :dh], got[:, :, :dh])
    assert torch.equal(got2[:, :, dh:], got[:, :, dh:])


def test_layer_factors_read_x0_not_the_carrier():
    t = perturb(_tower(C=4, d=4, L=3))
    gen = torch.Generator().manual_seed(13)
    x = torch.randn(5, t.h, generator=gen, dtype=torch.float64)
    with torch.no_grad():
        fs0 = [None if f is None else f.clone() for f in t._fg_layer_factors(x)]
        z0 = t(x)[0].clone()
        for p in (t.A[0], t.b[0], t.U[0], t.c[0]):
            p.add_(1.5 * torch.randn(*p.shape, generator=gen, dtype=torch.float64))
        fs1 = t._fg_layer_factors(x)
        z1 = t(x)[0]
    assert not torch.equal(z0, z1)
    assert sum(f is not None for f in fs1) == t.fdepth - 1
    for a, b in zip(fs0, fs1):
        assert (a is None and b is None) or torch.equal(a, b)


def test_recalibration_parameters_receive_gradients_once_active():
    t = perturb(_tower()).train()
    x = torch.randn(6, t.h, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    z, _ = t(x)
    z.pow(2).sum().backward()
    assert float(t.Wfg.grad.abs().sum()) > 0 and float(t.beta_fg.grad.abs().sum()) > 0


def test_field_stats_report_the_recalibration_axes():
    st = _tower().field_stats()
    assert (st["fgate"], st["fgroups"], st["fdepth"]) == (True, 2, 2)
    assert st["beta_fg_absmax"] == 0.0 and st["Wfg_fro"] > 0


# ----------------------------------------------------------------------------- step-0 volume
@pytest.mark.parametrize("L,M", [(2, 1), (3, 5), (4, 5)])
def test_analytic_step0_volume_matches_a_real_tower(L, M):
    torch.manual_seed(1234)
    t = FieldLocalTower("cpu", C=C_REAL, d=D_REAL, L=L, M=M)
    q0 = 1.0
    x0 = torch.randn(512, t.h) * math.sqrt(q0 / D_REAL)
    with torch.no_grad():
        z, mom = t(x0, return_moments=True)
    got, want = float(z.std()), analytic_step0_std_z(L, M, d=D_REAL, C=C_REAL, q0=q0)
    ratio = float(mom["xL"].std() / x0.std())
    want_r = analytic_step0_chain_ratio(L, M, d=D_REAL, C=C_REAL, q0=q0)
    assert 1.0 / STD_Z_BAND <= got / want <= STD_Z_BAND
    assert 1.0 / CHAIN_RATIO_BAND <= ratio / want_r <= CHAIN_RATIO_BAND
    assert got == pytest.approx(want, rel=0.25)


def test_analytic_step0_volume_scales_with_q0():
    on = analytic_step0_std_z(3, 1, d=D_REAL, C=C_REAL, q0=1.0)
    off = analytic_step0_std_z(3, 1, d=D_REAL, C=C_REAL, q0=0.1)
    assert off < on
    assert off / on == pytest.approx(math.sqrt(0.1), rel=0.35)


# ----------------------------------------------------------------------------- validate_spec
@pytest.mark.parametrize("over,pat", [({"L": 9}, "L must be in"), ({"M": 0}, "L must be in"),
                                      ({"d": 16}, "needs C=39"), ({"variant": "fgroups=1"}, "unsupported")])
def test_validate_spec_rejects(over, pat):
    cfg = Config(data="/dev/null", blind_test=True, L=2, M=1, C=C_REAL, d=D_REAL)
    for k, v in over.items():
        setattr(cfg, k, v)
    with pytest.raises(ValueError, match=pat):
        validate_spec(cfg)


def test_validate_spec_requires_blind_test():
    cfg = Config(data="/dev/null", blind_test=False, L=2, M=1, C=C_REAL, d=D_REAL)
    with pytest.raises(ValueError, match="blind_test=True"):
        validate_spec(cfg)


# ----------------------------------------------------------------------------- SingleTower
def test_kappa_zero_has_no_penalty():
    m = _model()
    m.train()
    z, info = m(torch.randint(0, 7, (16, C_W)))
    assert "cf" not in info and m.aux_loss(z, info) is None


def test_kappa_positive_gives_a_scalar_penalty():
    m = _model(kappa=2.0, loss="cf")
    m.train()
    z, info = m(torch.randint(0, 7, (16, C_W)))
    a = m.aux_loss(z, info)
    assert a.dim() == 0 and torch.isfinite(a) and float(a) >= 0


def test_moment_gates_are_green_on_a_fresh_model():
    out = _model().moment_gates(torch.randint(0, 7, (64, C_W)))
    assert out["mu_gate"] and out["rows"] == 64
    assert "field_stats" in out


def test_mean_check_turns_red_when_the_forward_pass_is_altered():
    m = _model()
    orig = m.tower.forward

    def shifted(*a, **k):
        z, mom = orig(*a, **k)
        return z + 1.0, mom

    m.tower.forward = shifted
    try:
        assert not m.moment_gates(torch.randint(0, 7, (32, C_W)))["mu_gate"]
    finally:
        m.tower.forward = orig


def test_feats_are_field_major():
    m = _model()
    X = torch.randint(0, 7, (5, C_W))
    f = m.feats(X)
    raw = m.emb(X.long() + m.offset)
    for j in (0, 1, 5, 9):
        assert torch.allclose(f[:, j * D_REAL:(j + 1) * D_REAL], raw[:, j, :])


def test_same_seed_gives_the_same_model():
    a, b = _model(seed=5), _model(seed=5)
    for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert na == nb and torch.equal(pa, pb)
