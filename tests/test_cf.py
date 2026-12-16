r"""Closed-form penalty (``loss="cf"``): the variance $\hat V$ of Section 4 and the Gaussian
surrogate $A(z, \hat V)$ of Section 3.3.

The reference values come from ``masked_reference``: a dense evaluation of Theorem 4.2 and a
Monte Carlo average over masked members. The recalibration gains are perturbed away from zero so
that the factors $F_l$ (Appendix A.5) are exercised.
"""
import math

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
import torch.nn.functional as F  # noqa: E402

from flmnet.config import RHO as CFG_RHO, Config  # noqa: E402
from flmnet.tower import GH_LAM, GH_N, GH_XI, RHO, FieldLocalTower, SingleTower, gh_softplus_gap  # noqa: E402
from flmnet.train import _fwd_bwd  # noqa: E402
from masked_reference import (cf_terms, cross_layer_second_order, exact_variance,  # noqa: E402
                              masked_logits, perturb)

C_REAL, D_REAL = 10, 10   # frappe: a registered dataset without numeric fields


def _tower(C=4, d=4, L=3, M=1, seed=20260829, dtype=torch.float64):
    torch.manual_seed(seed)
    t = FieldLocalTower("cpu", C=C, d=d, L=L, M=M).to(dtype).eval()
    return perturb(t)


def _x(t, n, seed):
    return torch.randn(n, t.h, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def _model(kappa=2.0, loss="cf", seed=4321, emb=0.01, rho=RHO, L=2, M=1):
    cfg = Config(data="/dev/null", blind_test=True, world="frappe", L=L, M=M, kappa=kappa, C=C_REAL, d=D_REAL,
                 loss=loss, emb_init_std=emb, rho=rho).check()
    torch.manual_seed(seed)
    return SingleTower(C_REAL, [5] * C_REAL, cfg, "cpu")


def _batch(n=16, seed=913):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 5, (n, C_REAL), generator=g), (torch.rand(n, generator=g) > 0.5).float()


# ----------------------------------------------------------------------------- variance
def test_closed_form_matches_exact_moments():
    t = _tower()
    _z, a, rs, e1s, fs, V, Vd, Vo = cf_terms(t, _x(t, 6, 11), RHO)
    Vex = exact_variance(t, a, rs, e1s, fs, RHO)
    assert (Vex > 0).all()
    ratio = V.numpy() / Vex
    assert np.all((ratio >= 0.99) & (ratio <= 1.01)), ratio
    assert torch.allclose(V, Vd + Vo)
    assert (Vd >= 0).all()


@pytest.mark.parametrize("C,d,L,M", [(4, 2, 3, 1), (5, 2, 2, 2), (3, 4, 4, 1)])
def test_cheap_form_drops_mainly_the_cross_layer_second_order_term(C, d, L, M):
    """Adding the omega^2 cross-layer term back removes most of the gap to the exact variance
    (what remains is of order omega^3)."""
    t = _tower(C=C, d=d, L=L, M=M)
    _z, a, rs, e1s, fs, V, _Vd, _Vo = cf_terms(t, _x(t, 6, 11), RHO)
    Vex = exact_variance(t, a, rs, e1s, fs, RHO)
    V2 = cross_layer_second_order(t, a, rs, e1s, fs, RHO)
    err1 = np.abs(V.numpy() - Vex) / Vex
    err2 = np.abs(V.numpy() + V2 - Vex) / Vex
    assert err2.max() <= 0.01 and err2.sum() < 0.5 * err1.sum(), (err1, err2)


def test_exact_variance_matches_monte_carlo():
    t = _tower()
    x0 = _x(t, 1, 3)
    _z, a, rs, e1s, fs, V, _Vd, _Vo = cf_terms(t, x0, RHO)
    Vex = float(exact_variance(t, a, rs, e1s, fs, RHO)[0])
    n = 20000
    zs = masked_logits(t, x0.expand(n, -1).contiguous(), RHO, torch.Generator().manual_seed(4242))
    Vmc = float(zs.var(unbiased=False))
    m4 = float(((zs - zs.mean()) ** 4).mean())
    se = math.sqrt(max(m4 - Vmc * Vmc, 0.0) / n)
    assert abs(Vmc - Vex) <= 3.0 * se, (Vex, Vmc, se)
    assert abs(float(V[0]) - Vmc) <= 3.0 * se + 0.01 * Vex


def test_mean_over_masks_is_the_clean_forward_pass():
    """Proposition 4.1: the gates read x_0 only, so E_m[z_m] equals the clean logit."""
    t = _tower()
    x0 = _x(t, 1, 5)
    with torch.no_grad():
        z, _ = t(x0)
    n = 20000
    zs = masked_logits(t, x0.expand(n, -1).contiguous(), RHO, torch.Generator().manual_seed(909))
    se = float(zs.std(unbiased=True)) / math.sqrt(n)
    assert abs(float(zs.mean()) - float(z[0])) <= 3.0 * se


def test_masked_reference_at_rho_zero_is_the_clean_chain():
    t = _tower()
    x0 = _x(t, 8, 6)
    with torch.no_grad():
        z, _ = t(x0)
    assert torch.equal(masked_logits(t, x0, 0.0, torch.Generator().manual_seed(1)), z)


@pytest.mark.parametrize("C,d,L,M", [(4, 4, 3, 1), (5, 2, 4, 2)])
def test_diagonal_recursion_matches_direct_subtraction(C, d, L, M):
    t = _tower(C=C, d=d, L=L, M=M, seed=77)
    x0 = _x(t, 5, 13)
    _z, a, rs, e1s, fs, _V, Vd, _Vo = cf_terms(t, x0, RHO)
    om = RHO / (1.0 - RHO)
    B = int(x0.shape[0])
    with torch.no_grad():
        prod_q = torch.ones_like(a)
        prod_e = torch.ones_like(a)
        for li in range(t.L):
            r_flat = rs[li].reshape(B, -1)
            K = F.linear(r_flat * r_flat, t.U[li] * t.U[li])
            if fs[li] is not None:
                K = K * fs[li] * fs[li]
            prod_q = prod_q * (e1s[li] ** 2 + om * K)
            prod_e = prod_e * e1s[li] ** 2
        direct = (a ** 2 * ((1.0 + om) ** t.L * prod_q - prod_e)).sum(-1)
    assert torch.allclose(Vd, direct, rtol=1e-10, atol=1e-12)


def test_leave_one_out_products_need_no_division():
    """P_{-l} is a prefix times a suffix product, so E1 = 0 in one coordinate is harmless."""
    t = _tower()
    x0 = _x(t, 3, 21)
    with torch.no_grad():
        xp = t._x0p(x0)
        fs = t._fg_layer_factors(x0)
        _z, _xL, gs, _e1s, _rs = t._clean_chain(xp, fs)
        t.c[1][0] -= 1.0 + gs[1][0, 0]
    _z, _a, _rs, e1s, _fs, V, Vd, Vo = cf_terms(t, x0, RHO)
    assert float(e1s[1][0, 0].abs()) < 1e-12
    assert torch.isfinite(V).all() and torch.isfinite(Vd).all() and torch.isfinite(Vo).all()


def test_rho_zero_gives_exactly_zero_variance_and_penalty():
    t = _tower()
    z, _a, _rs, _e1s, _fs, V, Vd, Vo = cf_terms(t, _x(t, 6, 31), 0.0)
    for x in (V, Vd, Vo):
        assert torch.equal(x, torch.zeros_like(x))
        assert torch.equal(gh_softplus_gap(z, x), torch.zeros_like(z))


def test_default_rho_is_the_same_in_config_and_tower():
    assert CFG_RHO == RHO == Config().rho == 0.1
    t = _tower()
    x0 = _x(t, 4, 717)
    a = cf_terms(t, x0, None)[5:]
    b = cf_terms(t, x0, RHO)[5:]
    for u, v in zip(a, b):
        assert torch.equal(u, v)


# ----------------------------------------------------------------------------- Gauss-Hermite
def test_gauss_hermite_nodes_and_weights():
    assert GH_N == 3
    assert sorted(round(v, 12) for v in GH_XI) == sorted(round(v, 12) for v in (-math.sqrt(3.0), 0.0, math.sqrt(3.0)))
    for xi, lam in zip(GH_XI, GH_LAM):
        assert abs(lam - (2.0 / 3.0 if abs(xi) < 1e-12 else 1.0 / 6.0)) < 1e-12
    assert abs(sum(GH_LAM) - 1.0) < 1e-12
    assert abs(sum(lam * x * x for x, lam in zip(GH_XI, GH_LAM)) - 1.0) < 1e-12


def test_gap_is_exactly_zero_for_nonpositive_variance():
    z = torch.randn(64, dtype=torch.float64) * 3.0
    for V in (torch.zeros(64, dtype=torch.float64), -torch.rand(64, dtype=torch.float64)):
        A = gh_softplus_gap(z, V)
        assert torch.equal(A, torch.zeros_like(A))


def test_gap_second_order_and_boundedness():
    z = torch.tensor([-2.0, -0.5, 0.0, 1.0, 3.0], dtype=torch.float64)
    V = torch.full_like(z, 1e-06)
    want = 0.5 * torch.sigmoid(z) * (1 - torch.sigmoid(z)) * V
    assert torch.allclose(gh_softplus_gap(z, V), want, rtol=0.001, atol=1e-12)
    big = gh_softplus_gap(z, torch.full_like(z, 100.0))
    assert (big >= 0).all() and (big <= math.sqrt(3.0) * 10.0).all()


def test_gap_gradient_is_finite_at_zero_variance():
    z = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    V = torch.zeros(4, dtype=torch.float64, requires_grad=True)
    gh_softplus_gap(z, V).sum().backward()
    assert torch.isfinite(z.grad).all() and torch.isfinite(V.grad).all()


# ----------------------------------------------------------------------------- full model
def test_evaluation_builds_no_variance_and_training_does_not_change_z():
    m = _model(emb=0.0001, seed=1234)
    xb = torch.randint(0, 5, (8, C_REAL))
    m.eval()
    with torch.no_grad():
        z_eval, info = m(xb)
    assert "cf" not in info
    m.train()
    z_tr, info_tr = m(xb)
    assert set(info_tr["cf"]) == {"V", "A", "V_diag", "V_off"}
    assert torch.equal(z_eval, z_tr.detach())


def test_kappa_zero_is_bitwise_identical_to_plain_bce():
    xb, yb = _batch(seed=8)
    out = {}
    for loss in ("cf", ""):
        m = _model(kappa=0.0, loss=loss, seed=20260829, emb=0.0001)
        m.train()
        opt = torch.optim.Adam(m.parameters(), lr=0.001)
        z, info = m(xb)
        assert "cf" not in info and m.aux_loss(z, info) is None
        bce, tot = _fwd_bwd(m, opt, xb, yb)
        out[loss] = (z.detach().clone(), bce.clone(), tot.clone(), m.tower.U[0].grad.detach().clone())
        assert m.tower.field_stats()["cf_steps"] == 0
    for u, v in zip(out["cf"], out[""]):
        assert torch.equal(u, v)


def test_training_step_adds_kappa_times_mean_gap():
    m = _model()
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    xb, yb = _batch(n=8, seed=3)
    m.train()
    before = m.tower.U[0].detach().clone()
    z0, info0 = m(xb)
    want = (F.binary_cross_entropy_with_logits(z0, yb) + 2.0 * info0["cf"]["A"].mean()).detach()
    bce, loss = _fwd_bwd(m, opt, xb, yb)
    opt.step()
    assert torch.isfinite(loss) and float(loss) > float(bce)
    assert torch.equal(loss, want)
    assert not torch.equal(before, m.tower.U[0].detach())
    st = m.tower.field_stats()
    assert st["cf_steps"] == 2 and st["cf_gh_n"] == 3
    assert math.isfinite(st["cf_V_mean"]) and math.isfinite(st["cf_A_mean"])
    assert math.isfinite(st["cf_diag_share"] + st["cf_off_share"])


def test_penalty_gradient_reaches_every_parameter_group():
    m = _model(seed=999)
    m.train()
    z, info = m(torch.randint(0, 5, (8, C_REAL)))
    m.aux_loss(z, info).backward()
    names = dict(m.named_parameters())
    for name in ("emb.weight", "tower.A.0", "tower.b.0", "tower.U.0", "tower.c.0", "tower.head.weight",
                 "tower.beta_fg"):
        p = names[name]
        assert p.grad is not None and float(p.grad.abs().sum()) > 0, name


def test_rho_changes_only_the_penalty():
    xb, yb = _batch(seed=4)
    got = {}
    for rho in (0.1, 0.2):
        m = _model(rho=rho, seed=9091, emb=0.0001)
        m.train()
        z, info = m(xb)
        got[rho] = (z.detach(), info["cf"]["V"].detach())
    assert torch.equal(got[0.1][0], got[0.2][0])
    assert not torch.equal(got[0.1][1], got[0.2][1])


@pytest.mark.parametrize("kw,msg", [
    (dict(loss="", kappa=2.0), "kappa > 0 requires loss='cf'"),
    (dict(loss="cfdiag", kappa=2.0), "loss must be one of"),
    (dict(loss="", kappa=0.0, rho=0.2), "only meaningful with loss='cf'"),
    (dict(loss="cf", kappa=2.0, rho=0.0), r"\(0, 0.5\]"),
    (dict(loss="cf", kappa=2.0, rho=0.51), r"\(0, 0.5\]"),
    (dict(loss="cf", kappa=2.0, rho=-0.1), r"\(0, 0.5\]"),
])
def test_config_rejects(kw, msg):
    base = dict(data="/dev/null", blind_test=True, world="frappe", L=4, M=5, C=C_REAL, d=D_REAL, emb_init_std=0.0001)
    base.update(kw)
    with pytest.raises(ValueError, match=msg):
        Config(**base).check()


@pytest.mark.parametrize("kappa", [0.25, 1.0, 2.0, 3.0])
@pytest.mark.parametrize("rho", [0.05, 0.1, 0.2])
def test_config_accepts_the_kappa_rho_grid(kappa, rho):
    Config(data="/dev/null", blind_test=True, world="frappe", L=4, M=5, kappa=kappa, rho=rho, C=C_REAL, d=D_REAL,
           loss="cf", emb_init_std=0.0001, ckpt=True).check()
