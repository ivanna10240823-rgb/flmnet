"""Dual-source field-level masking (rho_f / V_fdrop) config checks and bitwise fallback tests."""
import pytest

from flmnet.config import Config


def test_rho_f_config_gates():
    c0 = Config(loss="cf", kappa=2.0, variant="src=glob,init=author,flocal=1")
    c0.check()
    assert c0.rho_f == 0.0

    ca = Config(loss="cf", kappa=2.0, rho=0.03, rho_f=0.30,
                variant="src=glob,init=author,flocal=1,fgate=1,fgroups=2,fdepth=2")
    ca.check()
    assert ca.rho == pytest.approx(0.03) and ca.rho_f == pytest.approx(0.30)

    cp = Config(loss="cf", kappa=2.0, rho=0.0, rho_f=0.20,
                variant="src=glob,init=author,flocal=1")
    cp.check()

    with pytest.raises(ValueError):
        Config(loss="cf", kappa=2.0, rho=0.0, rho_f=0.0,
               variant="src=glob,init=author,flocal=1").check()

    with pytest.raises(ValueError):
        Config(loss="", kappa=0.0, rho=0.1, rho_f=0.2,
               variant="src=glob,init=author,flocal=1").check()

    with pytest.raises(ValueError):
        Config(loss="cf", kappa=2.0, rho=0.03, rho_f=0.85,
               variant="src=glob,init=author,flocal=1").check()


def test_fdrop_bitwise_off_and_positive_on():
    torch = pytest.importorskip("torch")
    from flmnet.tower import FieldLocalTower
    from flmnet.variant import GateSpec

    torch.manual_seed(42)
    spec = GateSpec.parse("src=glob,init=author,flocal=1,fgate=1,fgroups=2,fdepth=2")
    m = FieldLocalTower("cpu", C=6, d=4, L=3, M=2, spec=spec)
    with torch.no_grad():
        m.beta_fg.fill_(0.2)
    x = torch.randn(8, 24, requires_grad=True)

    z0, mom0 = m(x, cf=True, rho=0.1)
    z1, mom1 = m(x, cf=True, rho=0.1, rho_f=0.0)
    assert torch.equal(z0, z1)
    assert torch.equal(mom0["cf"]["V"], mom1["cf"]["V"])

    z2, mom2 = m(x, cf=True, rho=0.03, rho_f=0.30)
    z3, mom3 = m(x, cf=True, rho=0.03, rho_f=0.0)
    assert torch.equal(z2, z3)
    diff = mom2["cf"]["V"] - mom3["cf"]["V"]
    assert (diff > 0).all()
    loss = z2.sum() + mom2["cf"]["A"].sum()
    loss.backward()
    assert torch.isfinite(loss).all() and torch.isfinite(x.grad).all()
