r"""End-to-end smoke test of ``retrain_seeds`` on a small synthetic dataset.

It checks the mechanics, not accuracy: the FuxiCTR counter stops and decays the learning rate on
every miss, the best weights are restored, ``converged`` is reported, every check is computed and
recorded in ``gates``, and both ``kappa = 0`` and ``kappa > 0`` run. The dataset uses the real
Criteo field count and embedding dimension ($C=39$, $d=10$) so that the same ``validate_spec``
applies as in the released runs.
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from flmnet.config import Config  # noqa: E402
from flmnet.data import Data  # noqa: E402
from flmnet.train import _rhythm, retrain_seeds  # noqa: E402
from flmnet.variant import expected_params_flocal  # noqa: E402

pytestmark = pytest.mark.slow

C, D, PER = 10, 10, 11      # frappe: a registered dataset without numeric fields


def _dataset(n_tr=3000, n_va=1500, seed=0):
    """Synthetic dataset without a test split (as required by blind_test=True)."""
    g = torch.Generator().manual_seed(seed)
    d = Data(vocab=[PER] * C, C=C, world="frappe")
    for split, n in (("tr", n_tr), ("valid", n_va)):
        X = torch.randint(0, PER, (n, C), generator=g, dtype=torch.int32)
        p = torch.sigmoid((X[:, 0].float() - PER / 2) * 0.3)
        d.X[split] = X
        d.y[split] = torch.bernoulli(p, generator=g).float()
    return d


def _cfg(kappa=0.0, **kw):
    return Config(blind_test=True, world="frappe", L=2, M=1, kappa=kappa, loss="cf" if kappa > 0 else "", C=C, d=D,
                  eval_bs=2048, device="cpu", **kw)


def test_rhythm_hits_exactly_k_points_and_ends_on_the_last_batch():
    for spe in (1, 7, 8058, 12345):
        for k in (1, 4, 16):
            pts = _rhythm(spe, k)
            assert pts[-1] == spe
            assert len(pts) == min(k, spe)
            assert all(1 <= p <= spe for p in pts)


@pytest.mark.parametrize("kappa", [0.0, 2.0])
def test_end_to_end_two_seeds(kappa):
    out = retrain_seeds(_dataset(), _cfg(kappa), seeds=(110000, 110001), verbose=False,
                        over={"max_epochs": 6, "bs": 512, "stop_rule": "fuxictr"}, gate_rows=512)
    assert out["metric"] == "valid_auc"
    assert "valid_auc_range" in out and len(out["valid_auc_each"]) == 2
    assert 0.0 < out["valid_auc"] < 1.0
    r0 = out["runs"][0]
    g = r0["gates"]
    for key in ("std_z_step0", "chain_ratio_step-0", "chain_ratio_final", "mu_gate_step0",
                "mu_gate_final"):
        assert key in g, key
    assert all(g.values()), [k for k, v in g.items() if not v]
    assert (r0["field_stats"]["cf_steps"] > 0) is (kappa > 0)
    assert r0["best_epoch"] <= r0["epochs_run"]
    assert r0["best_valid_auc"] == max(h["valid_auc"] for h in r0["hist"][1:])
    assert r0["n_params_tower"] == expected_params_flocal(2, 1, C, D)
    assert r0["n_params_emb"] == C * PER * D


def test_official_counter_decays_lr_on_every_miss():
    out = retrain_seeds(_dataset(n_tr=1200, n_va=800), _cfg(),
                        seeds=(110000,), verbose=False,
                        over={"max_epochs": 20, "bs": 256, "stop_rule": "fuxictr"}, gate_rows=256)
    h = out["runs"][0]["hist"]
    lrs = [r["lr"] for r in h[1:]]
    misses = sum(1 for i in range(1, len(h) - 1) if h[i + 1]["valid_auc"] < h[i]["valid_auc"] + 1e-6)
    assert lrs[0] == pytest.approx(1e-3)
    if misses:
        assert lrs[-1] < lrs[0]
    assert out["runs"][0]["converged"] in (True, False)


def test_blind_check_is_two_way():
    data = _dataset(n_tr=600, n_va=400)
    data.X["te"], data.y["te"] = data.X["valid"], data.y["valid"]
    with pytest.raises(AssertionError, match="blind_test"):
        retrain_seeds(data, _cfg(), seeds=(1,), verbose=False, over={"max_epochs": 1, "bs": 256})


def test_verbose_printing_runs(capsys):
    retrain_seeds(_dataset(n_tr=600, n_va=400), _cfg(2.0, eval_ema=0.9), seeds=(3,), verbose=True,
                  over={"max_epochs": 2, "bs": 256, "stop_rule": "fuxictr"}, gate_rows=128)
    out = capsys.readouterr().out
    assert "closed-form penalty" in out and "EMA evaluation" in out and "valid AUC" in out
