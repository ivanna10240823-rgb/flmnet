r"""Numeric fields in the trainer (``flmnet/train.py``): four checks, each must be able to fail.

``Xnum`` in ``data.py`` and ``wnum`` in ``tower.py`` are covered by ``tests/test_numeric_field.py``;
this file checks that ``Xnum`` follows ``X`` with the same index and the same slices into the forward pass.

* N-T1: with ``n_num=0``, ``_mfwd`` / ``_eval_n`` pass no extra argument (catches: a different
  forward path on datasets without numeric fields)
* N-T3: ``_valid_split`` returns numeric values row-aligned with ``X`` (catches: rows silently
  paired with the wrong I1-I13)
* N-T4: ``_eval`` keeps the chunks (``bs``) aligned (catches: errors in the last, partial chunk)
* N-T5: training batches are aligned row by row (end to end) (catches: the same, visible only after
  training)

Needs torch (``importorskip``).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")                                  # noqa: E402
pytest.importorskip("sklearn")                                        # noqa: E402

from flmnet import train as TR                                         # noqa: E402
from flmnet.config import Config                                       # noqa: E402
from flmnet.data import CSV_DATASETS, Data                               # noqa: E402

C, D, PER, NNUM = 39, 10, 11, 13
NCAT = C - NNUM


def _dataset(world, n_tr=3000, n_va=1500, seed=0):
    r"""Synthetic data without a ``te`` key (so the ``blind_test=True`` checks pass).

    On ``criteo_x1`` the first numeric column marks the row: $\texttt{Xnum}[i,0]=\texttt{X}[i,0]$.
    Any misaligned batch or chunk breaks this identity, which the checks below test.
    """
    g = torch.Generator().manual_seed(seed)
    n_num = NNUM if world == "criteo_x1" else 0
    n_cat = CSV_DATASETS[world] - n_num
    d = Data(vocab=[PER] * n_cat, C=CSV_DATASETS[world], world=world, n_num=n_num)
    for split, n in (("tr", n_tr), ("valid", n_va)):
        X = torch.randint(0, PER, (n, n_cat), generator=g, dtype=torch.int32)
        p = torch.sigmoid((X[:, 0].float() - PER / 2) * 0.3)
        d.X[split] = X
        d.y[split] = torch.bernoulli(p, generator=g).float()
        if n_num:
            N = torch.randn(n, n_num, generator=g)
            N[:, 0] = X[:, 0].float()                  # row marker
            d.Xnum[split] = N
    return d


def _cfg(world, **kw):
    return Config(blind_test=True, world=world, L=3, M=1, kappa=0.0, C=CSV_DATASETS[world], d=D,
                  eval_bs=2048, device="cpu", **kw)


# ================================================================ 1. N-T1
class _OldSigModel(torch.nn.Module):
    """A stand-in that accepts only ``forward(self, X)``; an extra ``xnum=None`` raises ``TypeError``.

    Models with this signature exist (for example simple test doubles), so passing no extra
    keyword matters.
    """

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, X):
        return (X[:, 0].float() * 0.0 + self.p, {})


def test_N_T1_mfwd_passes_no_extra_kwarg_when_there_is_no_numeric():
    m = _OldSigModel()
    xb = torch.randint(0, PER, (8, C), dtype=torch.int32)
    z, _info = TR._mfwd(m, xb)                       # default
    assert z.shape == (8,)
    z2, _ = TR._mfwd(m, xb, None)                    # explicit None: the same path
    assert torch.equal(z, z2)
    with pytest.raises(TypeError):                   # passing it must fail
        TR._mfwd(m, xb, torch.zeros(8, NNUM))


def test_N_T1_eval_n_passes_no_extra_kwarg_when_there_is_no_numeric(monkeypatch):
    r"""``_eval_n(xnum=None)`` calls the module-level ``_eval`` unchanged: several tests
    replace ``train._eval`` by a fake with the signature ``(model, X, y, bs, zt)``."""
    seen = {}

    def fake_eval(model, X, y, bs=8192, zt=None):     # deliberately without `xnum` / `out`
        seen["bs"] = bs
        return 0.5, 0.69

    monkeypatch.setattr(TR, "_eval", fake_eval)
    assert TR._eval_n(None, torch.zeros(4, C), torch.zeros(4), xnum=None, bs=77) == (0.5, 0.69)
    assert seen["bs"] == 77
    with pytest.raises(TypeError):                   # negative case
        TR._eval_n(None, torch.zeros(4, C), torch.zeros(4), xnum=torch.zeros(4, NNUM), bs=77)


# ================================================================ 2. N-T3
def test_N_T3_valid_split_aligns_numeric():
    # without numeric fields: the third item is `None`
    d0 = _dataset("frappe")
    Xe0, ye0, Ne0 = TR._valid_split(d0, "cpu")
    assert Ne0 is None and torch.equal(Xe0, d0.X["valid"].long()) and torch.equal(ye0, d0.y["valid"])

    # numeric dataset: the third item is row-aligned with `X` (row marker)
    d1 = _dataset("criteo_x1")
    Xe, _ye, Ne = TR._valid_split(d1, "cpu")
    assert Ne is not None and Ne.shape == (Xe.shape[0], NNUM)
    assert torch.equal(Ne[:, 0], Xe[:, 0].float()), "valid numeric values misaligned with X"
    # negative case: rolling the numeric pool by one row must fail the same assertion
    d1.Xnum["valid"] = torch.roll(d1.Xnum["valid"], 1, dims=0)
    Xe2, _y2, Ne2 = TR._valid_split(d1, "cpu")
    assert not torch.equal(Ne2[:, 0], Xe2[:, 0].float())


# ================================================================ 3. N-T4
class _TagCheckModel(torch.nn.Module):
    """Checks the row marker on every forward pass and records the batch sizes."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.calls, self.sizes = 0, []

    def forward(self, X, xnum=None, **kw):
        self.calls += 1
        self.sizes.append(int(X.shape[0]))
        assert xnum is not None, "no `xnum` on a dataset with numeric fields"
        assert int(xnum.shape[0]) == int(X.shape[0])
        assert torch.equal(xnum[:, 0], X[:, 0].float()), "numeric values misaligned with X in a chunk"
        return (X[:, 0].float() * 0.0 + self.p, {})


def test_N_T4_eval_chunks_numeric_in_lockstep_with_X():
    d = _dataset("criteo_x1", n_va=1500)
    X, y, N = d.X["valid"], d.y["valid"], d.Xnum["valid"]
    m = _TagCheckModel()
    auc, _ll = TR._eval(m, X, y, bs=400, xnum=N)      # 1500 = 3 x 400 + 300 (last chunk partial)
    assert m.sizes == [400, 400, 400, 300]
    assert 0.0 <= auc <= 1.0
    # negative case: shifting the numeric values by one row must fail inside the model
    with pytest.raises(AssertionError):
        TR._eval(_TagCheckModel(), X, y, bs=400, xnum=torch.roll(N, 1, dims=0))


# ================================================================ 4. N-T5 (end to end)
@pytest.mark.slow
def test_N_T5_training_loop_takes_numeric_with_the_same_idx(monkeypatch):
    r"""Wrap ``train._mfwd``: every forward pass in training batches and evaluation chunks must
    satisfy the row marker. Without numeric fields ``xnum`` is always ``None`` (N-T1)."""
    real = TR._mfwd
    seen = {"num": 0, "none": 0}

    def checked(model, xb, xnum=None, **kw):
        if xnum is None:
            seen["none"] += 1
        else:
            seen["num"] += 1
            assert int(xnum.shape[0]) == int(xb.shape[0])
            assert int(xnum.shape[1]) == NNUM
            assert torch.equal(xnum[:, 0], xb[:, 0].float()), "numeric values misaligned with X in a batch"
        return real(model, xb, xnum, **kw)

    monkeypatch.setattr(TR, "_mfwd", checked)

    out = TR.retrain(_dataset("criteo_x1"), _cfg("criteo_x1"), train_seed=110000,
                     verbose=False, over={"max_epochs": 2, "bs": 512}, gate_rows=512)
    assert seen["num"] > 0 and seen["none"] == 0, \
        f"forward pass with `xnum is None` on a dataset with numeric fields: {seen}"
    assert 0.0 < out["best_valid_auc"] < 1.0
    assert all(out["gates"].values()), [k for k, v in out["gates"].items() if not v]

    # without numeric fields: the numeric branch is never used
    seen["num"] = seen["none"] = 0
    TR.retrain(_dataset("frappe"), _cfg("frappe"), train_seed=110000,
               verbose=False, over={"max_epochs": 1, "bs": 512}, gate_rows=512)
    assert seen["num"] == 0 and seen["none"] > 0, f"numeric branch used on `frappe`: {seen}"
