r"""Numeric fields (``criteo_x1``): four properties, each checked to fail when broken.

The BARS ``Criteo_x1`` ``dataset_config.yaml`` declares I1-I13 as ``type: numeric``; ``frappe``
serves as the all-categorical reference. This file fixes semantics and shapes:

* values: the numeric branch equals FuxiCTR ``nn.Linear(1, d, bias=False)``, $e=v\cdot W$ (catches:
  an extra bias or a transpose silently changes the values)
* initialization: $\mathrm{std}=\sqrt{2/(1+d)}$ (``xavier_normal_`` on $(d,1)$) (catches:
  ``normal_(1e-4)`` would be three orders of magnitude too small)
* N-G1 / N-G2 / W-G2: the three shape checks fail when broken (catches: fields shifted by one
  position)
* regression: ``world="frappe"`` (n_num=0) embeds with the table only (catches: a change for one
  dataset breaking another)

Needs torch (``importorskip``).

FuxiCTR 2.3.9 sources:
``fuxictr/pytorch/layers/embeddings/feature_embedding.py`` L91 (``nn.Linear(1, d, bias=False)``),
L182 (``inp = value.float().view(-1, 1); emb = layer(inp)``);
``fuxictr/pytorch/models/rank_model.py`` L96-108 (``reset_parameters`` applies
``xavier_normal_`` to ``nn.Linear``; ``init_weights`` only touches ``nn.Embedding``).
"""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")                                  # noqa: E402
import torch.nn as nn                                                 # noqa: E402

from flmnet import data as data_mod                                    # noqa: E402
from flmnet.config import Config                                       # noqa: E402
from flmnet.tower import SingleTower                                   # noqa: E402

_C = 39                     # criteo_x1 has 39 fields
_CAT = "frappe"             # a dataset without numeric fields
_CC = 10                    # its field count
_NNUM = 13                  # I1–I13
_PER = 7                    # vocabulary size of each categorical field (small; the checks do not depend on it)
_VARIANT = "src=glob,init=author,flocal=1"


def _cfg(world, d=10, **kw):
    return Config(data="/dev/null", blind_test=True, world=world, C=data_mod.CSV_DATASETS[world], d=d,
                  L=2, M=5, kappa=0.0, variant=_VARIANT, emb_init_std=1e-4,
                  device="cpu", **kw)


def _model(world, d=10, seed=0, vocab=None, **kw):
    torch.manual_seed(seed)
    C = data_mod.CSV_DATASETS[world]
    if vocab is None:
        vocab = [_PER] * (C - data_mod.NUMERIC_HEAD.get(world, 0))
    return SingleTower(C, vocab, _cfg(world, d, **kw), torch.device("cpu"))


def _xcat(m, B=8, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, _PER, (B, m.n_cat), generator=g, dtype=torch.int32)


# ================================================================ 1. registry
def test_dataset_registry_declares_the_numeric_head():
    """``criteo_x1``: 39 fields, the first 13 numeric; 0 on all other datasets."""
    assert data_mod.CSV_DATASETS["criteo_x1"] == _C
    assert data_mod.NUMERIC_HEAD["criteo_x1"] == _NNUM
    for w in ("avazu_x1r", "kkbox", "frappe", "ml1m"):
        assert data_mod.NUMERIC_HEAD.get(w, 0) == 0


# ================================================================ 2. values match FuxiCTR
def test_numeric_branch_equals_fuxictr_linear_1_to_d():
    r"""The numeric branch equals ``nn.Linear(1, d, bias=False)``: $e_f=v_f\cdot W_f$.

    ``wnum[f]`` is copied into a real ``nn.Linear(1, d, bias=False)`` (weight $(d,1)$) and the
    FuxiCTR forward ``layer(value.view(-1, 1))`` is compared with ``allclose``.
    """
    d = 10
    m = _model("criteo_x1", d=d)
    assert m.n_num == _NNUM and m.n_cat == _C - _NNUM
    assert tuple(m.wnum.shape) == (_NNUM, d)

    B = 6
    g = torch.Generator().manual_seed(7)
    xnum = torch.randint(0, 51, (B, _NNUM), generator=g).float()      # log-bucketed integers 0-50
    E = m.embed(_xcat(m, B), xnum)
    assert tuple(E.shape) == (B, _C, d)

    for f in range(_NNUM):
        lin = nn.Linear(1, d, bias=False)
        with torch.no_grad():
            lin.weight.copy_(m.wnum[f].view(d, 1))                    # FuxiCTR weight shape
        want = lin(xnum[:, f].float().view(-1, 1))                    # = feature_embedding L182
        assert torch.allclose(E[:, f, :], want, atol=0, rtol=0)

    # no bias: a field with value 0 must embed to exactly 0
    z = m.embed(_xcat(m, B), torch.zeros(B, _NNUM))
    assert torch.equal(z[:, :_NNUM, :], torch.zeros(B, _NNUM, d))


def test_numeric_fields_come_first_in_field_order():
    r"""Field order: numeric first, then categorical (header ``I1..I13, C1..C26``)."""
    d = 10
    m = _model("criteo_x1", d=d)
    B, X = 5, _xcat(m, 5)
    xnum = torch.arange(B * _NNUM, dtype=torch.float32).reshape(B, _NNUM)
    E = m.embed(X, xnum)
    assert torch.equal(E[:, _NNUM:, :], m.emb(X.long() + m.offset))   # the last 26 come from the table
    assert torch.equal(E[:, :_NNUM, :], xnum.unsqueeze(-1) * m.wnum.unsqueeze(0))
    # wrong order: numeric fields appended at the end must differ
    bad = torch.cat([m.emb(X.long() + m.offset), xnum.unsqueeze(-1) * m.wnum.unsqueeze(0)], 1)
    assert not torch.equal(E, bad)


def test_feats_is_field_major_and_matches_embed():
    """``feats`` = ``embed`` flattened field-major."""
    d = 10
    m = _model("criteo_x1", d=d)
    B, X = 4, _xcat(m, 4)
    xnum = torch.full((B, _NNUM), 3.0)
    got = m.feats(X, xnum)
    E = m.embed(X, xnum)
    assert tuple(got.shape) == (B, _C * d)
    assert torch.equal(got, E.reshape(B, _C * d))


# ================================================================ 3. initialization std
@pytest.mark.parametrize("d", [10, 20])
def test_numeric_init_std_matches_xavier_normal_on_a_d_by_1_weight(d):
    r"""``xavier_normal_`` on $(d,1)$: fan_in=1, fan_out=$d$, so $\mathrm{std}=\sqrt{2/(1+d)}$.

    Statistical check on a large sample: the model is built 200 times and the standard
    deviation of all $200\times n_{\rm num}\times d$ values is compared with the value that
    ``nn.init.xavier_normal_`` itself gives on $(d,1)$.
    """
    want = math.sqrt(2.0 / (1.0 + d))
    # reference: `nn.init.xavier_normal_` itself on $(d,1)$, not the formula above
    torch.manual_seed(4242)
    ref = torch.cat([nn.init.xavier_normal_(torch.empty(d, 1)).reshape(-1)
                     for _ in range(400)])
    assert abs(float(ref.std()) - want) / want < 0.05

    ws = [_model("criteo_x1", d=d, seed=s).wnum.detach().reshape(-1) for s in range(200)]
    w = torch.cat(ws)
    assert int(w.numel()) == 200 * _NNUM * d
    got = float(w.std())
    assert abs(got - want) / want < 0.05, f"std={got:.4f}, expected about {want:.4f}"
    assert abs(float(w.mean())) < 0.05 * want
    # three orders of magnitude from the `nn.Embedding` init (`emb_init_std=1e-4`)
    assert got > 100 * 1e-4


# ================================================================ 4. shape checks
def test_gate_ng1_vocab_plus_numeric_must_equal_C():
    """N-G1: ``len(vocab) + NUMERIC_HEAD[world] == C``."""
    m = _model("criteo_x1")
    assert m.assert_field_split() is True
    with pytest.raises(ValueError, match="vocabularies"):
        _model("criteo_x1", vocab=[_PER] * (_C - _NNUM + 1))        # one vocabulary too many
    with pytest.raises(ValueError, match="vocabularies"):
        _model("criteo_x1", vocab=[_PER] * (_C - _NNUM - 1))        # one too few
    with pytest.raises(ValueError, match="vocabularies"):
        _model(_CAT, vocab=[_PER] * (_C - _NNUM))                     # frappe given the vocabularies of criteo_x1


def test_gate_ng2_wnum_shape_comes_from_the_dataset_registry():
    """N-G2: the shape of ``wnum`` is recomputed from ``data.NUMERIC_HEAD``, not from ``self.n_num``."""
    d = 10
    m = _model("criteo_x1", d=d)
    assert m.assert_numeric_shape() is True
    m.wnum = nn.Parameter(torch.empty(_NNUM + 1, d))                  # one extra field
    with pytest.raises(ValueError, match="wnum"):
        m.assert_numeric_shape()
    m.wnum = nn.Parameter(torch.empty(_NNUM, d + 1))                  # wider
    with pytest.raises(ValueError, match="wnum"):
        m.assert_numeric_shape()
    # the check ignores `self.n_num` and uses the dataset name
    m.wnum = nn.Parameter(torch.empty(_NNUM, d))
    m.n_num = 999
    assert m.assert_numeric_shape() is True
    # a `wnum` on a dataset without numeric fields fails too
    m0 = _model(_CAT, d=d)
    assert m0.wnum is None and m0.assert_numeric_shape() is True
    m0.wnum = nn.Parameter(torch.empty(1, d))
    with pytest.raises(ValueError, match="wnum"):
        m0.assert_numeric_shape()


def test_gate_wg2_emb_table_covers_only_the_categorical_fields():
    """W-G2: ``vocab`` covers only the categorical fields and the table-width check still fails."""
    d = 10
    m = _model("criteo_x1", d=d)
    assert tuple(m.emb.weight.shape) == (_PER * (_C - _NNUM), d)
    assert m.assert_emb_shape() is True
    assert tuple(m.offset.shape) == (_C - _NNUM,)                     # offsets for categorical fields only
    m.emb = nn.Embedding(_PER * (_C - _NNUM), d + 1)
    with pytest.raises(AssertionError, match="embedding table"):
        m.assert_emb_shape()


def test_missing_or_surplus_xnum_turns_red():
    """Numeric fields without ``xnum`` (or ``xnum`` on a dataset without them) fail."""
    m = _model("criteo_x1")
    with pytest.raises(ValueError, match="no xnum was passed"):
        m.embed(_xcat(m))
    with pytest.raises(ValueError, match="xnum has shape"):
        m.embed(_xcat(m, 4), torch.zeros(4, _NNUM - 1))
    with pytest.raises(ValueError, match="batch size"):
        m.embed(_xcat(m, 4), torch.zeros(5, _NNUM))
    m0 = _model(_CAT)
    with pytest.raises(ValueError, match="has no numeric fields"):
        m0.embed(_xcat(m0, 4), torch.zeros(4, 1))


# ================================================================ 5. regression: categorical datasets
def test_regression_categorical_dataset_is_bitwise_unchanged():
    r"""``world="frappe"`` (n_num=0) embeds with the table only.

    Reference expression:

        V = self.emb(X.long() + self.offset)
        return V.reshape(V.shape[0], self.C * self.d)

    compared with ``torch.equal`` (exact, not ``allclose``).
    """
    d = 10
    m = _model(_CAT, d=d)
    assert m.n_num == 0 and m.n_cat == _CC and m.wnum is None
    assert tuple(m.offset.shape) == (_CC,)
    assert tuple(m.emb.weight.shape) == (_PER * _CC, d)

    g = torch.Generator().manual_seed(11)
    X = torch.randint(0, _PER, (16, _CC), generator=g, dtype=torch.int32)
    ref_V = m.emb(X.long() + m.offset)
    ref = ref_V.reshape(ref_V.shape[0], m.C * m.d)

    assert torch.equal(m.embed(X), m.emb(X.long() + m.offset))        # no numeric fields
    assert torch.equal(m.feats(X), ref)
    assert m.embed(X).shape[1] == _CC                                 # same number of fields

    # no numeric parameters
    assert "wnum" not in dict(m.named_parameters())
    assert m.n_params() == sum(p.numel() for p in m.parameters())


def test_regression_categorical_forward_unchanged_and_deterministic():
    """The forward pass on ``frappe`` is unaffected: two builds with the same seed give the same z."""
    g = torch.Generator().manual_seed(3)
    X = torch.randint(0, _PER, (12, _CC), generator=g, dtype=torch.int32)
    z1, i1 = _model(_CAT, seed=5).eval()(X)
    z2, i2 = _model(_CAT, seed=5).eval()(X)
    assert torch.equal(z1, z2)
    assert i1.keys() == i2.keys()
    # `xnum=None` is the default, so positional callers are unaffected
    z3, _ = _model(_CAT, seed=5).eval()(X, False, None)
    assert torch.equal(z1, z3)


# ================================================================ 6. CSV -> Xnum
def _write_dataset(tmp, n_num, n_cat, rows):
    """A small CSV: header = n_num numeric + n_cat categorical columns + label."""
    head = ([f"I{i + 1}" for i in range(n_num)] + [f"C{i + 1}" for i in range(n_cat)])
    for split, n in rows.items():
        with open(os.path.join(tmp, f"{split}.csv"), "w") as f:
            f.write(",".join(head + ["label"]) + "\n")
            for r in range(n):
                num = [str((r * 3 + j) % 51) for j in range(n_num)]       # log-bucketed integers 0-50
                cat = [str((r + j) % 3) for j in range(n_cat)]
                f.write(",".join(num + cat + [str(r % 2)]) + "\n")
    return head


def test_build_csv_dataset_splits_the_numeric_head(tmp_path, monkeypatch):
    """The first ``n_num`` columns bypass ``_fit_maps`` and go to ``Xnum`` as float32; ``vocab``
    covers the categorical fields."""
    pytest.importorskip("pyarrow")
    tmp = str(tmp_path)
    n_num, n_cat = 2, 3
    _write_dataset(tmp, n_num, n_cat, {"train": 12, "valid": 6, "test": 5})
    monkeypatch.setitem(data_mod.CSV_DATASETS, "tiny", n_num + n_cat)
    monkeypatch.setitem(data_mod.NUMERIC_HEAD, "tiny", n_num)
    cfg = Config(world="tiny", data=tmp, C=n_num + n_cat, min_count=1, device="cpu")
    d = data_mod.build(cfg, "cpu")

    assert d.C == n_num + n_cat and d.n_num == n_num
    assert len(d.vocab) == n_cat                     # vocabularies for categorical fields only
    for s in ("tr", "valid", "te"):
        assert tuple(d.X[s].shape) == (d.X[s].shape[0], n_cat)
        assert tuple(d.Xnum[s].shape) == (d.X[s].shape[0], n_num)
        assert d.Xnum[s].dtype == torch.float32
    # values are not mapped: numeric column j of training row r is (3r + j) % 51
    want = torch.tensor([[float((r * 3 + j) % 51) for j in range(n_num)] for r in range(12)])
    assert torch.equal(d.Xnum["tr"], want)
    assert d.Xnum["valid"].device.type == "cpu"      # same placement as X["valid"]
    assert d.X["valid"].device.type == "cpu"


def test_build_csv_dataset_leaves_old_datasets_alone(tmp_path, monkeypatch):
    """Datasets without numeric fields: ``Xnum`` is an empty dict and ``vocab`` has C entries."""
    pytest.importorskip("pyarrow")
    tmp = str(tmp_path)
    _write_dataset(tmp, 0, 4, {"train": 10, "valid": 5, "test": 4})
    monkeypatch.setitem(data_mod.CSV_DATASETS, "tiny0", 4)
    cfg = Config(world="tiny0", data=tmp, C=4, min_count=1, device="cpu")
    d = data_mod.build(cfg, "cpu")
    assert d.n_num == 0 and d.Xnum == {}
    assert len(d.vocab) == 4 and tuple(d.X["tr"].shape) == (10, 4)
    assert d.X["tr"].dtype == torch.int32


# ================================================================ 7. initial scale q0
#
# `train._q0_from_recipe` must account for the numeric branch: treating all 39 fields of
# `criteo_x1` as embeddings would give $q_0=d\sigma_{\rm emb}^2=10^{-7}$, while the measured
# std(x0) is 0.0628, a factor of 199 that the band `STD_Z_BAND=10` cannot absorb.
_EX2 = 0.0639695            # `data.NUMERIC_EX2["criteo_x1"]`: mean of x^2 over all 429,043,238 training cells


def _q0_by_hand(n_num, C, d, ex2, sig):
    r"""Reference: $q_0=\frac{n_{\rm num}d\,\mathbb E[x^2]\mathrm{Var}(w)+(C-n_{\rm num})d\sigma^2}{C}$."""
    var_w = 2.0 / (1.0 + d)
    return (n_num * d * ex2 * var_w + (C - n_num) * d * sig ** 2) / C


def test_dataset_registry_declares_the_numeric_second_moment():
    r"""``NUMERIC_EX2`` is a dataset constant (like C in ``CSV_DATASETS`` and ``NUMERIC_HEAD``).

    """
    assert data_mod.NUMERIC_EX2["criteo_x1"] == _EX2
    assert "criteo_bars" not in data_mod.NUMERIC_EX2
    # no other dataset is listed
    for w in ("avazu_x1r", "kkbox", "frappe", "ml1m"):
        assert w not in data_mod.NUMERIC_EX2


@pytest.mark.parametrize("d", [10, 20])
def test_q0_from_recipe_matches_the_hand_computed_numeric_formula(d):
    r"""``_q0_from_recipe`` on ``criteo_x1`` equals the formula above."""
    from flmnet.train import _q0_from_recipe
    from flmnet.tower import factory_q0

    m = _model("criteo_x1", d=d)
    R = {"emb_init_std": 1e-4}
    want = _q0_by_hand(_NNUM, _C, d, _EX2, 1e-4)
    assert _q0_from_recipe(m, R) == pytest.approx(want, rel=1e-12)
    assert factory_q0("criteo_x1", _C, d, 1e-4) == pytest.approx(want, rel=1e-12)
    # the numeric branch dominates: the table branch is of order $10^{-7}$
    assert want > 1e5 * (d * 1e-4 ** 2)


def test_q0_gives_a_std_x0_center_that_matches_the_real_dataset():
    r"""$\mathrm{std}(x_0)=\sqrt{q_0/d}$ lies within 5% of the measured 0.0628.

    The categorical-only formula gives $3.16\times10^{-4}$ (a factor of 199); this one 0.0623.
    """
    from flmnet.train import _q0_from_recipe
    m = _model("criteo_x1", d=10)
    q0 = _q0_from_recipe(m, {"emb_init_std": 1e-4})
    std_x0 = math.sqrt(q0 / 10.0)
    assert abs(std_x0 - 0.0628) / 0.0628 < 0.05, f"computed {std_x0:.6f}, measured 0.0628"
    # the categorical-only formula: $\sqrt{d\sigma^2/d}=\sigma=10^{-4}$, 628 times too small
    assert 0.0628 / math.sqrt(10 * 1e-4 ** 2 / 10.0) > 100


def test_q0_refuses_a_numeric_dataset_that_never_registered_its_second_moment(monkeypatch):
    r"""A dataset in ``NUMERIC_HEAD`` without ``NUMERIC_EX2`` raises ``AssertionError``.

    It must not fall back to the categorical-only formula, and the message must name
    ``NUMERIC_EX2``.
    """
    from flmnet.tower import factory_q0
    monkeypatch.setitem(data_mod.CSV_DATASETS, "nx", _C)
    monkeypatch.setitem(data_mod.NUMERIC_HEAD, "nx", _NNUM)
    assert "nx" not in data_mod.NUMERIC_EX2
    with pytest.raises(AssertionError, match="NUMERIC_EX2"):
        factory_q0("nx", _C, 10, 1e-4)


def test_q0_old_datasets_are_bitwise_unchanged():
    r"""Datasets with $n_{\rm num}=0$ return exactly ``d * emb_init_std ** 2``."""
    from flmnet.train import _q0_from_recipe
    from flmnet.tower import factory_q0
    for d in (10, 20):
        for sig in (1e-4, 3e-3):
            assert factory_q0("frappe", 10, d, sig) == float(d) * float(sig) ** 2
            assert factory_q0("avazu_x1r", 22, d, sig) == float(d) * float(sig) ** 2
            assert factory_q0("unregistered", 7, d, sig) == float(d) * float(sig) ** 2
    m = _model(_CAT, d=10)
    assert _q0_from_recipe(m, {"emb_init_std": 1e-4}) == 10.0 * 1e-4 ** 2


def test_q0_rejects_a_field_count_that_differs_from_the_registry():
    """The dataset registry is the source of C: a wrong C is rejected."""
    from flmnet.tower import factory_q0
    with pytest.raises(AssertionError, match="CSV_DATASETS"):
        factory_q0("criteo_x1", 38, 10, 1e-4)
