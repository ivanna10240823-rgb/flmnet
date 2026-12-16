r"""Early stopping under budget (``budget_patience``) and the ``linear`` schedule shape.

Semantics:

* ``budget_patience=P>0``: under budget, stop after P consecutive evaluations without improvement
  (using ``bad_stop`` / ``min_delta``; EMA runs use the EMA score), with ``stop_reason="budget_es"``
  and ``converged=True``. The learning rate still follows the full ``sched_epochs`` budget, so
  ``hist`` before the stop equals the run without early stopping. ``P=0`` (default) changes nothing.
* ``sched_shape="linear"``: $p$ as for cosine, $\eta=\eta_{\min}+(\eta_0-\eta_{\min})(1-\min(1,p))$.

* ES-G1: ``budget_patience != 0`` fails under fuxictr and the default keys are unchanged; negative
  values fail under budget
* ES-G2: tags without the two keys are unchanged; with them they carry ``es<P>`` / ``lin<E>``;
  ``over:`` parses int / str
* ES-G3: end points of the ``linear`` closed form (torch)
* ES-G4: on a small dataset the run stops exactly after P misses and ``hist`` before the stop equals
  the run without early stopping (torch, scikit-learn)

ES-G1 / G2 need no torch; G3 / G4 are skipped per function (``skipif``).
"""
import sys
from pathlib import Path

import pytest

from flmnet import protocol as P

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from test_sched import V3_LINE, HEAD_RECIPE, _tag   # noqa: E402


# ======================================================= ES-G1: recipe checks
@pytest.mark.parametrize("kw", [{"budget_patience": 2}, {"budget_patience": -1},
                                {"sched_shape": "linear"}])
def test_es_g1_new_keys_under_fuxictr_turn_red(kw):
    with pytest.raises(ValueError, match="fuxictr"):
        P.recipe(**kw)


def test_es_g1_default_recipe_key_set_unchanged():
    assert "budget_patience" in P.SCHED_KEYS and P.RETRAIN["budget_patience"] == 0
    R = P.recipe()
    assert R == HEAD_RECIPE and "budget_patience" not in R
    assert P.recipe(budget_patience=0) == R, "an explicit default 0 changes nothing"


def test_es_g1_budget_value_gates():
    with pytest.raises(ValueError, match="budget_patience"):
        P.recipe(stop_rule="budget", sched_epochs=10, budget_patience=-1)
    R = P.recipe(stop_rule="budget", sched_epochs=60, budget_patience=2, sched_shape="linear")
    assert R["budget_patience"] == 2 and R["sched_shape"] == "linear"
    assert P.recipe(stop_rule="budget", sched_epochs=10)["budget_patience"] == 0
    assert "linear" in P.SCHED_SHAPES and "cosine" in P.SCHED_SHAPES


# ======================================================= ES-G2: parsing and tags
BUDGET = " over:stop_rule=budget over:sched_epochs=60"


def test_es_g2_tag_tokens():
    base = _tag(V3_LINE + BUDGET)
    assert "-sch=cos60-" in base or base.endswith("-sch=cos60") or "-sch=cos60_" in base, base
    es = _tag(V3_LINE + BUDGET + " over:budget_patience=2")
    assert "-sch=cos60es2" in es, es
    lin = _tag(V3_LINE + " over:stop_rule=budget over:sched_epochs=40 over:sched_shape=linear")
    assert "-sch=lin40" in lin and "-sch=cos" not in lin, lin
    both = _tag(V3_LINE + " over:stop_rule=budget over:sched_epochs=40 over:sched_plateau=8 "
                          "over:sched_shape=linear over:budget_patience=3")
    assert "-sch=lin40p8es3" in both, both
    assert len({base, es, lin, both}) == 4


def test_es_g2_old_budget_lines_keep_their_tag():
    r"""Budget lines without ``budget_patience`` / ``sched_shape`` keep their tags."""
    t = _tag(V3_LINE + " eval_ema=0.9998 over:stop_rule=budget over:sched_epochs=24 "
                       "over:sched_plateau=0 over:lr_min=1e-5")
    assert "-sch=cos24_" in t or t.endswith("-sch=cos24") or "-sch=cos24-" in t, t
    assert "es" not in t.split("-sch=")[1].split("_")[0]
    assert "budget_patience" not in t and "sched_shape" not in t


def test_es_g2_over_parses_with_types():
    import launch as sv
    p = sv.parse_line(V3_LINE + BUDGET + " over:budget_patience=2 over:sched_shape=linear")
    over = p.over
    assert over["budget_patience"] == 2 and isinstance(over["budget_patience"], int)
    assert over["sched_shape"] == "linear" and isinstance(over["sched_shape"], str)
    R = P.recipe(**dict(over))
    assert R["budget_patience"] == 2 and R["sched_shape"] == "linear"


# ==================================================================== tests that need torch
try:
    import torch
    _HAS_TORCH = True
except Exception:                                                     # pragma: no cover
    torch = None
    _HAS_TORCH = False
try:
    import sklearn                                                    # noqa: F401
    _HAS_SK = True
except Exception:                                                     # pragma: no cover
    _HAS_SK = False

needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="needs torch")
needs_dataset = pytest.mark.skipif(not (_HAS_TORCH and _HAS_SK),
                                 reason="needs torch and scikit-learn")

if _HAS_TORCH:
    from flmnet.train import _budget_lr, retrain                       # noqa: E402
if _HAS_TORCH and _HAS_SK:
    from test_train_smoke import _dataset                               # noqa: E402
    from test_sched import _cfg_run, _closed_form, SEED               # noqa: E402


# ======================================================= ES-G3: linear closed form
@needs_torch
def test_es_g3_linear_closed_form_and_endpoints():
    lr0, lr_min = 1e-3, 1e-5
    T, T0 = 40 * 100, 8 * 100
    for t in range(0, T0 + 1):
        assert _budget_lr(t, T, T0, lr0, lr_min, "linear") == lr0 or t > T0
    assert _budget_lr(0, T, 0, lr0, lr_min, "linear") == lr0
    assert _budget_lr(T, T, T0, lr0, lr_min, "linear") == lr_min
    assert _budget_lr(T + 50, T, T0, lr0, lr_min, "linear") == lr_min
    mid = T0 + (T - T0) // 2
    assert _budget_lr(mid, T, T0, lr0, lr_min, "linear") == pytest.approx(
        lr_min + (lr0 - lr_min) * 0.5, rel=0, abs=1e-18)
    for t in range(0, T, 37):
        p = 0.0 if t < T0 else (t - T0) / max(1, T - T0)
        assert _budget_lr(t, T, T0, lr0, lr_min, "linear") == lr_min + (lr0 - lr_min) * (1.0 - min(1.0, p))
    # the cosine default is unchanged
    for t in range(0, T, 53):
        assert _budget_lr(t, T, T0, lr0, lr_min) == _budget_lr(t, T, T0, lr0, lr_min, "cosine") \
            == _closed_form(t, T, T0, lr0, lr_min)


# ======================================================= ES-G4: stopping on a small dataset
def _over(epochs, patience=0, shape="cosine", **kw):
    # `min_delta=0.5`: epoch 1 always improves (best starts at -1), every later epoch misses,
    #   so the run stops at the end of epoch 1 + P.
    return dict(stop_rule="budget", sched_epochs=epochs, sched_plateau=0, lr_min=1e-5,
                bs=512, min_delta=0.5, budget_patience=patience, sched_shape=shape, **kw)


def _same_hist(ha, hb):
    assert len(ha) == len(hb)
    for ra, rb in zip(ha, hb):
        assert set(ra) == set(rb)
        for k in ra:
            assert ra[k] == rb[k], f"{k}: {ra[k]!r} ≠ {rb[k]!r}"


@needs_dataset
@pytest.mark.slow
@pytest.mark.parametrize("shape,P_,ema", [("cosine", 2, 0.0), ("linear", 1, 0.0),
                                          ("cosine", 1, 0.9)])
def test_es_g4_stops_after_patience_and_prefix_is_bitwise(tmp_path, shape, P_, ema):
    torch.set_num_threads(1)
    E = 6
    kw = {"eval_ema": ema} if ema else {}
    a = retrain(_dataset(), _cfg_run(tmp_path / "a", **kw), train_seed=SEED, verbose=False,
                over=_over(E, 0, shape), gate_rows=512, parity=False)
    b = retrain(_dataset(), _cfg_run(tmp_path / "b", **kw), train_seed=SEED, verbose=(P_ == 1),
                over=_over(E, P_, shape), gate_rows=512, parity=False)
    # without early stopping: the full budget
    assert a["stop_reason"] == "budget" and a["converged"] is True
    assert len(a["hist"]) == 1 + E and "budget_patience" not in a["sched"]
    # with early stopping: stops at the end of epoch 1 + P
    assert b["stop_reason"] == "budget_es" and b["converged"] is True
    assert b["sched"]["stop_reason"] == "budget_es" and b["sched"]["budget_patience"] == P_
    k = 1 + (1 + P_)                           # step-0 record + (1 + P) epochs
    assert len(b["hist"]) == k and b["hist"][-1]["epoch"] == float(1 + P_)
    _same_hist(a["hist"][:k], b["hist"])      # identical before the stop (including lr / lr_end)
    spe = int(b["sched"]["steps_per_epoch"])
    assert b["sched"]["lr_end"] == _budget_lr((1 + P_) * spe - 1, E * spe, 0, 1e-3, 1e-5, shape)
    assert b["best_valid_auc"] == a["best_valid_auc"] and b["best_epoch"] == a["best_epoch"] == 1.0
    if ema:
        assert len(b["hist_raw"]) == 1 + P_
        assert a["hist_raw"][:1 + P_] == b["hist_raw"]
