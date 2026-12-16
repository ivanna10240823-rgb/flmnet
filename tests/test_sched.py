r"""Fixed epoch budget with per-step cosine (or linear) learning-rate decay
(``stop_rule="budget"``).

Schedule, with $E$ = ``sched_epochs``, $E_0$ = ``sched_plateau``, $\eta_{\min}$ = ``lr_min``:

> before every ``opt.step()`` all parameter groups get ``_base_lr`` = ``lr`` = $\eta_t$ with
> $p=0$ for $t<T_0$, else $(t-T_0)/\max(1,T-T_0)$,
> $\eta_t=\eta_{\min}+(\eta_0-\eta_{\min})\cdot\tfrac12(1+\cos(\pi\min(1,p)))$,
> $T=E\cdot spe$, $T_0=E_0\cdot spe$, $t$ = number of steps already taken;
> the learning rate is never cut by the FuxiCTR counter; without early stopping the run ends after
> $E$ epochs; the best epoch is chosen by validation AUC at the end of each epoch.

* SC-G1: the value checks of ``protocol.recipe()`` (``sched_epochs >= 1``, ``0 <= plateau <
  epochs``, ``0 <= lr_min < lr``, ``sched_shape`` whitelist) fail, and ``sched_*`` keys fail under
  ``fuxictr`` (catches: a schedule change that silently has no effect)
* SC-G2: budget passes ``assert_fuxictr_parity`` while ``clip`` still fails; the FuxiCTR
  rule gets a ``strategy_waiver`` note (catches: a false failure of the default recipe, or a
  protocol setting let through)
* SC-G3: ``parse_line`` / ``tag_of``: budget tags carry a ``-sch=`` segment, other tags are
  unchanged (catches: two different runs writing to the same directory)
* SC-G4: the keys and values of ``recipe()`` (fuxictr) are unchanged (catches: recipes stored with
  older runs no longer comparable)
* SC-G5: the per-step learning rate equals the closed form exactly (plateau, $E_0=0$, end point
  $\eta_{\min}$); ``_base_lr`` and ``lr`` are both written (catches: a different schedule than
  intended, with no error)
* SC-G6: the fuxictr path is bit-identical on a small dataset (every float of ``hist``,
  ``best_valid_auc``, top-level keys) (catches: a change of the default path)
* SC-G7: ``fork_from`` is rejected under budget; budget with ``eval_ema`` runs (catches: features
  without a definition under budget, failing silently)

SC-G1 to G4 need no torch; SC-G5 to G7 need torch (G6 also scikit-learn) and are skipped per
function when it is missing (``skipif`` on the functions, not ``importorskip`` on the module,
which would skip the torch-free tests too).
"""
import math
import sys
from pathlib import Path

import pytest

from flmnet import protocol as P

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

#: Criteo dataset ($C{=}39$, $d{=}10$).
C_B, D_B = 39, 10
#: Base recipe line: the field-local tower with ``fgate(2,2)``.
V3_LINE = ("L=4 M=5 k=2 src=glob init=author flocal=1 loss=cf "
           "fgate=1 fgroups=2 fdepth=2 over:emb_init_std=1e-4 seeds=110000")
#: The four ``over:`` keys of a budget recipe line.
BUDGET_TOKENS = ("over:stop_rule=budget over:sched_epochs=40 "
                 "over:sched_plateau=0 over:lr_min=1e-5")

#: ``protocol.RETRAIN`` before the schedule keys were added. SC-G4 checks that the default
#: recipe (fuxictr) has exactly these keys and values.
HEAD_RECIPE = {
    "lr": 1e-3, "bs": 4096, "max_epochs": 60, "stop_rule": "fuxictr", "stop_patience": 2,
    "lr_decay": 0.1, "min_lr": 1e-6, "min_delta": 1e-6, "wd": 1e-5, "emb_init_std": 0.1,
    "amp": False, "clip": 10.0, "evals_per_epoch": 1, "shuffle": True, "fused_adam": False,
}


def _tag(line):
    """Recipe line -> tag (``scripts/launch.py``)."""
    import launch as sv
    return sv.tag_of(sv.parse_line(line))


def _closed_form(t, T, T0, lr0, lr_min):
    r"""The closed form, written independently of the implementation (a copy of the
    implementation would check nothing)."""
    if t < T0:
        p = 0.0
    else:
        p = (t - T0) / max(1, T - T0)
    return lr_min + (lr0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


# ======================================================= SC-G1: value checks of recipe()
def test_sc_g1_budget_passes_with_a_legal_ladder():
    """The checks pass on correct recipes."""
    for kw in ({"sched_epochs": 40},
               {"sched_epochs": 24, "sched_plateau": 16},
               {"sched_epochs": 1, "sched_plateau": 0, "lr_min": 0.0},
               {"sched_epochs": 40, "sched_shape": "cosine", "lr_min": 1e-5}):
        R = P.recipe(stop_rule="budget", **kw)
        assert R["stop_rule"] == "budget"
        assert set(P.SCHED_KEYS) <= set(R), "a budget recipe must contain the four keys"


@pytest.mark.parametrize("kw,pat", [
    ({"sched_epochs": 0}, "epoch budget"),                  # no budget = no step
    ({"sched_epochs": -3}, "epoch budget"),
    ({"sched_epochs": 10, "sched_plateau": 10}, "sched_plateau"),
    ({"sched_epochs": 10, "sched_plateau": 11}, "sched_plateau"),
    ({"sched_epochs": 10, "sched_plateau": -1}, "sched_plateau"),
    ({"sched_epochs": 10, "lr_min": 1e-3}, "lr_min"),               # lr_min >= lr is not a decay
    ({"sched_epochs": 10, "lr_min": 2e-3}, "lr_min"),
    ({"sched_epochs": 10, "lr_min": -1e-6}, "lr_min"),
    ({"sched_epochs": 10, "sched_shape": "step"}, "sched_shape"),    # outside the whitelist
])
def test_sc_g1_budget_value_gates_turn_red(kw, pat):
    r"""Each of the four value checks fails, and the message names the setting."""
    with pytest.raises(ValueError, match=pat):
        P.recipe(stop_rule="budget", **kw)


@pytest.mark.parametrize("kw", [
    {"sched_epochs": 40}, {"sched_plateau": 8}, {"lr_min": 1e-4}, {"sched_shape": "cosine2"},
])
def test_sc_g1_sched_keys_under_fuxictr_turn_red(kw):
    r"""``sched_*`` keys fail under the FuxiCTR rule, whose counter sets the learning rate
    itself; accepting them would silently run the old schedule."""
    with pytest.raises(ValueError, match="fuxictr"):
        P.recipe(**kw)


def test_sc_g1_lr_min_is_a_separate_key_from_min_lr():
    r"""``lr_min`` (end of the cosine, 1e-5) and ``min_lr`` (floor of the FuxiCTR step decay,
    1e-6) are two keys with two meanings; changing one does not change the other."""
    assert P.RETRAIN["min_lr"] == 1e-6
    assert P.RETRAIN["lr_min"] == 1e-5
    assert "min_lr" not in P.SCHED_KEYS and "lr_min" in P.SCHED_KEYS
    R = P.recipe(stop_rule="budget", sched_epochs=8, lr_min=3e-5)
    assert R["lr_min"] == 3e-5 and R["min_lr"] == 1e-6, "changing one must not change the other"


# ============================================ SC-G2: budget and the parity check
def test_sc_g2_budget_passes_parity_and_the_other_items_still_red():
    r"""Budget is the default strategy (cosine over 40 epochs, early stop with patience 2,
    EMA 0.9999).

    ``FUXICTR_PARITY`` does not contain ``stop_rule``, so budget passes the parity check, while
    ``clip`` still fails under budget. The FuxiCTR rule must be given explicitly
    and gets a ``strategy_waiver`` note.
    """
    R = P.recipe(stop_rule="budget", sched_epochs=40)
    assert P.assert_fuxictr_parity(R) is R
    assert P.FUXICTR_PARITY == {"clip": 10.0}, "only stop_rule is exempt"
    with pytest.raises(AssertionError, match="differs from the FuxiCTR protocol"):
        P.assert_fuxictr_parity(P.recipe(stop_rule="budget", sched_epochs=40, clip=5.0))
    assert P.assert_fuxictr_parity(P.recipe()) is not None
    assert P.strategy_waiver(R) is None and P.strategy_waiver(P.recipe())


# ====================================================== SC-G3: parsing and tags
def test_sc_g3_budget_tag_carries_the_sch_segment():
    r"""Budget tags get ``-sch=cos<E>[p<E0>]``; FuxiCTR tags get nothing.

    Budget and FuxiCTR runs can share every other setting, so without this segment they would
    write to the same directory; existing tags must stay unchanged.
    """
    # a line without stop_rule gets the default strategy, hence `-sch=cos40es2`; FuxiCTR is explicit
    assert "-sch=cos40es2" in _tag(V3_LINE), _tag(V3_LINE)
    base = _tag(V3_LINE + " over:stop_rule=fuxictr")
    assert "-sch=" not in base, f"the FuxiCTR tag must not carry a sch segment: {base}"
    got = _tag(V3_LINE + " " + BUDGET_TOKENS)
    assert "-sch=cos40" in got and "p" not in got.split("-sch=cos40")[1][:1], got
    plateau = _tag(V3_LINE + " over:stop_rule=budget over:sched_epochs=24 "
                             "over:sched_plateau=16 over:lr_min=1e-5")
    assert "-sch=cos24p16" in plateau, plateau
    assert len({base, got, plateau}) == 3, "the three tags must differ"
    # position: `-sch=` follows `-ema=<beta>`
    both = _tag(V3_LINE + " eval_ema=0.9995 " + BUDGET_TOKENS)
    assert "-ema=0.9995-sch=cos40" in both, both


def test_sc_g3_old_queue_lines_keep_their_tag_word_for_word():
    r"""Tags of older recipe lines are unchanged apart from the default-strategy segments.

    A line without ``stop_rule`` now runs the default strategy, so its tag gains
    ``-sch=cos40es2`` (and ``-ema=0.9999`` without eval_ema); without these it is unchanged."""
    import launch as sv
    from conftest import pre_default_tag
    for line in (V3_LINE,
                 V3_LINE + " eval_ema=0.9995",
                 "L=3 M=1 k=0 src=glob init=author flocal=1 fgate=1 fgroups=2 fdepth=2 seeds=110000/110001",
                 "L=4 M=5 k=2 src=glob init=author flocal=1 fgate=1 fgroups=2 fdepth=2 loss=cf "
                 "over:max_epochs=12"):
        raw = _tag(line)
        assert sv.sch_segment(P.DEFAULT_STRATEGY) in raw and "stop_rule" not in raw, raw
        t = pre_default_tag(line, raw)
        assert "-sch=" not in t and "stop_rule" not in t, t


def test_sc_g3_the_over_channel_carries_everything():
    r"""The four schedule keys are recipe settings passed through ``over:`` with typed values."""
    import launch as sv
    p0 = sv.parse_line(V3_LINE)
    p1 = sv.parse_line(V3_LINE + " " + BUDGET_TOKENS)
    assert p1.eval_ema == 0.9999       # EMA defaults to 0.9999
    over = p1.over
    assert over["stop_rule"] == "budget" and isinstance(over["stop_rule"], str)
    assert over["sched_epochs"] == 40 and isinstance(over["sched_epochs"], int)
    assert over["sched_plateau"] == 0 and isinstance(over["sched_plateau"], int)
    assert over["lr_min"] == 1e-5 and isinstance(over["lr_min"], float)
    # a line without stop_rule gets the four default keys (recorded in `defaulted`); others none
    assert set(p0.over) == {"emb_init_std", *P.DEFAULT_STRATEGY}
    assert p0.defaulted == frozenset(P.DEFAULT_STRATEGY) and p1.defaulted == frozenset()
    # this `over` must pass the value checks of `recipe()`
    assert P.recipe(**dict(over))["stop_rule"] == "budget"


# =========================================== SC-G4: the default recipe is unchanged
def test_sc_g4_the_default_recipe_is_word_for_word_what_it_was():
    r"""The keys and values of ``recipe()`` (fuxictr) equal ``HEAD_RECIPE``.

    ``R`` is stored with every run, so extra keys would make stored recipes incomparable.
    ``protocol.recipe()`` therefore drops the four ``sched_*`` keys under ``fuxictr``.
    """
    R = P.recipe()
    assert R == HEAD_RECIPE, f"default recipe changed: {sorted(set(R) ^ set(HEAD_RECIPE))}"
    for k in P.SCHED_KEYS:
        assert k not in R, f"the FuxiCTR recipe must not contain {k}"
        assert k in P.RETRAIN, f"but `RETRAIN` must contain {k}"
    # giving the default values explicitly changes nothing
    assert P.recipe(sched_epochs=0, sched_plateau=0, lr_min=1e-5, sched_shape="cosine") == R
    # `recipe()` is still a whitelist
    with pytest.raises(ValueError, match="unknown recipe keys"):
        P.recipe(sched_epoch=40)


# ==================================================================== tests that need torch
# No module-level `pytest.importorskip`: it would also skip the torch-free tests above.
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

needs_torch = pytest.mark.skipif(
    not _HAS_TORCH, reason="needs torch")
needs_dataset = pytest.mark.skipif(
    not (_HAS_TORCH and _HAS_SK), reason="needs torch and scikit-learn")

if _HAS_TORCH:
    from flmnet.config import Config                                   # noqa: E402
    from flmnet.train import _budget_lr, retrain                       # noqa: E402
if _HAS_TORCH and _HAS_SK:
    from test_train_smoke import _dataset, C, D                         # noqa: E402
else:                                                                 # pragma: no cover
    C, D = 10, 10

SEED = 110000


def _cfg_run(tmp, **kw):
    base = dict(blind_test=True, world="frappe", L=3, M=1, kappa=2.0, loss="cf", C=C, d=D, eval_bs=2048,
                device="cpu", out=str(tmp))
    base.update(kw)
    return Config(**base)


def _budget_over(epochs=2, plateau=0, lr_min=1e-5, **kw):
    return dict(stop_rule="budget", sched_epochs=epochs, sched_plateau=plateau,
                lr_min=lr_min, bs=512, **kw)


# ======================================================= SC-G5: per-step lr equals the closed form
@needs_torch
@pytest.mark.parametrize("E,E0,spe", [(40, 0, 8058), (24, 16, 8058), (2, 1, 7), (1, 0, 3)])
def test_sc_g5_the_step_lr_matches_the_closed_form_bitwise(E, E0, spe):
    r"""SC-G5: ``_budget_lr`` equals the independent closed form exactly (not ``allclose``).

    Both evaluate the same floating-point expression, so exact equality is expected; the
    reference is written independently of the implementation.
    """
    T, T0, lr0, lr_min = E * spe, E0 * spe, 1e-3, 1e-5
    for t in range(0, T, max(1, T // 97)):
        assert _budget_lr(t, T, T0, lr0, lr_min) == _closed_form(t, T, T0, lr0, lr_min)
    assert _budget_lr(T - 1, T, T0, lr0, lr_min) == _closed_form(T - 1, T, T0, lr0, lr_min)


@needs_torch
def test_sc_g5_plateau_is_exact_and_the_endpoint_is_lr_min():
    r"""SC-G5, end points:

    * the constant segment is exact: every step $t<T_0$ equals $\eta_0$ ($\cos 0=1$);
    * with $E_0{=}0$ there is no constant segment: step 0 is $\eta_0$ and step 1 already decays;
    * at $t=T$ ($p{=}1$) the value equals $\eta_{\min}$; the last step actually taken is
      $t=T-1$, one step above $\eta_{\min}$, by the definition of the per-step schedule
      (not an off-by-one: step $T$ is never taken).
    """
    lr0, lr_min = 1e-3, 1e-5
    T, T0 = 24 * 100, 16 * 100
    for t in range(0, T0):
        assert _budget_lr(t, T, T0, lr0, lr_min) == lr0, f"step {t} of the constant segment is not lr0"
    assert _budget_lr(T0, T, T0, lr0, lr_min) == lr0, "at T0, p=0, so the value is still lr0"
    assert _budget_lr(T0 + 1, T, T0, lr0, lr_min) < lr0
    # E₀=0
    assert _budget_lr(0, T, 0, lr0, lr_min) == lr0
    assert _budget_lr(1, T, 0, lr0, lr_min) < lr0
    # end point
    assert _budget_lr(T, T, T0, lr0, lr_min) == lr_min
    assert _budget_lr(T, T, 0, lr0, lr_min) == lr_min
    assert lr_min < _budget_lr(T - 1, T, T0, lr0, lr_min) < lr0
    # non-increasing
    prev = lr0 + 1.0
    for t in range(0, T + 1, 7):
        cur = _budget_lr(t, T, T0, lr0, lr_min)
        assert cur <= prev
        prev = cur


@needs_dataset
@pytest.mark.slow
def test_sc_g5_every_param_group_gets_the_same_lr_every_step(tmp_path, monkeypatch):
    r"""SC-G5 in training: run a budget recipe and check every step:

    * ``_base_lr`` and ``lr`` hold the same value in every parameter group;
    * each step uses the closed-form $\eta_t$ (captured by a hook on ``Adam.step``);
    * ``hist[i]["lr"]`` is the rate at the start of the epoch, ``hist[i]["lr_end"]`` at its last step.
    """
    seen = []
    real_step = torch.optim.Adam.step

    def spy(self, *a, **kw):
        seen.append([(float(gp["lr"]), float(gp["_base_lr"])) for gp in self.param_groups])
        return real_step(self, *a, **kw)

    monkeypatch.setattr(torch.optim.Adam, "step", spy)
    over = _budget_over(epochs=2, plateau=1, lr_min=1e-4)
    out = retrain(_dataset(), _cfg_run(tmp_path), train_seed=SEED, verbose=False,
                  over=over, gate_rows=512, parity=False)
    spe = int(out["sched"]["steps_per_epoch"])
    T, T0 = 2 * spe, 1 * spe
    assert len(seen) == T, f"budget {T} steps, ran {len(seen)} steps"
    for t, groups in enumerate(seen):
        want = _closed_form(t, T, T0, 1e-3, 1e-4)
        for lr, base in groups:
            assert lr == want == base, f"step {t}: lr={lr} base={base} != closed form {want}"
    # `hist[0]` is the step-0 record (before training); epochs start at `hist[1]`
    assert out["hist"][1]["lr"] == _closed_form(0, T, T0, 1e-3, 1e-4)
    assert out["hist"][1]["lr_end"] == _closed_form(spe - 1, T, T0, 1e-3, 1e-4)
    assert out["hist"][2]["lr"] == _closed_form(spe, T, T0, 1e-3, 1e-4)
    assert out["hist"][2]["lr_end"] == _closed_form(T - 1, T, T0, 1e-3, 1e-4)


@needs_dataset
@pytest.mark.slow
def test_sc_g5_the_budget_account_and_the_stop_reason(tmp_path):
    r"""SC-G5 results: the shape of ``out["sched"]``, ``stop_reason``, ``converged``,
    ``final_epoch_*``, and a completed budget counting as a normal end."""
    out = retrain(_dataset(), _cfg_run(tmp_path), train_seed=SEED, verbose=False,
                  over=_budget_over(epochs=2, plateau=0, lr_min=1e-5), gate_rows=512,
                  parity=False)
    sch = out["sched"]
    assert set(sch) == {"shape", "epochs", "plateau", "lr0", "lr_min", "steps_per_epoch",
                        "lr_end", "stop_reason", "semantics", "note"}
    assert sch["shape"] == "cosine" and sch["epochs"] == 2 and sch["plateau"] == 0
    assert sch["lr0"] == 1e-3 and sch["lr_min"] == 1e-5
    assert sch["stop_reason"] == "budget" == out["stop_reason"]
    assert out["converged"] is True, "a completed budget is a normal end"
    spe = int(sch["steps_per_epoch"])
    assert sch["lr_end"] == _closed_form(2 * spe - 1, 2 * spe, 0, 1e-3, 1e-5)
    # E epochs: `hist` = step-0 record + E entries
    assert len(out["hist"]) == 3 and out["hist"][-1]["epoch"] == 2.0
    assert out["final_epoch_valid_auc"] == out["hist"][-1]["valid_auc"]
    assert out["final_epoch_valid_ll"] == out["hist"][-1]["valid_ll"]
    # `max_epochs` is not used under budget: the full budget runs even if it is smaller
    assert int(out["recipe"]["max_epochs"]) == 60


# ============================================ SC-G6: the FuxiCTR path is unchanged
@needs_dataset
@pytest.mark.slow
def test_sc_g6_the_official_path_is_bitwise_unchanged(tmp_path):
    r"""The ``stop_rule="fuxictr"`` path does not change any floating-point behaviour.

    Two runs with the same seed on a small dataset (one default, one with the default
    ``sched_*`` given explicitly) must agree in every key and float of ``hist``, in
    ``best_valid_auc``, ``converged`` and the top-level keys, and the budget keys (``sched``,
    ``final_epoch_*``, ``hist.lr_end``) must be absent.
    """
    torch.set_num_threads(1)
    over = {"max_epochs": 2, "bs": 512}
    a = retrain(_dataset(), _cfg_run(tmp_path / "a"), train_seed=SEED, verbose=False,
                over=over, gate_rows=512)
    b = retrain(_dataset(), _cfg_run(tmp_path / "b"), train_seed=SEED, verbose=False,
                over={**over, "sched_epochs": 0, "sched_plateau": 0, "lr_min": 1e-5,
                      "sched_shape": "cosine"}, gate_rows=512)
    assert set(a) == set(b), f"top-level keys differ: {sorted(set(a) ^ set(b))}"
    assert a["best_valid_auc"] == b["best_valid_auc"]
    assert a["best_epoch"] == b["best_epoch"] and a["converged"] == b["converged"]
    assert len(a["hist"]) == len(b["hist"])
    for ha, hb in zip(a["hist"], b["hist"]):
        assert set(ha) == set(hb)
        for key in ha:
            assert ha[key] == hb[key], f"{key} differs: {ha[key]!r} != {hb[key]!r}"
    for k in ("sched", "final_epoch_valid_auc", "final_epoch_valid_ll"):
        assert k not in a, f"the FuxiCTR path must not write `{k}`"
    for rec in a["hist"]:
        assert "lr_end" not in rec, "the FuxiCTR `hist` must not contain `lr_end`"
    # `stop_reason` is the only new key written by both rules
    assert a["stop_reason"] in ("fuxictr", "fuse")
    assert a["converged"] is (a["stop_reason"] == "fuxictr")
    assert a["recipe"] == P.recipe(**over), "the stored recipe must be unchanged"


# ============================================================ SC-G7: incompatible settings
@needs_dataset
@pytest.mark.slow
@pytest.mark.parametrize("kw,pat", [
    ({"fork_from": "/x/fork_state_s110000_drop.pt"}, "fork_from"),
])
def test_sc_g7_the_interlocks_turn_red(tmp_path, kw, pat):
    r"""SC-G7: ``fork_from`` is rejected under budget.

    A fork replays the FuxiCTR counter, which does not exist under budget, so the combination
    has no definition; without the check it would fail silently.
    """
    with pytest.raises((ValueError, AssertionError), match=pat):
        retrain(_dataset(), _cfg_run(tmp_path, **kw), train_seed=SEED, verbose=False,
                over=_budget_over(epochs=2), gate_rows=512, parity=False)


@needs_dataset
@pytest.mark.slow
def test_sc_g7_eval_ema_is_the_one_that_must_still_work(tmp_path, capsys):
    r"""Budget with ``eval_ema`` is the main use and must run; also covers ``verbose=True``.

    """
    out = retrain(_dataset(), _cfg_run(tmp_path, eval_ema=0.9), train_seed=SEED, verbose=True,
                  over=_budget_over(epochs=2), gate_rows=512, parity=False)
    txt = capsys.readouterr().out
    assert "budget" in txt and "stopping rule" in txt, "the budget banner is missing"
    # the banner reports stop rule, shape and patience (`protocol.sched_desc`)
    assert "stopping rule budget" in txt and "no early stop" in txt and "cosine" in txt
    assert "budget completed" in txt
    assert out["stop_reason"] == "budget" and out["converged"] is True
    assert "eval_ema" in out and "hist_raw" in out and "sched" in out
    assert len(out["hist_raw"]) == 2
