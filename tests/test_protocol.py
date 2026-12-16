r"""The FuxiCTR protocol checks must fail on any deviation.

Each check is tested both ways: it passes on a correct recipe (``test_official_recipe_passes``)
and fails on every deviation (all other tests). Without the second half a check could never
catch anything.

"""
import pytest

from flmnet import protocol as P


def test_official_recipe_passes():
    """The check passes on the correct recipe."""
    assert P.assert_fuxictr_parity(P.recipe()) is not None


@pytest.mark.parametrize("key,bad", [
    ("clip", 5.0),
])
def test_parity_gate_turns_red(key, bad):
    """Every deviation from the protocol fails, and the message names the setting."""
    R = P.recipe(**{key: bad})
    with pytest.raises(AssertionError, match="FuxiCTR"):
        P.assert_fuxictr_parity(R)


def test_stop_rule_is_a_whitelist_and_parity_no_longer_pins_it():
    r"""The stopping rule is a whitelist, and the parity check does not pin it.

    Three things are checked:

    1. a value outside the whitelist fails (a typo cannot silently run a third rule);
    2. ``stop_rule="budget"`` passes ``recipe()``;
    3. ``FUXICTR_PARITY`` does not contain ``stop_rule``, so both rules pass the parity check,
       while ``clip`` fails under either rule.
    """
    with pytest.raises(ValueError, match="stop_rule"):
        P.recipe(stop_rule="dual")
    R = P.recipe(stop_rule="budget", sched_epochs=40)
    assert R["stop_rule"] == "budget" and int(R["sched_epochs"]) == 40
    assert P.FUXICTR_PARITY == {"clip": 10.0}
    assert P.assert_fuxictr_parity(R) is R
    assert P.assert_fuxictr_parity(P.recipe()) is not None
    for rule_kw in ({}, {"stop_rule": "budget", "sched_epochs": 40}):
        with pytest.raises(AssertionError, match="differs from the FuxiCTR protocol"):
            P.assert_fuxictr_parity(P.recipe(**rule_kw, clip=5.0))


# ================================================== default strategy
def test_default_strategy_values():
    r"""Every value of the default strategy: cosine decay, ``stop_rule=budget``, E=40,
    lr_min=1e-5, early stop with patience 2, EMA beta=0.9999; all other settings (lr=1e-3,
    bs=4096, clip=10, n_hold=0, plateau=0, emb_init_std, ...) as in the table."""
    R = P.default_recipe()
    want = {**P.recipe(), "stop_rule": "budget", "sched_shape": "cosine", "sched_epochs": 40,
            "sched_plateau": 0, "lr_min": 1e-5, "budget_patience": 2}
    assert R == want, sorted(set(R.items()) ^ set(want.items()))
    assert (R["lr"], R["bs"], R["clip"]) == (1e-3, 4096, 10.0)
    assert P.DEFAULT_EVAL_EMA == 0.9999
    assert P.assert_fuxictr_parity(R) is R, "the default recipe must pass the parity check"
    assert P.strategy_waiver(R) is None


def test_default_strategy_injection_only_when_stop_rule_is_absent():
    r"""The default strategy is filled in only when ``stop_rule`` is absent; an explicit rule
    gets no extra keys (a budget run without early stop must not receive patience 2, and a
    fuxictr run with ``sched_epochs=40`` would fail in ``recipe()``)."""
    o = {"emb_init_std": 1e-4}
    assert P.apply_default_strategy(o) == frozenset(P.DEFAULT_STRATEGY)
    assert o == {"emb_init_std": 1e-4, **P.DEFAULT_STRATEGY}
    o = {"lr_min": 3e-5}                                       # explicit keys are not overwritten
    assert P.apply_default_strategy(o) == frozenset({"stop_rule", "sched_epochs", "budget_patience"})
    assert o["lr_min"] == 3e-5
    for explicit in ({"stop_rule": "fuxictr"}, {"stop_rule": "budget", "sched_epochs": 40}):
        o = dict(explicit)
        assert P.apply_default_strategy(o) == frozenset() and o == explicit
    P.recipe(**{"stop_rule": "fuxictr"})                       # the FuxiCTR rule still passes recipe()


def test_old_fuxictr_recipe_runs_back_explicitly_with_a_trace():
    r"""The FuxiCTR stopping rule can be run explicitly: the recipe equals the base table and
    passes the parity check, and ``strategy_waiver`` returns a note naming the rule."""
    R = P.recipe(stop_rule="fuxictr")
    assert R == P.recipe() and R["stop_rule"] == "fuxictr"
    assert P.assert_fuxictr_parity(R) is R
    w = P.strategy_waiver(R)
    assert w and "differs from the default" in w and "fuxictr" in w


def test_sched_desc_reports_the_actual_rule_shape_and_patience():
    r"""``sched_desc`` reports the actual stop rule, schedule shape and patience."""
    d = P.sched_desc(P.default_recipe())
    assert ("budget" in d and "40 epochs" in d and "cosine" in d
            and "early stop after 2" in d and "no early stop" not in d)
    d0 = P.sched_desc(P.recipe(stop_rule="budget", sched_epochs=24, sched_plateau=16))
    assert "no early stop" in d0 and "after 16 constant epochs" in d0
    dl = P.sched_desc(P.recipe(stop_rule="budget", sched_epochs=40, sched_shape="linear",
                               budget_patience=3))
    assert "linear" in dl and "cosine" not in dl and "early stop after 3" in dl
    df = P.sched_desc(P.recipe())
    assert "fuxictr" in df and "budget" not in df


def test_recipe_is_a_whitelist():
    r"""Recipe keys must come from the table; a misspelled key fails instead of being ignored.

    """
    with pytest.raises(ValueError, match="unknown recipe keys"):
        P.recipe(learning_rate=1e-3)


def test_recipe_does_not_mutate_the_table():
    """``recipe()`` returns a copy; changing it does not change ``RETRAIN``."""
    before = dict(P.RETRAIN)
    R = P.recipe()
    R["lr"] = 999
    assert P.RETRAIN == before


def test_n_hold_gate():
    """Training uses the full training split: ``cfg.n_hold != 0`` fails the parity check."""
    class Cfg:
        n_hold = 1000
    with pytest.raises(AssertionError, match="full training split is required"):
        P.assert_fuxictr_parity(P.recipe(), Cfg())


def test_protocol_has_no_torch_dependency():
    r"""``protocol`` does not import torch."""
    import ast
    import pathlib
    src = pathlib.Path(P.__file__).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "torch" not in imported, f"protocol.py imports {imported}"


def test_recipe_rejects_degenerate_rhythms():
    """``evals_per_epoch=0`` would never evaluate or stop, so it is rejected."""
    with pytest.raises(ValueError, match="evals_per_epoch must be >= 1"):
        P.recipe(evals_per_epoch=0)


# ================================================================ per-dataset wd
def test_dataset_wd_criteo_keeps_the_canonical_value():
    r"""Criteo datasets: without ``wd`` the recipe value ``RETRAIN["wd"]`` is used."""
    for w in P.CRITEO_WORLDS:
        assert P.assert_dataset_wd(w) == float(P.RETRAIN["wd"])


def test_dataset_wd_criteo_sweep_needs_to_be_explicit():
    r"""A different ``wd`` on Criteo is allowed only when given explicitly.

    An implicit change of the value fails."""
    assert P.assert_dataset_wd("criteo_x1", 3e-5, explicit=True) == 3e-5
    with pytest.raises(ValueError, match="set it explicitly"):
        P.assert_dataset_wd("criteo_x1", 3e-5)


def test_dataset_wd_new_dataset_must_be_given():
    r"""Other datasets need an explicit ``wd``; the Criteo value 1e-5 is never used as a default.

    The values used are frappe 0.05, avazu 0.05 and kkbox 5e-4 (the median
    ``embedding_regularizer`` of the baselines on each dataset)."""
    for w in ("frappe", "avazu_x1r", "kkbox"):
        with pytest.raises(ValueError, match="needs an explicit wd"):
            P.assert_dataset_wd(w)
    assert P.assert_dataset_wd("frappe", 0.05) == 0.05
    assert P.assert_dataset_wd("kkbox", 5e-4) == 5e-4


def test_launch_wires_the_three_dataset_gates():
    r"""``scripts/launch.py`` applies all three per-dataset checks (``wd``, ``bs``, ``eval_ema``),
    and a dataset other than Criteo fails when one of them is not given."""
    import launch
    base = ("world=kkbox L=2 M=5 k=3 d=128 src=glob init=author flocal=1 fgate=1 fgroups=2 fdepth=2 "
            "loss=cf over:emb_init_std=0.6")
    full = base + " over:wd=3e-4 over:bs=10000 eval_ema=0.9993178"
    launch.dataset_gates(launch.parse_line(full))
    for drop in (" over:wd=3e-4", " over:bs=10000", " eval_ema=0.9993178"):
        with pytest.raises(ValueError):
            launch.dataset_gates(launch.parse_line(full.replace(drop, "")))


# ================================================================ per-dataset bs
# ``datasets.DATASET_BS`` gives the batch size of each dataset. Unlike ``wd``, ``bs`` has a table, so
# it is filled from the table and any other value must be given explicitly.
def test_dataset_bs_is_filled_from_the_table():
    r"""Without ``bs`` the value comes from ``datasets.DATASET_BS``.

    For Criteo, Avazu and Frappe the table value equals ``RETRAIN["bs"]`` = 4096.
    """
    for w in ("criteo_x1", "avazu_x1r", "frappe"):
        assert P.assert_dataset_bs(w) == 4096 == int(P.RETRAIN["bs"]), w
    assert P.assert_dataset_bs("kkbox") == 10000


def test_dataset_bs_reads_the_dataset_table_and_nothing_else():
    r"""The value is looked up by dataset name, not read from a configuration field."""
    from flmnet import datasets
    for w, want in datasets.DATASET_BS.items():
        assert P.assert_dataset_bs(w) == int(want), w
        assert P.assert_dataset_bs(w, int(want)) == int(want), w


def test_dataset_bs_deviation_must_be_explicit():
    r"""A batch size other than the table value is allowed only when given explicitly;
    an implicit change fails."""
    with pytest.raises(ValueError, match="DATASET_BS"):
        P.assert_dataset_bs("kkbox", 4096)
    with pytest.raises(ValueError, match="DATASET_BS"):
        P.assert_dataset_bs("criteo_x1", 8192)
    assert P.assert_dataset_bs("criteo_x1", 8192, explicit=True) == 8192
    assert P.assert_dataset_bs("kkbox", 4096, explicit=True) == 4096


def test_dataset_bs_unregistered_dataset_falls_back_to_the_recipe_base():
    r"""Test datasets without a table entry (``tiny``, ``tiny0``) fall back to the recipe value
    and are not checked."""
    for w in ("tiny", "tiny0"):
        assert P.assert_dataset_bs(w) == int(P.RETRAIN["bs"])
        assert P.assert_dataset_bs(w, 512) == 512


def test_dataset_bs_does_not_mutate_the_recipe_table():
    r"""The check does not change ``RETRAIN`` or the ``bs`` of ``recipe()``."""
    before = dict(P.RETRAIN)
    P.assert_dataset_bs("kkbox")
    P.assert_dataset_bs("criteo_x1", 8192, explicit=True)
    assert dict(P.RETRAIN) == before
    assert int(P.recipe()["bs"]) == 4096 == int(P.RETRAIN["bs"])


# ================================================================ per-dataset eval_ema
# beta is a per-step quantity (the EMA averages over about 1 / (1 - beta) steps); what transfers
# across datasets is the time constant tau in epochs. Criteo has 8,058 steps per epoch and KKBox
# 591, so beta = 0.9999 on KKBox averages over 16.9 epochs. Unlike ``bs`` there is no table:
# beta is a function of tau and the steps per epoch, and datasets other than Criteo must give
# it explicitly (as for ``assert_dataset_wd``).
#: beta for tau = 0.62, 1.24 and 2.48 epochs on each dataset (8 decimals).
_REFERENCE_BETA = {
    "frappe": (0.96774194, 0.98387097, 0.99193548),
    "avazu_x1r": (0.99976658, 0.99988329, 0.99994165),
    "kkbox":  (0.99727089, 0.99863545, 0.99931772),
}


def test_dataset_spe_reads_the_dataset_batch_not_the_criteo_recipe_one():
    r"""Steps per epoch use the batch size of the dataset (``datasets.DATASET_BS``), not the
    Criteo recipe value 4096 of ``RETRAIN["bs"]``.

    KKBox: ``ceil(5,901,932 / 10,000)`` = 591 (4096 would give 1,441).
    """
    import math
    from flmnet import datasets
    assert P.dataset_spe("criteo_x1") == 8058
    assert P.dataset_spe("kkbox") == 591
    assert P.dataset_spe("kkbox") != math.ceil(5_901_932 / int(P.RETRAIN["bs"])) == 1441
    for w, (n_tr, _, _) in datasets.DATASET_ROWS.items():
        assert P.dataset_spe(w) == math.ceil(n_tr / datasets.DATASET_BS[w]), w
    for w in ("tiny", "tiny0"):
        assert P.dataset_spe(w) == 0      # unregistered datasets return 0


def test_tau_to_beta_reproduces_the_reference_table():
    r"""$\beta = 1 - 1/(\tau\cdot\text{spe})$ for three datasets and three values of tau
    matches the table above to 8 decimals.

    On Criteo tau = 1.24 gives 0.99989992, close to the default 0.9999 (which corresponds to
    tau = 1.2410 epochs)."""
    assert P.EVAL_EMA_TAU_GRID == (0.62, 1.24, 2.48)
    for w, want in _REFERENCE_BETA.items():
        got = tuple(round(P.eval_ema_beta_for_tau(w, t), 8) for t in P.EVAL_EMA_TAU_GRID)
        assert got == want, f"{w}: computed {got}, expected {want}"
    assert round(P.eval_ema_beta_for_tau("criteo_x1", 1.24), 8) == 0.99989992
    assert abs(P.eval_ema_tau_epochs("criteo_x1", float(P.DEFAULT_EVAL_EMA)) - 1.2410) < 1e-3


def test_beta_and_tau_round_trip():
    r"""The two conversions are inverse; beta = 0 (EMA off) and unregistered datasets give 0."""
    for w in ("criteo_x1", "kkbox", "avazu_x1r", "frappe"):
        for t in P.EVAL_EMA_TAU_GRID:
            assert abs(P.eval_ema_tau_epochs(w, P.eval_ema_beta_for_tau(w, t)) - t) < 1e-9, w
    assert P.eval_ema_tau_epochs("kkbox", 0.0) == 0.0
    assert P.eval_ema_tau_epochs("tiny", 0.9999) == 0.0
    with pytest.raises(KeyError, match="steps per epoch unknown"):
        P.eval_ema_beta_for_tau("tiny", 1.24)
    with pytest.raises(ValueError, match="tau must be positive"):
        P.eval_ema_beta_for_tau("kkbox", 0.0)


def test_dataset_eval_ema_criteo_keeps_the_default_strategy_value():
    r"""Criteo datasets: without a value ``DEFAULT_EVAL_EMA`` is used."""
    for w in P.CRITEO_WORLDS:
        assert P.assert_dataset_eval_ema(w) == float(P.DEFAULT_EVAL_EMA)
        assert P.assert_dataset_eval_ema(w, float(P.DEFAULT_EVAL_EMA)) == float(P.DEFAULT_EVAL_EMA)


def test_dataset_eval_ema_criteo_sweep_needs_to_be_explicit():
    r"""A different beta on Criteo is allowed only when given explicitly."""
    assert P.assert_dataset_eval_ema("criteo_x1", 0.9995, explicit=True) == 0.9995
    with pytest.raises(ValueError, match="set it explicitly"):
        P.assert_dataset_eval_ema("criteo_x1", 0.9995)


def test_dataset_eval_ema_new_dataset_must_be_given():
    r"""Other datasets need an explicit beta; the Criteo value 0.9999 is never used as a default.

    The message gives the steps per epoch, the epochs the given beta corresponds to and the
    beta to use."""
    for w in ("frappe", "avazu_x1r", "kkbox"):
        with pytest.raises(ValueError, match="needs an explicit eval_ema"):
            P.assert_dataset_eval_ema(w)
        with pytest.raises(ValueError):          # without explicit=True, 0.9999 fails as well
            P.assert_dataset_eval_ema(w, float(P.DEFAULT_EVAL_EMA))
    with pytest.raises(ValueError) as ei:
        P.assert_dataset_eval_ema("kkbox")
    msg = str(ei.value)
    assert "591" in msg and "16.92 epoch" in msg and "0.99863545" in msg, msg
    # with explicit=True no value is checked (including 0 = EMA off and the Criteo value)
    assert P.assert_dataset_eval_ema("kkbox", 0.99863545, explicit=True) == 0.99863545
    assert P.assert_dataset_eval_ema("kkbox", 0.0, explicit=True) == 0.0
    assert P.assert_dataset_eval_ema("kkbox", 0.9999, explicit=True) == 0.9999


def test_dataset_eval_ema_unregistered_dataset_is_not_judged():
    r"""Test datasets without steps per epoch (``tiny``, ``tiny0``) are not checked."""
    for w in ("tiny", "tiny0"):
        assert P.assert_dataset_eval_ema(w) == float(P.DEFAULT_EVAL_EMA)
        assert P.assert_dataset_eval_ema(w, 0.5) == 0.5


def test_no_beta_table_anywhere():
    r"""There is no per-dataset table of beta: beta is a function of tau and the steps per
    epoch of the dataset."""
    from flmnet import datasets
    assert not [n for n in dir(datasets) if "EMA" in n.upper() or "BETA" in n.upper()]
    assert not hasattr(P, "DATASET_EVAL_EMA")
