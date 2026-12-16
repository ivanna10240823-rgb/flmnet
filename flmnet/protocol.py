r"""Training protocol: the FuxiCTR training recipe and the checks that keep runs comparable.

The module holds only dictionaries and checks and does not import torch.

Two sources of settings are kept apart:

| what | where | contents |
|---|---|---|
| training recipe | ``RETRAIN`` / ``recipe()`` | lr, batch size, stopping rule, clipping |
| dataset and model | ``config.Config`` | dataset, tower size, penalty, distillation |

``recipe()`` accepts only keys of ``RETRAIN``, so a recipe can never inherit a value from the
configuration by accident.

Stopping rules (``STOP_RULES``):

* ``fuxictr`` -- the FuxiCTR counter: after every evaluation without improvement the learning rate
  is multiplied by 0.1 (floor 1e-6), and training stops after ``stop_patience`` consecutive misses;
* ``budget`` -- a fixed budget of ``sched_epochs`` epochs with a per-step cosine (or linear) decay
  from ``lr`` to ``lr_min`` after ``sched_plateau`` constant epochs; with ``budget_patience = P > 0``
  training also stops after P consecutive misses (the learning rate still follows the full budget).

``RETRAIN`` defaults to the FuxiCTR rule. The launcher (``scripts/launch.py``) applies
``DEFAULT_STRATEGY`` (cosine budget of 40 epochs with early stop P=2) and ``DEFAULT_EVAL_EMA``
unless a recipe line sets ``stop_rule`` itself (Supplement S3). Under ``fuxictr`` the budget keys are
removed from the returned recipe.

``assert_fuxictr_parity`` checks the settings shared by both rules (``clip=10``, full training
split).
"""
from __future__ import annotations

from . import datasets  # dataset registry (torch-free)

# ---------------------------------------------------------------- training recipe
# Matches FuxiCTR ``RankModel`` as used by the BARS benchmark:
#
#     optimizer: adam   learning_rate: 1.e-3   batch_size: 4096
#     shuffle: True     monitor: AUC/max       early_stop_patience: 2
#     eval_steps: null (once per epoch)        embedding_regularizer: 1.e-5   net_regularizer: 0
#
# FuxiCTR ``checkpoint_and_earlystop``: a miss (``monitor < best + min_delta``) increments the
# stopping counter and multiplies the learning rate by 0.1 (floor 1e-6); an improvement resets the
# counter and stores the best weights; training stops when the counter reaches the patience, and the
# best weights are restored. ``max_epochs`` is a safety limit: a run that reaches it is reported
# with ``converged=False``.
RETRAIN = {
    "lr": 1e-3,                # learning_rate
    "bs": 4096,                # batch_size (dataset-specific value: datasets.DATASET_BS)
    "max_epochs": 60,          # safety limit; reaching it gives converged=False
    "stop_rule": "fuxictr",    # recipe default; the launcher applies DEFAULT_STRATEGY
    "stop_patience": 2,        # early_stop_patience
    "lr_decay": 0.1,           # learning-rate factor per miss
    "min_lr": 1e-6,            # learning-rate floor of the FuxiCTR rule
    "min_delta": 1e-6,         # minimum improvement that resets the counter
    "wd": 1e-5,                # embedding_regularizer (L2 on the embedding table only)
    "emb_init_std": 0.1,       # embedding initialization std
    "amp": False,              # fp32 throughout, as in FuxiCTR/BARS
    "clip": 10.0,              # gradient-norm clipping
    "evals_per_epoch": 1,      # validation once per epoch
    "shuffle": True,           # one permutation per epoch (sampling without replacement)
    "fused_adam": False,       # Adam(fused=True); changes the last bits of the result
    # Keys of the budget rule; removed from the recipe under stop_rule="fuxictr".
    "sched_shape": "cosine",   # learning-rate shape (SCHED_SHAPES)
    "sched_epochs": 0,         # epoch budget E (>= 1 under budget)
    "sched_plateau": 0,        # first E0 epochs at constant lr (0 <= E0 < E)
    "lr_min": 1e-5,            # final lr of the decay (separate from min_lr, the FuxiCTR floor)
    "budget_patience": 0,      # early stop after P consecutive misses (0 = off)
}

#: Supported stopping rules.
STOP_RULES = ("fuxictr", "budget")

#: Supported learning-rate shapes under ``budget``; ``linear`` uses the same progress p as cosine.
SCHED_SHAPES = ("cosine", "linear")

#: Recipe keys that only exist under ``budget``.
SCHED_KEYS = ("sched_shape", "sched_epochs", "sched_plateau", "lr_min", "budget_patience")

#: Settings every comparable run must have (key -> required value).
FUXICTR_PARITY = {"clip": 10.0}

#: Default training strategy applied by the launcher (cosine budget of 40 epochs, early stop P=2).
DEFAULT_STRATEGY = {"stop_rule": "budget", "sched_epochs": 40, "lr_min": 1e-5, "budget_patience": 2}

#: Default EMA coefficient for evaluation. ``Config.eval_ema`` itself defaults to 0 (off);
#: the launcher applies this value.
DEFAULT_EVAL_EMA = 0.9999

#: Datasets on which the Criteo values of ``wd`` and ``eval_ema`` are the defaults.
CRITEO_WORLDS = ("criteo_x1",)


def assert_dataset_wd(world, wd=None, *, explicit=False):
    r"""Weight decay of a dataset.

    On Criteo, ``wd=None`` returns ``RETRAIN["wd"]``; another value is accepted only with
    ``explicit=True`` (written in the recipe line). On other datasets ``wd`` must be given
    explicitly: the Criteo value is not a sensible default there (BARS models use 0.01 to 0.05
    on Avazu). Returns the value to use.
    """
    w = str(world)
    base = float(RETRAIN["wd"])
    if w in CRITEO_WORLDS:
        if wd is None:
            return base
        if float(wd) != base and not explicit:
            raise ValueError(
                f"dataset {w!r} uses wd={base:g} (the FuxiCTR embedding_regularizer), got "
                f"{float(wd):g}; set it explicitly in the recipe (over:wd=...) to override")
        return float(wd)
    if wd is None:
        raise ValueError(
            f"dataset {w!r} needs an explicit wd (over:wd=...); the Criteo value {base:g} is not used "
            f"as a default on other datasets")
    return float(wd)


def assert_dataset_bs(world, bs=None, *, explicit=False):
    r"""Batch size of a dataset.

    For a dataset listed in ``datasets.DATASET_BS``, ``bs=None`` returns the listed value (4096, or
    10000 on KKBox); a different value is accepted only with ``explicit=True``. Unlisted datasets
    (test fixtures) fall back to ``RETRAIN["bs"]`` without a check. Returns the value to use.
    """
    w = str(world)
    want = datasets.DATASET_BS.get(w)
    if want is None:
        return int(RETRAIN["bs"]) if bs is None else int(bs)
    want = int(want)
    if bs is None:
        return want
    if int(bs) != want and not explicit:
        raise ValueError(
            f"dataset {w!r} uses batch_size={want} (datasets.DATASET_BS), got {int(bs)}; "
            f"set it explicitly in the recipe (over:bs=...) to override")
    return int(bs)


#: EMA time constants (in epochs) used to translate beta between datasets.
EVAL_EMA_TAU_GRID = (0.62, 1.24, 2.48)

#: Time constant of the Criteo default beta=0.9999: 1 / ((1 - beta) * 8058) = 1.24 epochs.
EVAL_EMA_TAU_DEFAULT = 1.24


def dataset_spe(world):
    r"""Steps per epoch of a dataset at its batch size (``datasets.steps_per_epoch``); 0 if unlisted."""
    w = str(world)
    if w not in datasets.DATASET_ROWS or w not in datasets.DATASET_BS:
        return 0
    return int(datasets.steps_per_epoch(w))


def eval_ema_beta_for_tau(world, tau_epochs):
    r"""EMA coefficient for a time constant of ``tau_epochs`` epochs: $\beta = 1 - 1/(\tau\,\text{spe})$.

    The time constant, not beta, carries over between datasets, because the EMA averages over
    steps and the number of steps per epoch differs by more than an order of magnitude.
    """
    spe = dataset_spe(world)
    if spe <= 0:
        raise KeyError(
            f"dataset {str(world)!r} is not listed in DATASET_ROWS/DATASET_BS: "
            f"steps per epoch unknown, cannot convert tau to beta")
    tau = float(tau_epochs)
    if tau <= 0:
        raise ValueError(f"tau must be positive (in epochs), got {tau!r}")
    beta = 1.0 - 1.0 / (tau * spe)
    if not (0.0 < beta < 1.0):
        raise ValueError(
            f"tau={tau:g} epochs on dataset {str(world)!r} (spe={spe:,}) gives beta={beta:g}, "
            f"outside (0, 1); tau*spe must exceed one step")
    return float(beta)


def eval_ema_tau_epochs(world, beta):
    r"""Time constant in epochs of an EMA coefficient: $\tau = 1/((1-\beta)\,\text{spe})$ (0 if off or unknown)."""
    b = float(beta)
    spe = dataset_spe(world)
    if b <= 0.0 or spe <= 0:
        return 0.0
    if b >= 1.0:
        raise ValueError(f"beta must lie in [0, 1), got {b!r}")
    return float(1.0 / ((1.0 - b) * spe))


def assert_dataset_eval_ema(world, eval_ema=None, *, explicit=False):
    r"""EMA coefficient for evaluation on a dataset.

    On Criteo, ``eval_ema=None`` returns ``DEFAULT_EVAL_EMA``; another value needs
    ``explicit=True``. On other listed datasets the value must be given explicitly (any value,
    including 0 = off, is then accepted); the error message gives the beta that matches the Criteo
    time constant. Unlisted datasets (test fixtures) are not checked. Returns the value to use.
    """
    w = str(world)
    base = float(DEFAULT_EVAL_EMA)
    if w in CRITEO_WORLDS:
        if eval_ema is None:
            return base
        if float(eval_ema) != base and not explicit:
            raise ValueError(
                f"dataset {w!r} uses eval_ema={base:g} by default, got {float(eval_ema):g}; "
                f"set it explicitly in the recipe (eval_ema=...) to override")
        return float(eval_ema)
    spe = dataset_spe(w)
    if spe <= 0:
        return base if eval_ema is None else float(eval_ema)
    if explicit and eval_ema is not None:
        return float(eval_ema)
    got = base if eval_ema is None else float(eval_ema)
    tau_got = eval_ema_tau_epochs(w, got)
    want = eval_ema_beta_for_tau(w, EVAL_EMA_TAU_DEFAULT)
    grid = ", ".join(f"{eval_ema_beta_for_tau(w, t):.8f} (tau={t:g})" for t in EVAL_EMA_TAU_GRID)
    raise ValueError(
        f"dataset {w!r} needs an explicit eval_ema: with {spe:,} steps per epoch "
        f"(Criteo: {dataset_spe('criteo_x1'):,}) beta={got:g} corresponds to {tau_got:.2f} epochs "
        f"instead of {EVAL_EMA_TAU_DEFAULT:g}. The same time constant needs beta={want:.8f}; "
        f"other choices: {grid}")


def default_recipe():
    """The full recipe of the default strategy (``recipe(**DEFAULT_STRATEGY)``)."""
    return recipe(**DEFAULT_STRATEGY)


def apply_default_strategy(over):
    r"""Add the keys of ``DEFAULT_STRATEGY`` missing from ``over`` (in place) unless ``over`` sets
    ``stop_rule``; returns the added keys. A recipe that sets ``stop_rule`` is taken as complete."""
    if "stop_rule" in over:
        return frozenset()
    added = [k for k in DEFAULT_STRATEGY if k not in over]
    for k in added:
        over[k] = DEFAULT_STRATEGY[k]
    return frozenset(added)


def sched_desc(R):
    """One-line description of the stopping rule of a recipe."""
    R = {**RETRAIN, **dict(R)}
    if str(R["stop_rule"]) == "fuxictr":
        return (f"stopping rule fuxictr (FuxiCTR counter: lr x{R['lr_decay']:g} on every miss"
                f", floor {R['min_lr']:g}; stop after {int(R['stop_patience'])} consecutive misses)")
    P_ = int(R["budget_patience"])
    return (f"stopping rule budget ({int(R['sched_epochs'])} epochs, per-step "
            f"{R['sched_shape']} decay after {int(R['sched_plateau'])} constant epochs, "
            f"lr {float(R['lr']):g} -> {float(R['lr_min']):g}; "
            + (f"early stop after {P_} consecutive misses, lr follows the full budget)" if P_ > 0
               else "no early stop)"))


def strategy_waiver(R):
    r"""A note for runs whose stopping rule differs from the default strategy, else ``None``."""
    rule = str(dict(R).get("stop_rule", RETRAIN["stop_rule"]))
    if rule == DEFAULT_STRATEGY["stop_rule"]:
        return None
    return (f"stop_rule={rule!r} differs from the default {DEFAULT_STRATEGY['stop_rule']!r}"
            f"; compare only with runs that use the same rule")


def assert_fuxictr_parity(R, cfg=None):
    r"""Check the settings in ``FUXICTR_PARITY`` (and ``n_hold == 0`` when ``cfg`` is given); returns ``R``."""
    bad = {k: (R.get(k), v) for k, v in FUXICTR_PARITY.items() if R.get(k) != v}
    if bad:
        raise AssertionError(
            f"recipe differs from the FuxiCTR protocol: {bad} (actual, required); "
            f"results would not be comparable with the benchmark")
    if cfg is not None and int(getattr(cfg, "n_hold", 0)):
        raise AssertionError(
            f"the full training split is required, got n_hold={cfg.n_hold}")
    return R


def recipe(**over):
    r"""``RETRAIN`` with overrides, validated. The only way to change a recipe value."""
    bad = set(over) - set(RETRAIN)
    if bad:
        raise ValueError(f"unknown recipe keys {sorted(bad)}; valid keys are {sorted(RETRAIN)}")
    R = {**RETRAIN, **over}
    if int(R["evals_per_epoch"]) < 1:
        raise ValueError(f"evals_per_epoch must be >= 1, got {R['evals_per_epoch']}")
    if int(R["bs"]) < 1:
        raise ValueError(f"bs must be a positive integer, got {R['bs']!r}")
    rule = str(R["stop_rule"])
    if rule not in STOP_RULES:
        raise ValueError(
            f"stop_rule must be one of {list(STOP_RULES)}, got {R['stop_rule']!r}")
    if rule == "fuxictr":
        # The FuxiCTR counter controls the learning rate itself; budget keys would have no effect.
        bad = {k: R[k] for k in SCHED_KEYS if R[k] != RETRAIN[k]}
        if bad:
            raise ValueError(
                f"stop_rule='fuxictr' requires the default values of {sorted(bad)}"
                f" (got {bad}): the FuxiCTR rule sets the learning rate (x{RETRAIN['lr_decay']} per miss)"
                f"; use stop_rule=budget for a fixed budget")
        for k in SCHED_KEYS:
            R.pop(k, None)
        return R
    if str(R["sched_shape"]) not in SCHED_SHAPES:
        raise ValueError(
            f"sched_shape must be one of {list(SCHED_SHAPES)}, got {R['sched_shape']!r}")
    if int(R["sched_epochs"]) < 1:
        raise ValueError(
            f"stop_rule='budget' requires an epoch budget, got "
            f"sched_epochs={R['sched_epochs']!r} (must be >= 1)")
    if not 0 <= int(R["sched_plateau"]) < int(R["sched_epochs"]):
        raise ValueError(
            f"requires 0 <= sched_plateau < sched_epochs, got "
            f"sched_plateau={R['sched_plateau']!r}, sched_epochs={R['sched_epochs']!r}")
    if not 0.0 <= float(R["lr_min"]) < float(R["lr"]):
        raise ValueError(
            f"requires 0 <= lr_min < lr, got lr_min={R['lr_min']!r}, lr={R['lr']!r}")
    if int(R["budget_patience"]) < 0:
        raise ValueError(
            f"budget_patience must be >= 0 (0 = no early stop), got {R['budget_patience']!r}")
    return R
