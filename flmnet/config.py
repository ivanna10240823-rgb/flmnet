r"""Run configuration (torch-free).

``Config`` holds the dataset-level quantities, the three model factors $(L, M, \kappa)$, the
masking rate $\rho$, and the options of cross-seed distillation and EMA evaluation. Structural
widths are deliberately absent: the tower width $h = Cd$ and the gate units per field
$k = hM/C$ are computed from the dataset and $(L, M)$, so a configuration cannot state them
inconsistently (see ``_NO_STRUCT_FIELDS``).

Training objectives (Sections 3 and 4 of the paper):

* ``loss="cf"`` with ``kappa > 0``: label loss at the clean logit plus
  $\kappa \cdot \mathrm{mean}\,A(z, \hat V_{\mathrm{total}})$, the closed-form GH3 penalty
  of Section 3.3 evaluated with the truncated intra-tower variance $\hat V$ plus optional
  field-level variance $V_{\mathrm{fdrop}}$ of Section 4.2 (FLMNet-CF);
* ``alpha > 0`` with a ``teacher`` file: cross-seed distillation (Section 3.4,
  Eq. (16)); the loss is $(1-\alpha)\,\mathrm{BCE} + \alpha\,\mathrm{MSE}(z, z_T)$
  (the paper uses $\alpha = 1.0$, pure logit MSE).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields

from . import datasets

#: Names that must never become ``Config`` fields: every structural width is computed from
#: the dataset and the model factors, never read from a configuration.
_NO_STRUCT_FIELDS = (
    "h", "u", "width", "hidden", "tower_h", "n_hidden", "r", "field_r", "field_rank", "P", "Q",
    "p", "q", "u_rank", "urank", "u_P", "u_Q", "k", "field_k", "flocal_k", "H", "ug", "ugroups",
    "u_groups", "heads", "n_heads", "num_heads", "fgroups", "fg_groups", "fgate_groups", "fdepth",
    "fg_depth", "fgate_depth", "r_ctx", "ctx_rank", "gctx_rank", "gctx_r", "gnorm_eps", "gn_eps",
    "gnorm_scale", "gn_scale", "embln_eps", "ln_eps", "embln_dim", "ln_dim", "max_len", "seq_len",
    "seq_max_len", "n_slots", "slots", "x_cols", "n_cols")

#: Default masking rate $\rho$ (must equal ``tower.RHO``; checked in the tests).
RHO = 0.1
#: Embedding dimensions accepted on a dataset without its own entry in ``datasets.DATASET_D``.
D_CHOICES = (10, 20)
#: The only closed-form penalty this release implements.
LOSS_CHOICES = ("", "cf")


def dataset_d_choices(world):
    """Embedding dimensions accepted on a dataset; the first entry is the benchmark default."""
    return tuple(datasets.DATASET_D.get(str(world), D_CHOICES))


@dataclass
class Config:
    world: str = "criteo_x1"
    data: str = ""
    min_count: int = 0
    C: int = 0
    d: int = 10
    n_train: int = 0
    n_test: int = 0
    n_hold: int = 0
    blind_test: bool = False
    L: int = 3
    M: int = 1
    kappa: float = 0.0
    rho: float = 0.1
    rho_f: float = 0.0
    loss: str = ""
    teacher: str = ""
    alpha: float = 0.0
    ckpt: bool = False
    variant: str = ""
    fork_from: str = ""
    fork_lr: float = 0.0
    fork_cap: int = 0
    eval_ema: float = 0.0
    emb_init_std: float = 0.1
    amp: bool = False
    eval_bs: int = 8192
    seed: int = 0
    device: str = ""
    out: str = "results"
    tag: str = ""
    verbose: bool = True
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        """Fill C, row counts and min_count from the dataset table when they are left at 0."""
        w = str(self.world)
        if int(self.C) == 0 and w in datasets.CSV_DATASETS:
            self.C = int(datasets.CSV_DATASETS[w])
        _rows = datasets.DATASET_ROWS.get(w)
        if _rows is not None:
            if int(self.n_train) == 0:
                self.n_train = int(_rows[0])
            if int(self.n_test) == 0:
                self.n_test = int(_rows[2])
        if int(self.min_count) == 0:
            _mc = datasets.DATASET_MIN_COUNT.get(w)
            self.min_count = 1 if _mc is None else int(_mc)

    def check(self):
        """Validate the configuration; returns ``self``."""
        _assert_no_struct_field()
        self.__post_init__()
        _w = str(self.world)
        _want_C = datasets.CSV_DATASETS.get(_w)
        if _want_C is not None and int(self.C) != int(_want_C):
            raise ValueError(f"dataset {_w!r} has C={_want_C} fields (datasets.CSV_DATASETS), got C={self.C}; "
                             f"leave C=0 to fill it from the dataset")
        _rows = datasets.DATASET_ROWS.get(_w)
        if _rows is not None:
            for _f, _i, _n in (("n_train", 0, "train"), ("n_test", 2, "test")):
                _v, _full = int(getattr(self, _f)), int(_rows[_i])
                if _v > _full:
                    raise ValueError(f"dataset {_w!r} has {_full:,} rows in {_n}.csv "
                                     f"(datasets.DATASET_ROWS), got {_f}={_v:,}")
        _want_mc = datasets.DATASET_MIN_COUNT.get(_w)
        if _want_mc is not None and int(self.min_count) != int(_want_mc):
            raise ValueError(f"dataset {_w!r} uses min_categr_count={_want_mc} (BARS dataset_config.yaml), "
                             f"got min_count={self.min_count}; leave it at 0 to fill it from the dataset")
        if self.C < 1:
            raise ValueError(f"C (number of fields) must be >= 1, got {self.C}")
        if self.d < 1:
            raise ValueError(f"d (embedding dimension) must be >= 1, got {self.d}")
        if self.min_count < 1:
            raise ValueError(f"min_count must be >= 1, got {self.min_count}")
        if self.emb_init_std <= 0:
            raise ValueError(f"emb_init_std must be > 0, got {self.emb_init_std}")
        _em = float(self.eval_ema)
        if _em != 0.0 and not 0.0 < _em < 1.0:
            raise ValueError(f"eval_ema must be 0 (off) or in (0, 1), got {self.eval_ema!r}")
        if float(self.fork_lr) < 0.0:
            raise ValueError(f"fork_lr must be >= 0 (0 = the recipe learning rate), got {self.fork_lr}")
        if float(self.fork_lr) > 0.0 and not str(self.fork_from):
            raise ValueError("fork_lr > 0 requires fork_from")
        if int(self.fork_cap) < 0:
            raise ValueError(f"fork_cap must be >= 0 (0 = no cap), got {self.fork_cap}")
        if int(self.fork_cap) > 0 and not str(self.fork_from):
            raise ValueError("fork_cap > 0 requires fork_from")
        if self.L < 1:
            raise ValueError(f"L (number of layers) must be >= 1, got {self.L}")
        if self.M < 1:
            raise ValueError(f"M (gate units per coordinate) must be >= 1, got {self.M}")
        if str(self.variant):
            from .variant import GateSpec
            GateSpec.parse(self.variant)
        if str(self.loss) not in LOSS_CHOICES:
            raise ValueError(f"loss must be one of {LOSS_CHOICES}, got {self.loss!r}")
        if self.kappa > 0 and str(self.loss) != "cf":
            raise ValueError(f"kappa > 0 requires loss='cf' (the closed-form penalty), got loss={self.loss!r}")
        r = float(self.rho)
        rf = float(self.rho_f)
        if not 0.0 <= rf <= 0.8:
            raise ValueError(f"rho_f must lie in [0, 0.8], got {rf:g}")
        if not ((0.0 < r <= 0.5) or (r == 0.0 and rf > 0.0)):
            raise ValueError(f"rho must lie in (0, 0.5] (or rho=0 when rho_f>0), got rho={r:g}, rho_f={rf:g}")
        if r != RHO and str(self.loss) != "cf":
            raise ValueError(f"rho={r:g} != {RHO:g} is only meaningful with loss='cf'")
        if rf > 0.0 and str(self.loss) != "cf":
            raise ValueError(f"rho_f={rf:g} > 0 is only supported with loss='cf'")
        al = float(self.alpha)
        if not 0.0 <= al <= 1.0:
            raise ValueError(f"alpha must lie in [0, 1], got {al:g}")
        if al > 0.0 and not str(self.teacher):
            raise ValueError(f"alpha={al:g} > 0 requires a teacher file")
        if self.kappa < 0:
            raise ValueError(f"kappa must be >= 0, got {self.kappa}")
        if self.n_hold:
            raise ValueError(f"n_hold must be 0 (the full training split is used), got {self.n_hold}")
        if self.amp:
            raise ValueError("amp is not supported: training runs in fp32, as in FuxiCTR/BARS")
        return self

    def summary(self):
        s = (f"[{self.world}] C={self.C} d={self.d} min_count={self.min_count} blind_test={self.blind_test}\n"
             f"  tower L={self.L} M={self.M} kappa={self.kappa:g}")
        if float(self.rho) != RHO or float(self.rho_f) > 0.0 or str(self.loss) == "cf":
            s += f" rho={self.rho:g} (omega={self.rho / (1.0 - self.rho):.4g})"
            if float(self.rho_f) > 0.0:
                s += f" rho_f={self.rho_f:g} (omega_f={self.rho_f / (1.0 - self.rho_f):.4g})"
        if str(self.loss):
            s += f" loss={self.loss}"
        if float(self.alpha) > 0:
            s += f" | distillation alpha={self.alpha:g}, teacher {os.path.basename(self.teacher)}, MSE on logits"
        if float(self.eval_ema) > 0.0:
            s += f" | EMA evaluation beta={self.eval_ema:g}"
        if self.ckpt:
            s += " | checkpoint"
        return s + f" | h=C*d={self.C * self.d}"

    def asdict(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _assert_no_struct_field():
    bad = sorted({f.name for f in fields(Config)} & set(_NO_STRUCT_FIELDS))
    if bad:
        raise AssertionError(f"Config must not carry structural widths {bad}: they are computed "
                             f"from the dataset and the model factors")


_assert_no_struct_field()
