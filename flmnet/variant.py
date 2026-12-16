r"""Tower specification of FLMNet and the shape formulas derived from it (torch-free).

FLMNet is the single tower of Section 4 of the paper: field-local gate units that read the
(recalibrated) input embedding $x_0$, a learned mixer $U_l$, a multiplicative carrier update
$x_l = x_{l-1} \odot (1 + g_l)$ and a linear readout (Eq. (17)). The released configuration is
fixed; ``GateSpec`` only records it so that recipe lines, run tags and checkpoints stay explicit:

| key       | value    | meaning                                                         |
|-----------|----------|-----------------------------------------------------------------|
| `src`     | `glob`   | gates read the input embedding $x_0$, never the masked carrier  |
| `init`    | `author` | Xavier-normal weights and zero biases, as in the QNN backbone   |
| `flocal`  | `True`   | field-local gate units (block-diagonal $\mathbf G_l$)           |
| `fgate`   | `True`   | field recalibration of the embedding                            |
| `fgroups` | `2`      | $H^{\mathrm{fg}}$: coordinate groups per recalibration table     |
| `fdepth`  | `2`      | $D^{\mathrm{fg}}$: number of recalibrated layer inputs           |

Every structural width ($h = Cd$, $k = hM/C$) is computed from the dataset and $(L, M)$;
``FieldLocalTower.assert_shapes`` compares the built tensors against ``field_local_shapes``.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from math import prod

#: Accepted ranges for the number of layers L and gate units per coordinate M.
L_SEARCH = tuple(range(1, 9))
M_SEARCH = tuple(range(1, 21))

#: The released FLMNet configuration (the only one this package builds).
SPEC_VALUES = {"src": "glob", "init": "author", "flocal": True, "fgate": True,
               "fgroups": 2, "fdepth": 2}


def field_local_k(C, h, M):
    """Gate units per field, $k = hM/C$, so that one layer holds $hM$ ReLU units."""
    C, h, M = int(C), int(h), int(M)
    if C < 1 or h < 1 or M < 1:
        raise ValueError(f"field_local_k needs C, h, M >= 1, got C={C} h={h} M={M}")
    if (h * M) % C:
        raise ValueError(f"hM={h * M} is not divisible by C={C}: a field-local layer cannot hold "
                         f"exactly hM gate units")
    return h * M // C


def assert_fgate_axes(C, d, L, fgroups=1, fdepth=1):
    """Check the recalibration axes: $H^{fg}$ divides $d$ and $D^{fg} \\le L$."""
    if type(fgroups) is not int or fgroups < 1:
        raise ValueError(f"fgroups must be an integer >= 1, got {fgroups!r}")
    if type(fdepth) is not int or fdepth < 1:
        raise ValueError(f"fdepth must be an integer >= 1, got {fdepth!r}")
    C, d, L = int(C), int(d), int(L)
    H, D = int(fgroups), int(fdepth)
    if d % H:
        raise ValueError(f"field recalibration needs fgroups to divide d: d={d}, fgroups={H}")
    if D > L:
        raise ValueError(f"field recalibration needs fdepth <= L: fdepth={D}, L={L}")
    return H, D


def field_local_shapes(L, M, C, d, fgroups=2, fdepth=2):
    """Parameter shapes of the tower, computed from $(L, M, C, d)$ alone."""
    C, d, M = int(C), int(d), int(M)
    h = C * d
    k = field_local_k(C, h, M)
    shapes = {"head.weight": (1, h), "head.bias": (1,)}
    for li in range(int(L)):
        shapes.update({f"A.{li}": (C, k, d), f"b.{li}": (C, k), f"c.{li}": (h,),
                       f"U.{li}": (h, C * k)})
    H, D = assert_fgate_axes(C, d, L, fgroups, fdepth)
    shapes["Wfg"] = (D, H, C, C)
    shapes["beta_fg"] = (D, C)
    return shapes


def expected_params_flocal(L, M, C, d, fgroups=2, fdepth=2):
    """Number of tower parameters (gate blocks, mixers, recalibration tables, readout)."""
    return sum(prod(s) for s in field_local_shapes(L, M, C, d, fgroups, fdepth).values())


def flocal_flops_per_sample(L, M, C, d, fgroups=2, fdepth=2):
    """Multiply-adds per sample: $Ckd$ (gate blocks) plus $Ckh$ (mixer) per layer, the readout
    $h$, and $D^{fg} C^2 d$ for the recalibration."""
    C, d, L, M = int(C), int(d), int(L), int(M)
    h = C * d
    k = field_local_k(C, h, M)
    _H, D = assert_fgate_axes(C, d, L, fgroups, fdepth)
    return int(L * (C * k * d + C * k * h) + h + D * C * C * d)


@dataclass(frozen=True)
class GateSpec:
    """The tower specification. Only the released FLMNet configuration is accepted."""

    src: str = "glob"
    init: str = "author"
    flocal: bool = True
    fgate: bool = True
    fgroups: int = 2
    fdepth: int = 2

    def check(self):
        for f in fields(self):
            got, want = getattr(self, f.name), SPEC_VALUES[f.name]
            if type(got) is not type(want) or got != want:
                raise ValueError(f"unsupported tower option {f.name}={got!r}; this release builds "
                                 f"only FLMNet ({f.name}={want!r})")
        return self

    @classmethod
    def parse(cls, s):
        """Parse a comma-separated ``key=value`` string; unknown keys are rejected."""
        kw = {}
        names = {f.name: f for f in fields(cls)}
        for tok in str(s).split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise ValueError(f"tower option must be key=value, got {tok!r}")
            k, v = (t.strip() for t in tok.split("=", 1))
            if k not in names:
                raise ValueError(f"unknown tower option {k!r}; valid options are {sorted(names)}")
            typ = names[k].type
            if typ in ("bool", bool):
                kw[k] = v.lower() in ("1", "true", "yes")
            elif typ in ("int", int):
                kw[k] = int(v)
            else:
                kw[k] = v
        return cls(**kw).check()

    def tag(self):
        """Short name used in run directories (``glob-author-flocal-fg-fgg2-fgd2``)."""
        return f"{self.src}-{self.init}-flocal-fg-fgg{self.fgroups}-fgd{self.fdepth}"

    def __str__(self):
        return ",".join(f"{f.name}={getattr(self, f.name)}" for f in fields(self))
