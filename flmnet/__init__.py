r"""FLMNet: a single field-local multiplicative tower for CTR prediction, trained with the
closed-form penalty and, optionally, cross-seed distillation.

    X --embedding--> x_0 --tower--> z --> BCE(y, sigmoid(z)) + kappa * GH3(z, V_total)
                              |                                 (closed-form penalty, one
                              |                                  deterministic forward pass)
                              +-- r_l = ReLU(G_l x_0 + b_l), g_l = U_l r_l + c_l,
                                  x_l = F_l * x_{l-1} * (1 + g_l)

The penalty approximates the S -> infinity limit of self-ensemble distillation over random masks
(Section 3) via 3-point Gauss-Hermite quadrature on the dual-source variance V_total (Section 4).

Modules
-------
| module | contents | needs |
|---|---|---|
| ``config.py``   | dataset quantities, factors (``L``, ``M``, ``kappa``) and run settings | - |
| ``protocol.py`` | FuxiCTR training recipes and the protocol checks | - |
| ``datasets.py`` | dataset registry (fields, vocabularies, row counts) | - |
| ``data.py``     | CSV loading (BARS layout): ``tr`` / ``valid`` / ``te`` | torch |
| ``metrics.py``  | AUC | scikit-learn |
| ``ckpt.py``     | model checkpoints | torch |
| ``tower.py``    | the tower, the closed-form penalty and the shape checks | torch |
| ``train.py``    | the trainer (FuxiCTR recipe, EMA evaluation, cross-seed distillation) | torch |

``config``, ``protocol`` and ``metrics`` do not import torch, so the configuration and protocol
checks can be tested without it.
"""
from .config import Config

__version__ = "1.0.0"
__all__ = ["Config"]
