r"""Metrics: AUC."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _auc(y, p):
    """AUC; ``nan`` when only one class is present (no default of 0.5)."""
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")

