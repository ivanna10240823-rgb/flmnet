r"""Edge cases of ``_auc``: a single-class sample gives ``nan``, not 0.5.

A default of 0.5 would look like "the model learned nothing" when the AUC is in fact undefined.
"""
import math

import numpy as np
import pytest

pytest.importorskip("sklearn")
from flmnet.metrics import _auc  # noqa: E402


def test_perfect_separation():
    assert _auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_reversed_is_zero():
    assert _auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0


@pytest.mark.parametrize("y", [[0, 0, 0], [1, 1, 1]])
def test_single_class_is_nan_not_half(y):
    assert math.isnan(_auc(y, [0.3, 0.5, 0.7]))


def test_accepts_numpy_and_list_alike():
    y, p = [0, 1, 0, 1], [0.2, 0.7, 0.4, 0.9]
    assert _auc(y, p) == _auc(np.array(y), np.array(p))
