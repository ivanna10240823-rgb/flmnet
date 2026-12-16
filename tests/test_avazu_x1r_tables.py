r"""Registry entries of ``avazu_x1r`` (Avazu_x1 with re-split validation and test data); no torch.

The training split of Avazu_x1 is unchanged, the pooled validation and test rows are re-split at
random into parts of the original sizes, and the fields and encoding are identical. The registry
therefore carries the Avazu_x1 values; only the file contents (md5) differ.
"""
import math

from flmnet import datasets as B
from flmnet import protocol as P


def test_x1r_registered_with_the_x1_values():
    assert B.CSV_DATASETS["avazu_x1r"] == 22
    assert B.dataset_C("avazu_x1r") == 22
    # the row counts are those of Avazu_x1
    assert B.DATASET_ROWS["avazu_x1r"] == (28_300_276, 4_042_897, 8_085_794)
    assert B.DATASET_BS["avazu_x1r"] == 4096
    assert B.DATASET_MIN_COUNT["avazu_x1r"] == 1
    assert B.DATASET_D["avazu_x1r"] == (10,)


def test_x1r_same_steps_per_epoch_as_x1():
    # same training split -> same steps per epoch, cosine budget and EMA horizon
    assert B.steps_per_epoch("avazu_x1r") == 6910
    assert P.dataset_spe("avazu_x1r") == math.ceil(28_300_276 / 4096) == 6910


def test_x1r_takes_the_int_path():
    # integer-coded like Avazu_x1: not registered as string-typed, padded, or with vocabularies
    for tab in (B.DATASET_STR_DTYPE, B.DATASET_PAD_ROW, B.DATASET_FIELDS, B.DATASET_LABEL, B.DATASET_VOCAB,
                B.DATASET_NA_VALUE, B.DATASET_PREPROCESS, B.NUMERIC_HEAD):
        assert "avazu_x1r" not in tab
    assert B.dataset_csv_cols("avazu_x1r") == 22
    assert B.dataset_label("avazu_x1r") == B.LABEL
