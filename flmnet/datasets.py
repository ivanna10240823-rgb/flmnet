r"""Dataset registry: the fixed facts of each supported dataset (torch-free).

This module imports neither torch nor any other module of the package, so that ``config`` can use
it without torch. ``flmnet.data`` re-exports its tables.

All values are properties of the datasets (BARS / FuxiCTR settings and row counts); they are not
hyper-parameters. Dataset names (``world``) are the keys of ``CSV_DATASETS``.
"""
from __future__ import annotations

import math

# ---------------------------------------------------------------- CSV datasets
# A dataset is a directory with train/valid/test.csv and a label column. Unless ``DATASET_FIELDS``
# lists the fields, every column except the label is a field, in header order.
#
# The value is the number of fields C; ``data.build_csv_dataset`` rejects CSV files that do not
# match it.
CSV_DATASETS = {
    # BARS Criteo_x1 with I1-I13 as numeric fields (dataset_config.yaml `type: numeric`;
    # FuxiCTR embeds each with nn.Linear(1, d, bias=False)).
    "criteo_x1": 39,
    # BARS Avazu_x1 (feat_1..feat_22) re-split by data/build_avazu_x1r.py: the training split is
    # unchanged; the original validation and test splits are pooled, permuted with
    # default_rng(20260929) and split again with the original sizes.
    "avazu_x1r": 22,
    # KKBox_x1: 13 fields from 19 CSV columns (the remaining 6 columns are not features in the
    # BARS dataset_config.yaml). The CSV column count is in DATASET_CSV_COLS.
    "kkbox": 13,
    "frappe": 10,   # BARS Frappe_x1
    # MovieLens-1M with 7 fields (ML_1M_7_x1 of the QNN repository): 6 categorical fields and the
    # multi-valued field Genres (split on "^", at most 5 tokens, mean over non-padding slots; see
    # DATASET_SEQ). X therefore has 6 + 5 = 11 columns, pooled into 7 fields.
    "ml1m": 7,
}
LABEL = "label"

#: Number of leading numeric fields in the header order (the remaining fields are categorical).
#: Missing datasets have none. Also the source of the numeric shape check in ``SingleTower``.
NUMERIC_HEAD = {"criteo_x1": 13}

#: Second moment $\mathbb E[x^2]$ of the numeric fields, pooled over all numeric cells of the
#: training split (Criteo_x1: 33,003,326 rows x 13 fields, no missing values, values in [0, 1];
#: mean 0.125523, std 0.219576). It is a dataset constant used by ``tower.factory_q0``
#: for the expected initial scale; a dataset with numeric fields must be listed here.
NUMERIC_EX2 = {"criteo_x1": 0.0639695}


# ---------------------------------------------------------------- sizes and benchmark settings
#: Dataset -> (n_train, n_valid, n_test), the full row counts of the three CSV files.
#: Used to fill ``Config.n_train`` / ``n_test`` and to compute steps per epoch.
DATASET_ROWS = {
    "criteo_x1":   (33_003_326, 8_250_124, 4_587_167),
    # Same counts as Avazu_x1: only the content of the validation and test splits differs.
    "avazu_x1r":   (28_300_276, 4_042_897, 8_085_794),
    "frappe":      (   202_027,    57_722,    28_860),
    "kkbox":       ( 5_901_932,   737_743,   737_743),
    # Ratings other than 3, permuted with default_rng(2024) and split 80/10/10 (data/build_ml1m.py).
    "ml1m":        (   591_209,    73_901,    73_902),
}

#: Dataset -> benchmark batch size (BARS DNN logs; 10000 on KKBox; QNN logs for MovieLens-1M).
#: Used for steps per epoch and as the default batch size (``protocol.assert_dataset_bs``).
DATASET_BS = {
    "criteo_x1": 4096,
    "avazu_x1r": 4096,
    "frappe": 4096,
    "kkbox": 10000,
    "ml1m": 4096,
}

#: Dataset -> ``min_categr_count`` of the BARS dataset_config.yaml (values seen fewer times in the
#: training split are mapped to the OOV id).
DATASET_MIN_COUNT = {
    "criteo_x1": 1,
    "avazu_x1r": 1,
    "frappe": 1,
    "kkbox": 10,
    "ml1m": 1,          # ML_1M_7_x1 of the QNN repository
}

#: Dataset -> allowed embedding dimensions d (the first is the benchmark value).
DATASET_D = {
    "criteo_x1": (10, 20),
    "avazu_x1r": (10,),
    "frappe": (10,),
    "kkbox": (128,),
    "ml1m": (16,),
}


# ---------------------------------------------------------------- string-typed datasets
# KKBox_x1 follows the FuxiCTR 2.0.1 dataset used by the QNN authors (sum of vocabularies 91,756);
# MovieLens-1M follows ML_1M_7_x1. The tables below define these datasets.

#: Dataset -> number of feature columns in its CSV (default: the number of fields). Only used by
#: the header check in ``data.build_csv_dataset``.
DATASET_CSV_COLS = {"kkbox": 19}

#: Dataset -> field names in field order (must have ``CSV_DATASETS[world]`` entries). Unlisted
#: datasets use all CSV columns. The order follows ``feature_cols`` of the dataset_config.yaml.
DATASET_FIELDS = {
    "kkbox": ("msno", "song_id", "source_system_tab", "source_screen_name",
              "source_type", "city", "gender", "registered_via", "language",
              "genre_ids", "artist_name", "isrc", "bd"),
    # Order of ML_1M_7_x1 feature_cols (the CSV header order without Label).
    "ml1m": ("UserID", "Gender", "Age", "Occupation", "MovieID", "Release", "Genres"),
}

#: Dataset -> label column name (default ``LABEL``); read by the string-typed path only.
DATASET_LABEL = {"ml1m": "Label"}

#: KKBox columns that are not features (for reference only).
KKBOX_DROPPED = ("registration_init_time", "expiration_date", "song_length",
                 "composer", "lyricist", "name")

#: Datasets read with all columns as strings (FuxiCTR ``dtype: str``); ``""`` is the missing value.
#: Other datasets are read as int64.
DATASET_STR_DTYPE = frozenset({"kkbox",
                             "ml1m"})

#: Missing-value literal (the FuxiCTR default for ``dtype: str``).
DATASET_NA_VALUE = {"kkbox": "", "ml1m": ""}


def extract_country_code(v):
    r"""``isrc`` -> its first two characters (FuxiCTR ``datasets/kkbox.py::extract_country_code``).

    Missing values are filled with ``""`` before this function runs, and ``""[0:2]`` is ``""``.
    """
    return v[0:2]


def bucketize_age(v):
    r"""``bd`` (age) -> one of 7 buckets ``"1"``..``"7"``; out-of-range and missing values -> ``""``.

    Same buckets as FuxiCTR ``datasets/kkbox.py::bucketize_age`` (age < 1 or > 95 -> ``""``,
    <= 10 -> "1", <= 20 -> "2", ..., <= 60 -> "6", otherwise "7"). Missing values arrive as ``""``
    (filled before preprocessing) and stay ``""``; the resulting vocabulary of ``bd`` is
    7 + PAD + OOV = 9.
    """
    if v == "":
        return ""
    try:
        age = float(v)
    except (TypeError, ValueError):
        return ""
    if age < 1 or age > 95:
        return ""
    if age <= 10:
        return "1"
    if age <= 20:
        return "2"
    if age <= 30:
        return "3"
    if age <= 40:
        return "4"
    if age <= 50:
        return "5"
    if age <= 60:
        return "6"
    return "7"


#: Dataset -> {field: transform applied before building the vocabulary} (FuxiCTR ``preprocess``).
DATASET_PREPROCESS = {
    "kkbox": {"isrc": extract_country_code, "bd": bucketize_age},
}

#: Datasets that reserve id 0 of every field for padding (FuxiCTR ``padding_idx=0``).
#: Listed datasets use ids 0 = PAD, 1..n = values by decreasing frequency, n+1 = OOV (vocabulary
#: n + 2); the other datasets use 0..n-1 = values and n = OOV (vocabulary n + 1). The mean pooling
#: of multi-valued fields needs the padding row.
DATASET_PAD_ROW = frozenset({"kkbox", "ml1m"})

#: Dataset -> fields whose missing value maps to PAD instead of OOV.
#:
#: FuxiCTR 2.x maps a missing categorical value to OOV (the missing value is excluded from the
#: vocabulary) but a missing token of a sequence field to PAD. On KKBox, ``genre_ids`` and
#: ``artist_name`` are declared as sequence fields (with the default splitter each value is a single
#: token), so only these two use PAD.
DATASET_NA_TO_PAD = {"kkbox": ("genre_ids", "artist_name"),
                   "ml1m": ("Genres",)}

#: Dataset -> {field: vocabulary size including PAD and OOV}, checked after building the dataset.
#:
#: KKBox: from the feature specs in the QNN authors' log (sum 91,756, as in Table 2 of the QNN and
#: FCN papers). MovieLens-1M: from the QNN log, except MovieID, which depends on the split
#: (3,639 movies in our training split -> 3,641); sum 9,749.
DATASET_VOCAB = {
    "kkbox": {
        "msno": 25963, "song_id": 53291, "source_system_tab": 10,
        "source_screen_name": 21, "source_type": 14, "city": 23, "gender": 4,
        "registered_via": 7, "language": 12, "genre_ids": 346,
        "artist_name": 11976, "isrc": 80, "bd": 9,
    },
    "ml1m": {
        "UserID": 6042, "Gender": 4, "Age": 9, "Occupation": 23,
        "MovieID": 3641, "Release": 10, "Genres": 20,
    },
}


#: Dataset -> {multi-valued field: (splitter, number of slots s)}.
#:
#: A multi-valued field (FuxiCTR ``type: sequence``) is split on the splitter, the first s tokens are
#: kept and missing slots are padded; its embedding is the mean over non-padding slots
#: (``tower.SingleTower.embed``). For ML_1M_7_x1: splitter ``^``, max_len 5, padding and truncation
#: ``post`` (the FuxiCTR default), so the first 5 genres are kept. The vocabulary counts all tokens.
DATASET_SEQ = {"ml1m": {"Genres": ("^", 5)}}


def dataset_seq(world):
    """Dataset -> ``{multi-valued field: (splitter, slots)}`` (empty if none)."""
    return dict(DATASET_SEQ.get(str(world), {}))


def dataset_slots(world):
    r"""Dataset -> slots per field $(s_1,\dots,s_C)$ (1 for ordinary fields), or ``None`` if the
    dataset has no multi-valued field. Computed from ``DATASET_FIELDS`` and ``DATASET_SEQ``."""
    w = str(world)
    seq = DATASET_SEQ.get(w)
    if not seq:
        return None
    return tuple(int(seq[f][1]) if f in seq else 1 for f in DATASET_FIELDS[w])


def dataset_x_cols(world):
    r"""Dataset -> number of columns of ``X`` ($\sum_f s_f$; 11 on MovieLens-1M), or ``None``."""
    s = dataset_slots(world)
    return None if s is None else int(sum(s))


def dataset_C(world):
    r"""Dataset -> number of fields C (``len(DATASET_FIELDS[world])`` if listed, else ``CSV_DATASETS``)."""
    w = str(world)
    if w in DATASET_FIELDS:
        return len(DATASET_FIELDS[w])
    if w in CSV_DATASETS:
        return int(CSV_DATASETS[w])
    raise KeyError(f"dataset {w!r} is not listed in datasets.CSV_DATASETS")


def dataset_csv_cols(world):
    """Dataset -> number of feature columns in its CSV (default: C); ``None`` if unlisted."""
    w = str(world)
    if w in DATASET_CSV_COLS:
        return int(DATASET_CSV_COLS[w])
    return int(CSV_DATASETS[w]) if w in CSV_DATASETS else None


def dataset_label(world):
    """Dataset -> label column name."""
    return DATASET_LABEL.get(str(world), LABEL)


def dataset_fields(world, csv_fields):
    r"""CSV header columns -> the field columns of the dataset, in field order.

    Datasets without ``DATASET_FIELDS`` use all columns unchanged.
    """
    w = str(world)
    want = DATASET_FIELDS.get(w)
    if want is None:
        return list(csv_fields)
    miss = [c for c in want if c not in set(csv_fields)]
    if miss:
        raise ValueError(
            f"dataset {w!r}: fields {miss} are not in the CSV header ({list(csv_fields)[:8]}...); "
            f"wrong CSV version or wrong datasets.DATASET_FIELDS")
    return list(want)


def assert_dataset_vocab(world, fields, vocab):
    r"""Compare the per-field vocabulary sizes with ``DATASET_VOCAB`` (unlisted datasets: no check).

    Every field is compared, not only the sum; returns the expected sum.
    """
    w = str(world)
    want = DATASET_VOCAB.get(w)
    if want is None:
        return None
    got = dict(zip([str(f) for f in fields], [int(v) for v in vocab]))
    if len(got) != len(want):
        raise ValueError(
            f"vocabulary check failed: dataset {w!r} lists {len(want)} fields, "
            f"the build produced {len(got)} (fields={list(fields)})")
    bad = {k: (got.get(k), want[k]) for k in want if got.get(k) != want[k]}
    if bad:
        raise ValueError(
            f"vocabulary check failed for dataset {w!r}: "
            + "; ".join(f"{k}: built {g}, expected {e}" for k, (g, e) in sorted(bad.items()))
            + f" (sum built {sum(got.values()):,}, expected {sum(want.values()):,})")
    return sum(want.values())


def pad_rows(world, vocab):
    r"""Rows of the padding ids in the flat embedding table (the per-field offsets).

    Returns ``[]`` for datasets without ``DATASET_PAD_ROW``. The offsets are the prefix sums of the
    vocabulary sizes, the same numbering as ``tower.SingleTower.offset``.
    """
    if str(world) not in DATASET_PAD_ROW:
        return []
    out, off = [], 0
    for v in vocab:
        out.append(int(off))
        off += int(v)
    return out


# ---- consistency checks at import time
for _w, _cols in DATASET_FIELDS.items():
    if _w not in CSV_DATASETS:
        raise AssertionError(f"DATASET_FIELDS lists {_w!r}, which is missing from CSV_DATASETS")
    if len(_cols) != int(CSV_DATASETS[_w]):
        raise AssertionError(
            f"dataset {_w!r}: CSV_DATASETS gives C={int(CSV_DATASETS[_w])}, "
            f"DATASET_FIELDS lists {len(_cols)} fields")
    if len(set(_cols)) != len(_cols):
        raise AssertionError(f"dataset {_w!r}: duplicate names in DATASET_FIELDS")
    _v = DATASET_VOCAB.get(_w)
    if _v is not None and sorted(_v) != sorted(_cols):
        raise AssertionError(
            f"dataset {_w!r}: DATASET_VOCAB keys differ from DATASET_FIELDS")
    for _f in DATASET_NA_TO_PAD.get(_w, ()):
        if _f not in _cols:
            raise AssertionError(f"dataset {_w!r}: {_f!r} in DATASET_NA_TO_PAD is not a field")
    for _f in DATASET_PREPROCESS.get(_w, {}):
        if _f not in _cols:
            raise AssertionError(f"dataset {_w!r}: {_f!r} in DATASET_PREPROCESS is not a field")
# The label table is read by the string-typed path only.
for _w in set(DATASET_LABEL):
    if _w not in DATASET_STR_DTYPE or _w not in DATASET_FIELDS:
        raise AssertionError(
            f"dataset {_w!r} is in DATASET_LABEL but is not a string-typed dataset with DATASET_FIELDS")
for _w, _cols in DATASET_FIELDS.items():
    if _w in DATASET_CSV_COLS and len(_cols) > int(DATASET_CSV_COLS[_w]):
        raise AssertionError(
            f"dataset {_w!r}: {len(_cols)} fields but DATASET_CSV_COLS gives {DATASET_CSV_COLS[_w]} columns")
# Multi-valued fields are only implemented for string-typed datasets with padding rows and no
# numeric fields.
for _w, _seq in DATASET_SEQ.items():
    if _w not in DATASET_FIELDS or _w not in DATASET_STR_DTYPE or _w not in DATASET_PAD_ROW:
        raise AssertionError(
            f"dataset {_w!r} is in DATASET_SEQ but is not a string-typed dataset with DATASET_FIELDS "
            f"and padding rows")
    if int(NUMERIC_HEAD.get(_w, 0)):
        raise AssertionError(f"dataset {_w!r}: multi-valued and numeric fields together are not supported")
    for _f, (_sp, _s) in _seq.items():
        if _f not in DATASET_FIELDS[_w]:
            raise AssertionError(f"dataset {_w!r}: {_f!r} in DATASET_SEQ is not a field")
        if not (isinstance(_sp, str) and _sp) or int(_s) < 2:
            raise AssertionError(f"dataset {_w!r}, field {_f!r}: need a non-empty splitter and >= 2 slots, "
                                 f"got {(_sp, _s)}")
        if _f in DATASET_PREPROCESS.get(_w, {}):
            raise AssertionError(f"dataset {_w!r}: multi-valued field {_f!r} cannot have a preprocess step")
        if _f not in DATASET_NA_TO_PAD.get(_w, ()):
            raise AssertionError(
                f"dataset {_w!r}: multi-valued field {_f!r} must be listed in DATASET_NA_TO_PAD"
                f" (FuxiCTR maps a missing token to PAD)")
del _w, _cols


def steps_per_epoch(world):
    r"""Optimizer steps per epoch $\lceil n_{\rm train}/\text{bs}\rceil$ at the benchmark batch size
    (Criteo: 8,058)."""
    w = str(world)
    if w not in DATASET_ROWS or w not in DATASET_BS:
        raise KeyError(f"dataset {w!r} is not listed in DATASET_ROWS/DATASET_BS")
    return int(math.ceil(DATASET_ROWS[w][0] / DATASET_BS[w]))
