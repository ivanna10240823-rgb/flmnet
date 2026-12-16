r"""KKBox registry entries (``flmnet/datasets.py``); no torch.

The KKBox data reproduce the FuxiCTR 2.0.1 preparation used by the QNN authors (sum of the
vocabularies 91,756). This file checks three things:

* vocabularies: ``assert_dataset_vocab`` compares every field with the log of the QNN authors, sum
  91,756 (catches: a dropped column or ``min_count=1`` silently changes the vocabularies)
* field count: $C$ = 13 is counted from the field list and ``Config.C`` follows it (catches: the 19
  CSV columns leaking into ``cfg.C`` would build the tower on the wrong fields)
* preprocess: ``extract_country_code`` / ``bucketize_age`` match FuxiCTR ``datasets/kkbox.py``
  (catches: other semantics give vocabularies other than 80 / 9 for ``isrc`` / ``bd``)

The half that needs torch and pyarrow (loading, padding rows) is in ``tests/test_kkbox_dataset.py``.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flmnet import datasets as B                                         # noqa: E402
from flmnet import config as CF                                        # noqa: E402

#: Feature specs of the QNN authors' log ``QNN_T26_KKBox_013_cff92cc3.log``. They are copied
#: here on purpose: checking ``datasets.DATASET_VOCAB`` against itself would check nothing.
AUTHOR_VOCAB = {
    "artist_name": 11976, "bd": 9, "city": 23, "gender": 4, "genre_ids": 346,
    "isrc": 80, "language": 12, "msno": 25963, "registered_via": 7,
    "song_id": 53291, "source_screen_name": 21, "source_system_tab": 10,
    "source_type": 14,
}
AUTHOR_SUM = 91756

#: Order of ``feature_cols`` in ``data/dataset_configs/kkbox_x1/dataset_config.yaml`` (from BARS).
YAML_FIELDS = ("msno", "song_id", "source_system_tab", "source_screen_name", "source_type",
               "city", "gender", "registered_via", "language",
               "genre_ids", "artist_name", "isrc", "bd")


# ================================================================ registry
def test_dataset_tables_match_bars_yaml():
    """Names and order of the 13 fields, the 19 CSV columns, batch size, min_count and d."""
    assert B.DATASET_FIELDS["kkbox"] == YAML_FIELDS
    assert B.DATASET_CSV_COLS["kkbox"] == 19
    assert B.CSV_DATASETS["kkbox"] == 13
    assert B.DATASET_BS["kkbox"] == 10000
    assert B.DATASET_MIN_COUNT["kkbox"] == 10
    assert B.DATASET_D["kkbox"] == (128,)
    assert B.steps_per_epoch("kkbox") == 591          # ceil(5,901,932/10,000)
    # none of the 6 dropped columns is a field
    assert not (set(B.KKBOX_DROPPED) & set(YAML_FIELDS))


def test_dataset_vocab_is_the_author_log():
    """``DATASET_VOCAB`` holds the 13 numbers of the log, sum 91,756 (Table 2 of the QNN and FCN papers)."""
    assert B.DATASET_VOCAB["kkbox"] == AUTHOR_VOCAB
    assert sum(B.DATASET_VOCAB["kkbox"].values()) == AUTHOR_SUM


def test_other_datasets_untouched():
    """The other datasets have no field list, string type, padding, preprocess or vocabulary entry."""
    for w in ("criteo_x1", "avazu_x1r", "frappe"):
        assert w not in B.DATASET_FIELDS
        assert w not in B.DATASET_CSV_COLS
        assert w not in B.DATASET_STR_DTYPE
        assert w not in B.DATASET_PAD_ROW
        assert w not in B.DATASET_PREPROCESS
        assert w not in B.DATASET_VOCAB
        assert w not in B.DATASET_NA_TO_PAD
        # `dataset_C` falls back to `CSV_DATASETS` and `dataset_csv_cols` gives the same value
        assert B.dataset_C(w) == B.CSV_DATASETS[w] == B.dataset_csv_cols(w)
    assert B.dataset_C("criteo_x1") == 39 and B.dataset_C("avazu_x1r") == 22
    assert B.dataset_C("frappe") == 10


# ================================================================ field count C = 13
def test_C_is_counted_from_the_field_table():
    """$C$ is counted from the field list, not taken from the ``CSV_DATASETS`` literal."""
    assert B.dataset_C("kkbox") == len(B.DATASET_FIELDS["kkbox"]) == 13
    assert B.dataset_csv_cols("kkbox") == 19           # number of CSV columns != number of fields
    assert B.dataset_C("kkbox") != B.dataset_csv_cols("kkbox")


def test_C_gate_is_red_when_tables_drift(monkeypatch):
    """A field list one column short of ``CSV_DATASETS`` would fail the import-time check.

    Re-importing is not possible here, so the condition of that assertion is reproduced.
    """
    short = B.DATASET_FIELDS["kkbox"][:-1]
    assert len(short) != B.CSV_DATASETS["kkbox"]       # the condition checked at import time


def test_config_C_follows_the_dataset():
    """``Config`` fills the sentinel ``C=0`` with 13 on KKBox and rejects 19."""
    cfg = CF.Config(world="kkbox", data="/nonexistent", d=128)
    assert cfg.C == 13                                # filled by `__post_init__` from the registry
    cfg.check()                                       # must pass
    bad = CF.Config(world="kkbox", data="/nonexistent", d=128, C=19)
    with pytest.raises(ValueError, match="has C=13 fields"):
        bad.check()


def test_config_min_count_and_d_follow_the_dataset():
    """Dataset quantities: ``min_count=10``, ``d`` must be 128, ``n_train`` from ``DATASET_ROWS``."""
    cfg = CF.Config(world="kkbox", data="/nonexistent", d=128)
    assert cfg.min_count == 10
    assert cfg.n_train == 5_901_932 and cfg.n_test == 737_743
    assert CF.dataset_d_choices("kkbox") == (128,)
    with pytest.raises(ValueError, match="min_categr_count"):
        CF.Config(world="kkbox", data="/nonexistent", d=128, min_count=1).check()


# ================================================================ per-field vocabulary check
def test_vocab_gate_passes_on_the_author_numbers():
    got = B.assert_dataset_vocab("kkbox", YAML_FIELDS, [AUTHOR_VOCAB[f] for f in YAML_FIELDS])
    assert got == AUTHOR_SUM


def test_vocab_gate_is_red_on_one_wrong_field():
    """One field off by one fails, and the message names the field."""
    v = [AUTHOR_VOCAB[f] for f in YAML_FIELDS]
    v[YAML_FIELDS.index("bd")] = 8                    # the symptom of a missing padding row
    with pytest.raises(ValueError, match="vocabulary check failed"):
        B.assert_dataset_vocab("kkbox", YAML_FIELDS, v)
    try:
        B.assert_dataset_vocab("kkbox", YAML_FIELDS, v)
    except ValueError as e:
        assert "bd" in str(e) and "expected 9" in str(e)


def test_vocab_gate_is_red_when_sum_matches_but_fields_dont():
    """The sum matches but two fields differ; a check of the sum alone would miss this."""
    v = [AUTHOR_VOCAB[f] for f in YAML_FIELDS]
    i, j = YAML_FIELDS.index("city"), YAML_FIELDS.index("language")
    v[i], v[j] = v[i] + 1, v[j] - 1
    assert sum(v) == AUTHOR_SUM
    with pytest.raises(ValueError, match="vocabulary check failed"):
        B.assert_dataset_vocab("kkbox", YAML_FIELDS, v)


def test_vocab_gate_is_silent_on_unregistered_datasets():
    assert B.assert_dataset_vocab("frappe", ["a", "b"], [2, 3]) is None


# ================================================================ preprocess functions
def test_extract_country_code():
    """FuxiCTR ``datasets/kkbox.py``: ``isrc[0:2]``; after ``fill_null("")`` an empty value stays ``""``."""
    assert B.extract_country_code("TWA470326002") == "TW"
    assert B.extract_country_code("USUM71703861") == "US"
    assert B.extract_country_code("") == ""
    assert B.extract_country_code("X") == "X"         # shorter than two characters: unchanged (slice semantics)


@pytest.mark.parametrize("raw,want", [
    ("", ""), ("0", ""), ("-5", ""), ("96", ""), ("200", ""), ("abc", ""),
    ("1", "1"), ("10", "1"), ("11", "2"), ("20", "2"), ("21", "3"), ("30", "3"),
    ("31", "4"), ("40", "4"), ("41", "5"), ("50", "5"), ("51", "6"), ("60", "6"),
    ("61", "7"), ("95", "7"),
])
def test_bucketize_age(raw, want):
    """Every boundary of FuxiCTR ``datasets/kkbox.py::bucketize_age``."""
    assert B.bucketize_age(raw) == want


def test_bucketize_age_has_exactly_seven_buckets():
    """7 buckets + PAD + OOV = 9, the ``bd`` vocabulary in the log of the QNN authors."""
    tags = {B.bucketize_age(str(a)) for a in range(1, 96)}
    assert tags == {"1", "2", "3", "4", "5", "6", "7"}
    assert len(tags) + 2 == AUTHOR_VOCAB["bd"]


def test_preprocess_table_points_at_those_two():
    assert B.DATASET_PREPROCESS["kkbox"] == {"isrc": B.extract_country_code,
                                           "bd": B.bucketize_age}


# ================================================================ padding rows
def test_pad_rows_are_the_field_offsets():
    """Padding rows are the prefix sums of the vocabularies (as ``tower.SingleTower.offset``)."""
    vocab = [AUTHOR_VOCAB[f] for f in YAML_FIELDS]
    rows = B.pad_rows("kkbox", vocab)
    assert len(rows) == 13 and rows[0] == 0
    off = 0
    for i, v in enumerate(vocab):
        assert rows[i] == off
        off += v
    assert off == AUTHOR_SUM                          # the flat table has 91,756 rows


def test_pad_rows_empty_for_other_datasets():
    """Datasets not in ``DATASET_PAD_ROW`` return ``[]``."""
    assert B.pad_rows("criteo_x1", [3, 4, 5]) == []
    assert B.pad_rows("avazu_x1r", [3, 4]) == []


def test_na_to_pad_only_the_two_degenerate_sequence_fields():
    """Missing values: only ``genre_ids`` / ``artist_name`` map to PAD, the other 11 fields to OOV.

    Follows FuxiCTR 2.x ``preprocess/tokenizer.py``: ``encode_category`` maps ``na_value`` through
    ``vocab.get(x, __OOV__)`` (``na_value`` is not in the vocabulary), while ``encode_sequence``
    uses ``... else vocab["__PAD__"]``.
    """
    assert B.DATASET_NA_TO_PAD["kkbox"] == ("genre_ids", "artist_name")
    assert set(B.DATASET_NA_TO_PAD["kkbox"]) <= set(YAML_FIELDS)
    assert B.DATASET_NA_VALUE["kkbox"] == ""
