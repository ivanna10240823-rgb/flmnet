r"""Registry entries and multi-valued field shapes of MovieLens-1M; no torch.

The seven-field ML_1M_7_x1 layout of QNN (KDD 2025): C = 7, and the seventh field, Genres, is the
mean over at most 5 tokens, so ``X`` has 6 + 5 = 11 columns.

* constants: C, field order, label, batch size, min_count, d, row counts, steps per epoch,
  vocabularies
* slots: ``dataset_slots`` / ``dataset_x_cols`` computed from the registry equal (1 x 6, 5) / 11;
  ``None`` elsewhere
* config: the ``max_len`` family is in ``config._NO_STRUCT_FIELDS`` and not a ``Config`` field
* import-time checks: registry errors (misspelled field, missing NA -> PAD, non-string dataset)
  raise

The torch half (parsing, truncation, padding excluded from the mean, the tower) is in
``tests/test_ml1m_dataset.py``.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flmnet import datasets as B                                         # noqa: E402
from flmnet import config as CF                                        # noqa: E402

#: Structural facts of the dataset, written out here instead of being read from the code.
DOC_C = 7
DOC_SEQ_FIELD_POS = 6          # seventh field (index 6)
DOC_SEQ_SLOTS = 5


def test_dataset_constants():
    w = "ml1m"
    assert B.CSV_DATASETS[w] == DOC_C and B.dataset_C(w) == DOC_C
    assert B.DATASET_FIELDS[w] == ("UserID", "Gender", "Age", "Occupation", "MovieID",
                                 "Release", "Genres")
    assert B.dataset_label(w) == "Label"
    assert B.dataset_csv_cols(w) == 7          # 7 feature columns = number of fields (no DATASET_CSV_COLS entry)
    assert B.DATASET_BS[w] == 4096 and B.DATASET_MIN_COUNT[w] == 1 and B.DATASET_D[w] == (16,)
    assert B.DATASET_ROWS[w] == (591_209, 73_901, 73_902)
    assert B.steps_per_epoch(w) == 145                 # ceil(591,209/4,096)
    assert w in B.DATASET_STR_DTYPE and w in B.DATASET_PAD_ROW
    assert B.DATASET_NA_VALUE[w] == ""
    v = B.DATASET_VOCAB[w]
    # as in the log of the QNN authors (including PAD and OOV); MovieID is measured on our split
    assert (v["UserID"], v["Gender"], v["Age"], v["Occupation"], v["Release"], v["Genres"]) \
        == (6042, 4, 9, 23, 10, 20)
    assert v["MovieID"] == 3641
    assert sum(v.values()) == 9749
    assert B.assert_dataset_vocab(w, B.DATASET_FIELDS[w], [v[f] for f in B.DATASET_FIELDS[w]]) == 9749
    bad = [v[f] for f in B.DATASET_FIELDS[w]]
    bad[4] = 3643                                      # MovieID count of the QNN split: must fail
    with pytest.raises(ValueError, match="MovieID: built 3643, expected 3641"):
        B.assert_dataset_vocab(w, B.DATASET_FIELDS[w], bad)


def test_slots_come_from_the_doc_facts():
    """The slot table computed from ``DATASET_FIELDS`` and ``DATASET_SEQ`` matches the dataset facts."""
    s = B.dataset_slots("ml1m")
    want = tuple(DOC_SEQ_SLOTS if j == DOC_SEQ_FIELD_POS else 1 for j in range(DOC_C))
    assert s == want == (1, 1, 1, 1, 1, 1, 5)
    assert B.dataset_x_cols("ml1m") == (DOC_C - 1) + DOC_SEQ_SLOTS == 11
    assert B.dataset_seq("ml1m") == {"Genres": ("^", 5)}
    assert B.DATASET_FIELDS["ml1m"][DOC_SEQ_FIELD_POS] == "Genres"
    # no other dataset has multi-valued fields
    for w in B.CSV_DATASETS:
        if w != "ml1m":
            assert B.dataset_slots(w) is None and B.dataset_x_cols(w) is None and B.dataset_seq(w) == {}


def test_seq_field_registered_consistently():
    assert "Genres" in B.DATASET_NA_TO_PAD["ml1m"]       # FuxiCTR encode_sequence: empty token -> PAD
    assert B.NUMERIC_HEAD.get("ml1m", 0) == 0
    assert "Genres" not in B.DATASET_PREPROCESS.get("ml1m", {})


def test_no_struct_config_fields():
    for k in ("max_len", "seq_len", "n_slots", "slots", "x_cols"):
        assert k in CF._NO_STRUCT_FIELDS
    names = {f.name for f in CF.fields(CF.Config)}
    assert not (names & set(CF._NO_STRUCT_FIELDS))


def test_config_fills_dataset_quantities():
    c = CF.Config(world="ml1m", d=16, blind_test=True)
    assert c.C == 7 and c.n_train == 591_209 and c.min_count == 1
    assert CF.dataset_d_choices("ml1m") == (16,)
    with pytest.raises(ValueError, match="C=8"):
        CF.Config(world="ml1m", d=16, C=8, blind_test=True).check()


def _exec_datasets_with(old, new):
    src = open(B.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, old
    ns = {"__name__": "datasets_redcheck"}
    exec(compile(src.replace(old, new), "datasets_redcheck", "exec"), ns)
    return ns


def test_import_time_gate_is_green_as_shipped():
    ns = _exec_datasets_with('DATASET_SEQ = {"ml1m": {"Genres": ("^", 5)}}',
                           'DATASET_SEQ = {"ml1m": {"Genres": ("^", 5)}}')
    assert ns["dataset_x_cols"]("ml1m") == 11


@pytest.mark.parametrize("old,new,msg", [
    # misspelled field name
    ('DATASET_SEQ = {"ml1m": {"Genres": ("^", 5)}}', 'DATASET_SEQ = {"ml1m": {"Genre": ("^", 5)}}',
     "in DATASET_SEQ is not a field"),
    # fewer than 2 slots (not a multi-valued field)
    ('DATASET_SEQ = {"ml1m": {"Genres": ("^", 5)}}', 'DATASET_SEQ = {"ml1m": {"Genres": ("^", 1)}}',
     ">= 2 slots"),
    # registered on a dataset that is not string-typed
    ('DATASET_SEQ = {"ml1m": {"Genres": ("^", 5)}}',
     'DATASET_SEQ = {"ml1m": {"Genres": ("^", 5)}, "frappe": {"x": ("^", 3)}}',
     "not a string-typed dataset"),
    # multi-valued field without NA -> PAD
    ('                   "ml1m": ("Genres",)}', '                   }', "DATASET_NA_TO_PAD"),
])
def test_import_time_gate_goes_red(old, new, msg):
    with pytest.raises(AssertionError, match=msg):
        _exec_datasets_with(old, new)
