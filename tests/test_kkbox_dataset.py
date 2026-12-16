r"""Loading KKBox (the string-typed path of ``flmnet/data.py``); needs torch and pyarrow.

The torch-free half (registry, ``dataset_C``, the two preprocess functions, the vocabulary check) is
in ``tests/test_kkbox_tables.py``. This file checks four things:

* columns: 13 of the 19 CSV columns, in the order of the BARS ``feature_cols`` (catches: an extra
  column shifts every field)
* PAD / OOV: vocabulary = nk + 2; missing values map to 0 in sequence fields and to OOV elsewhere
  (catches: treating missing values as a category adds 1 to every vocabulary)
* padding rows: padding embeddings stay zero with zero gradient (catches: without the hook the
  padding rows would be trained (FuxiCTR keeps them at zero))
* regression: integer-coded datasets use the same primitives with identical results (catches: a
  change for one dataset breaking another)

All tests use a small synthetic CSV (a few dozen rows), not the real data.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")                                  # noqa: E402
pytest.importorskip("pyarrow")                                        # noqa: E402
import numpy as np                                                    # noqa: E402
import torch.nn as nn                                                 # noqa: E402

from flmnet import datasets as B                                         # noqa: E402
from flmnet import config as CF                                        # noqa: E402
from flmnet import data as D                                           # noqa: E402

#: Header of the synthetic CSV = header of the real KKBox CSV files (19 feature columns + label).
CSV_HEADER = ("label,msno,song_id,source_system_tab,source_screen_name,source_type,city,bd,"
              "gender,registered_via,registration_init_time,expiration_date,song_length,"
              "genre_ids,artist_name,composer,lyricist,language,name,isrc")

#: Row templates: of 24 rows, the first 12 use group A and the last 12 group B, so every value
#: occurs 12 times (>= min_count 10). Group B has missing values in ``source_screen_name``,
#: ``gender``, ``genre_ids``, ``artist_name`` and ``bd``, where PAD and OOV are distinguished.
_A = ("1,u1,s1,my library,Local playlist more,local-library,5,27,female,9,"
      "20110221,20170922,240624,465,444553,c1,l1,3,n1,TWA470326002")
_B = ("0,u1,s1,discover,,local-library,5,0,,9,"
      "20130912,20170912,247911,,,c2,l2,3,n2,USUM71703861")
#: Occurs 4 times (< min_count 10), so this ``msno`` value must map to OOV.
_C = ("1,u2,s1,my library,Local playlist more,local-library,5,27,female,9,"
      "20110221,20170922,240624,465,444553,c1,l1,3,n1,TWA470326002")

#: Vocabularies computed by hand with FuxiCTR 2.x semantics (PAD + values + OOV), in ``feature_cols`` order.
TOY_VOCAB = {
    "msno": 3,                  # u1 (24) kept; u2 (4) < 10 -> OOV
    "song_id": 3,               # s1 only
    "source_system_tab": 4,     # my library(16) + discover(12)
    "source_screen_name": 3,    # "Local playlist more" (16); "" (12) -> OOV
    "source_type": 3,
    "city": 3,
    "gender": 3,                # female (16); "" (12) -> OOV
    "registered_via": 3,
    "language": 3,
    "genre_ids": 3,             # 465 (16); "" (12) -> PAD (sequence field)
    "artist_name": 3,           # 444553 (16); "" (12) -> PAD
    "isrc": 4,                  # TW(16) + US(12)
    "bd": 3,                    # 27 -> "3" (16); 0 -> "" (12) -> OOV
}


def _write_toy_kkbox(tmp_path, n_a=12, n_b=12, n_c=4):
    d = tmp_path / "kkbox_toy"
    d.mkdir()
    rows = [_A] * n_a + [_B] * n_b + [_C] * n_c
    for split in ("train", "valid", "test"):
        (d / f"{split}.csv").write_text(CSV_HEADER + "\n" + "\n".join(rows) + "\n",
                                        encoding="utf-8")
    return str(d), len(rows)


def _toy_cfg(path, rows):
    """``n_train`` is the toy row count, so the vocabulary check (full training split only) is skipped."""
    return CF.Config(world="kkbox", data=path, d=128, n_train=rows, n_test=rows,
                     n_hold=0, blind_test=False)


# ================================================================ columns and shapes
def test_toy_dataset_takes_13_of_19_columns(tmp_path, capsys):
    path, rows = _write_toy_kkbox(tmp_path)
    assert len(D.peek_fields(path)) == 19               # the CSV has 19 feature columns
    d = D.build_csv_dataset(_toy_cfg(path, rows), "cpu")
    assert d.C == 13                                    # C from the field list
    assert len(d.vocab) == 13
    assert d.X["tr"].shape == (rows, 13)
    assert d.n_num == 0 and d.Xnum == {}
    # none of the 6 dropped columns is used (their values c1/l1/n1 occur only there)
    out = capsys.readouterr().out
    assert "vocabulary check skipped" in out             # truncated training split is reported


def test_toy_dataset_vocab_is_pad_plus_real_plus_oov(tmp_path):
    """Vocabulary = nk + 2 and every field matches the hand count (``feature_cols`` order)."""
    path, rows = _write_toy_kkbox(tmp_path)
    d = D.build_csv_dataset(_toy_cfg(path, rows), "cpu")
    want = [TOY_VOCAB[f] for f in B.DATASET_FIELDS["kkbox"]]
    assert list(d.vocab) == want


def test_toy_dataset_field_order_follows_the_yaml(tmp_path):
    """Column $j$ is given by ``DATASET_FIELDS``, not by the CSV header.

    In the CSV header ``bd`` is 7th and ``isrc`` last; in ``feature_cols`` ``bd`` is the last
    field. Only ``source_system_tab`` (field 2) and ``isrc`` (field 11) have two values, so the
    columns with two non-OOV ids fix the order.
    """
    path, rows = _write_toy_kkbox(tmp_path)
    d = D.build_csv_dataset(_toy_cfg(path, rows), "cpu")
    fields = list(B.DATASET_FIELDS["kkbox"])
    assert fields[-1] == "bd" and fields[2] == "source_system_tab"
    X = d.X["tr"].cpu().numpy()
    wide = {fields[j] for j in range(13) if len(np.unique(X[:, j])) >= 2
            and int(d.vocab[j]) == 4}
    assert wide == {"source_system_tab", "isrc"}


# ================================================================ PAD and OOV
def test_na_goes_to_pad_only_in_sequence_fields(tmp_path):
    r"""Missing values (``tokenizer.encode_category`` vs ``encode_sequence``):

    * ``genre_ids`` / ``artist_name`` (``type: sequence`` in the yaml) -> id 0 (PAD);
    * the other 11 fields -> OOV (id = vocab - 1), shared with rare values.
    """
    path, rows = _write_toy_kkbox(tmp_path)
    d = D.build_csv_dataset(_toy_cfg(path, rows), "cpu")
    fields = list(B.DATASET_FIELDS["kkbox"])
    X = d.X["tr"].cpu().numpy()
    nb = 12                                             # rows of group B (with missing values)
    for name in ("genre_ids", "artist_name"):
        j = fields.index(name)
        assert set(X[12:12 + nb, j].tolist()) == {0}    # missing -> PAD
        assert 0 not in X[:12, j].tolist()              # present values never map to PAD
    for name in ("gender", "source_screen_name", "bd"):
        j = fields.index(name)
        oov = int(d.vocab[j]) - 1
        assert set(X[12:12 + nb, j].tolist()) == {oov}  # missing -> OOV
    # the rare value (`msno=u2`, 4 < min_count 10) maps to OOV too
    j = fields.index("msno")
    assert set(X[24:, j].tolist()) == {int(d.vocab[j]) - 1}
    # only those two fields use PAD; all other ids are >= 1
    for j, name in enumerate(fields):
        if name not in B.DATASET_NA_TO_PAD["kkbox"]:
            assert int(X[:, j].min()) >= 1


def test_preprocess_lands_on_isrc_and_bd(tmp_path):
    """``isrc`` keeps the country code (TW, US) and ``bd`` the age bucket ("3" and missing)."""
    path, rows = _write_toy_kkbox(tmp_path)
    d = D.build_csv_dataset(_toy_cfg(path, rows), "cpu")
    fields = list(B.DATASET_FIELDS["kkbox"])
    # `maps` holds the preprocessed tokens
    keys_isrc = set(d.raw_maps[fields.index("isrc")][0])
    keys_bd = set(d.raw_maps[fields.index("bd")][0])
    assert keys_isrc == {"TW", "US"}                    # not the full 12-character ISRC
    assert keys_bd == {"3"}                             # 27 -> bucket 3; 0 -> "" (not in the vocabulary)


def test_three_splits_share_one_map(tmp_path):
    """The maps are built on the training split only and shared by the three splits."""
    path, rows = _write_toy_kkbox(tmp_path)
    d = D.build_csv_dataset(_toy_cfg(path, rows), "cpu")
    a = d.X["tr"].cpu().numpy()
    b = d.X["valid"].cpu().numpy()
    c = d.X["te"].cpu().numpy()
    assert np.array_equal(a, b) and np.array_equal(a, c)   # identical CSV files -> identical ids
    assert d.X["valid"].dtype == torch.int32 and d.X["valid"].device.type == "cpu"


def test_unseen_value_in_valid_falls_to_oov(tmp_path):
    """Unseen values in valid/test map to OOV (no new id)."""
    path, rows = _write_toy_kkbox(tmp_path)
    extra = _A.replace(",u1,", ",u_never_seen,")
    (tmp_path / "kkbox_toy" / "valid.csv").write_text(
        CSV_HEADER + "\n" + "\n".join([_A] * 12 + [_B] * 12 + [extra]) + "\n", encoding="utf-8")
    d = D.build_csv_dataset(_toy_cfg(path, rows), "cpu")
    j = list(B.DATASET_FIELDS["kkbox"]).index("msno")
    assert int(d.X["valid"].cpu().numpy()[-1, j]) == int(d.vocab[j]) - 1


def test_vocab_gate_would_fire_on_a_truncated_full_run(tmp_path):
    """With ``n_train`` at the full size the toy vocabularies cannot match, so the check fails."""
    path, rows = _write_toy_kkbox(tmp_path)
    cfg = _toy_cfg(path, rows)
    cfg.n_train = B.DATASET_ROWS["kkbox"][0]              # pretend the full split was read
    with pytest.raises(ValueError, match="vocabulary check failed"):
        D.build_csv_dataset(cfg, "cpu")


# ================================================================ padding rows stay zero
class _StubTower(nn.Module):
    """A single flat embedding table shaped like ``tower.SingleTower.emb`` (all ``freeze_pad_rows`` uses)."""

    def __init__(self, vocab, d=8):
        super().__init__()
        self.emb = nn.Embedding(int(sum(vocab)), d)
        nn.init.normal_(self.emb.weight, std=1e-3)


def test_freeze_pad_rows_zeroes_and_freezes(tmp_path):
    path, rows = _write_toy_kkbox(tmp_path)
    d = D.build_csv_dataset(_toy_cfg(path, rows), "cpu")
    m = _StubTower(d.vocab)
    # before freezing the padding rows are random, so the check fails
    with pytest.raises(AssertionError, match="are not zero"):
        D.assert_pad_rows_zero(m, d)
    assert D.freeze_pad_rows(m, d) == 13
    assert D.assert_pad_rows_zero(m, d) == 13
    # one backward pass over all of tr (group B hits PAD): padding rows get no gradient
    off = torch.as_tensor(B.pad_rows("kkbox", d.vocab), dtype=torch.long)
    X = d.X["tr"].long() + off
    m2 = _StubTower(d.vocab)                            # control: without freezing the padding rows get a gradient
    m2.emb(X).sum().backward()
    assert float(m2.emb.weight.grad.index_select(0, off).abs().sum()) > 0.0
    m.emb(X).sum().backward()
    assert float(m.emb.weight.grad.index_select(0, off).abs().sum()) == 0.0
    assert D.assert_pad_rows_zero(m, d) == 13
    # one SGD step: padding rows stay zero
    torch.optim.SGD(m.parameters(), lr=1.0).step()
    assert D.assert_pad_rows_zero(m, d) == 13


def test_freeze_pad_rows_is_a_noop_on_other_datasets():
    """Datasets not in ``DATASET_PAD_ROW``: returns 0 and changes nothing."""
    d = D.Data(vocab=[3, 4, 5], world="frappe")
    m = _StubTower(d.vocab)
    before = m.emb.weight.detach().clone()
    assert D.freeze_pad_rows(m, d) == 0
    assert D.assert_pad_rows_zero(m, d) == 0
    assert torch.equal(m.emb.weight.detach(), before)


def test_pad_rows_are_the_towers_offsets(tmp_path):
    """Padding rows use the numbering of ``tower.SingleTower.offset`` (recomputed as in the tower)."""
    path, rows = _write_toy_kkbox(tmp_path)
    d = D.build_csv_dataset(_toy_cfg(path, rows), "cpu")
    off = torch.zeros(len(d.vocab), dtype=torch.long)
    off[1:] = torch.tensor(list(d.vocab)[:-1]).cumsum(0)     # as in SingleTower.__init__
    assert off.tolist() == B.pad_rows("kkbox", d.vocab)


# ================================================================ regression: integer-coded datasets
_OLD_HEADER = "label,f1,f2,f3,f4"
_OLD_ROWS = ["1,7,3,1,0", "0,7,4,1,0", "1,9,3,2,0", "0,7,3,1,1", "1,9,5,2,0", "0,7,4,1,1"]


def _write_old_dataset(tmp_path):
    d = tmp_path / "olddataset"
    d.mkdir()
    for split in ("train", "valid", "test"):
        (d / f"{split}.csv").write_text(_OLD_HEADER + "\n" + "\n".join(_OLD_ROWS) + "\n",
                                        encoding="utf-8")
    return str(d), len(_OLD_ROWS)


def test_int_dataset_is_bitwise_the_old_path(tmp_path, monkeypatch):
    """Integer-coded datasets use ``_read_csv``, ``_fit_maps`` and ``_apply``, and
    ``build_csv_dataset`` gives exactly the result of calling them directly.

    For these datasets ``_str_ctx`` returns ``None``, ``dataset_fields`` returns the CSV header and
    ``dataset_C`` falls back to ``CSV_DATASETS``.
    """
    monkeypatch.setitem(B.CSV_DATASETS, "oldtoy", 4)
    monkeypatch.setitem(B.DATASET_ROWS, "oldtoy", (len(_OLD_ROWS), len(_OLD_ROWS), len(_OLD_ROWS)))
    monkeypatch.setitem(B.DATASET_MIN_COUNT, "oldtoy", 1)
    path, rows = _write_old_dataset(tmp_path)
    assert D._str_ctx("oldtoy", ["f1", "f2", "f3", "f4"]) is None
    cfg = CF.Config(world="oldtoy", data=path, d=10, n_train=rows, n_test=rows,
                    n_hold=0, blind_test=False, C=4, min_count=1)
    d = D.build_csv_dataset(cfg, "cpu")
    # ---- reference: the three primitives called directly ----
    fields = D.peek_fields(path)
    Xr, N, y = D._read_csv(path, "train", fields, rows, 0)
    maps, vocab = D._fit_maps(Xr, 1)
    ref = D._apply(Xr, maps)
    assert N is None
    assert list(d.vocab) == list(vocab)
    assert np.array_equal(d.X["tr"].cpu().numpy(), ref.astype(np.int32))
    assert np.array_equal(d.X["te"].cpu().numpy(), ref.astype(np.int32))
    assert d.C == 4 and d.n_num == 0
    # no PAD on this path: id 0 is a real value
    assert int(d.X["tr"].cpu().numpy().min()) == 0
    assert D.freeze_pad_rows(_StubTower(d.vocab), d) == 0


def test_str_ctx_refuses_pad_without_str_dtype(monkeypatch):
    """Padding rows on an integer-coded dataset raise ``NotImplementedError``."""
    monkeypatch.setattr(D, "DATASET_PAD_ROW", frozenset({"frappe"}))
    with pytest.raises(NotImplementedError, match="padding ids are"):
        D._str_ctx("frappe", ["a", "b"])
