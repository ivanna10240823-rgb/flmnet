r"""Loading MovieLens-1M and mean pooling of the multi-valued field; needs torch and pyarrow.

The torch-free half (registry, slots, config, import-time checks) is in
``tests/test_ml1m_tables.py``.

* parsing: ``Genres`` split on ``^`` into 5 slots; PAD = 0, OOV = nk + 1; ``X`` has shape ``(n,
  11)``
* truncation: beyond 5 tokens the first 5 are kept (FuxiCTR 2.0.1 default ``padding="post"``, hence
  ``truncating="post"``); truncated tokens still count for the vocabulary
* reference: ``data._encode_seq_col`` equals a line-by-line transcription of FuxiCTR 2.0.1
  ``Tokenizer.encode_sequence`` + ``pad_sequences``
* pooling: mean over non-PAD slots; a nonzero PAD row is still excluded; all PAD gives zero; with
  zero PAD rows it equals FuxiCTR ``MaskedAveragePooling``
* shape checks: wrong column count, changed slot table or changed offsets raise; other
  datasets are unchanged
* end to end: ``retrain_seeds`` runs two epochs on synthetic MovieLens-1M data with all checks
  passing

FuxiCTR 2.0.1 sources (the wheel from ``pip download fuxictr==2.0.1``, sha256 ``de9429fa...``):
`fuxictr/preprocess/feature_processor.py:242`(``padding = col.get("padding", "post")``),
`fuxictr/preprocess/utils.py:119-129`(``encode_sequence``), ``:160-168`` (``count_tokens``),
``:196-221`` (``pad_sequences``), ``fuxictr/pytorch/layers/pooling.py:22-31`` (``MaskedAveragePooling``).
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")                                  # noqa: E402
pa = pytest.importorskip("pyarrow")                                   # noqa: E402
import numpy as np                                                    # noqa: E402

from flmnet import datasets as B                                         # noqa: E402
from flmnet import config as CF                                        # noqa: E402
from flmnet import data as D                                           # noqa: E402
from flmnet.tower import SingleTower                                   # noqa: E402

HEADER = "Label,UserID,Gender,Age,Occupation,MovieID,Release,Genres"
_VARIANT = "src=glob,init=author,flocal=1"
G = D.dataset_slots("ml1m")                     # (1,1,1,1,1,1,5)


# ================================================================ FuxiCTR 2.0.1 transcription (reference)
def _fx201_pad_sequences(sequences, maxlen, value, padding, truncating):
    """Transcription of ``fuxictr/preprocess/utils.py:196-221`` (int64 instead of int32; same values)."""
    arr = np.full((len(sequences), maxlen), value, dtype=np.int64)
    for idx, x in enumerate(sequences):
        if len(x) == 0:
            continue
        trunc = x[-maxlen:] if truncating == "pre" else x[:maxlen]
        trunc = np.asarray(trunc, dtype=np.int64)
        if padding == "pre":
            arr[idx, -len(trunc):] = trunc
        else:
            arr[idx, :len(trunc)] = trunc
    return arr


def _fx201_encode_sequence(texts, vocab, splitter, max_len, na_value="", padding="post"):
    """``utils.py:119-129``; ``padding`` defaults to ``"post"`` (``feature_processor.py:242``;
    the QNN yaml sets none)."""
    seqs = []
    for text in texts:
        if text is None or text == "":
            seqs.append([])
        else:
            seqs.append([vocab.get(x, vocab["__OOV__"]) if x != na_value else vocab["__PAD__"]
                         for x in text.split(splitter)])
    return _fx201_pad_sequences(seqs, max_len, vocab["__PAD__"], padding, padding)


# ================================================================ synthetic data
_GEN = [
    "Drama", "Drama^War", "Comedy^Drama^Romance", "Action^Adventure^Comedy^Drama^War",
    # 6 tokens: the 6th, `Western`, occurs only here, so it is in the vocabulary but truncated from this row
    "Action^Adventure^Comedy^Drama^Romance^Western",
    "Comedy", "Drama", "Action^Drama", "Comedy^Romance", "War",
]


def _row(i, gen, uid=None, mid=None):
    return ",".join([str(i % 2), uid or f"u{i % 3}", "MF"[i % 2], "25", "4", mid or f"m{i % 4}",
                     "1990", gen])


def _write_toy(tmp_path):
    d = tmp_path / "ml1m_toy"
    d.mkdir()
    tr = [_row(i, g) for i, g in enumerate(_GEN)]
    # valid: unseen genre (OOV), empty cell (all PAD), empty token in the middle (PAD), unseen UserID
    va = tr[:3] + [_row(90, "SciFi"), _row(91, ""), _row(92, "Drama^^War"),
                   _row(93, "Drama", uid="uNEW")]
    for split, rr in (("train", tr), ("valid", va), ("test", va)):
        (d / f"{split}.csv").write_text(HEADER + "\n" + "\n".join(rr) + "\n", encoding="utf-8")
    return str(d), len(tr), len(va)


def _cfg(path, rows, **kw):
    return CF.Config(world="ml1m", data=path, d=16, n_train=rows, n_test=rows,
                     n_hold=0, blind_test=False, **kw)


def _tok(d, j):
    keys, ids, _ = d.raw_maps[j]
    return {i: k for k, i in zip(keys, ids)}


def test_toy_dataset_shape_and_vocab(tmp_path, capsys):
    path, n, nv = _write_toy(tmp_path)
    d = D.build_csv_dataset(_cfg(path, n), "cpu")
    out = capsys.readouterr().out
    assert d.C == 7 and len(d.vocab) == 7                     # C = 7 fields (not 11 columns)
    assert d.X["tr"].shape == (n, 11) and d.X["valid"].shape == (nv, 11) and d.X["te"].shape == (nv, 11)
    assert "X has 11 columns" in out
    assert "vocabulary check skipped" in out
    # Genres vocabulary = 7 genres (including the truncated Western) + PAD + OOV
    assert d.vocab[6] == 7 + 2
    assert "Western" in _tok(d, 6).values()
    assert d.y["tr"].tolist() == [float(i % 2) for i in range(n)]


def test_truncation_keeps_first_five(tmp_path):
    path, n, _ = _write_toy(tmp_path)
    d = D.build_csv_dataset(_cfg(path, n), "cpu")
    t = _tok(d, 6)
    X = d.X["tr"].numpy()
    dec = lambda i: [t[int(v)] if v else "PAD" for v in X[i, 6:11]]      # noqa: E731
    assert dec(4) == ["Action", "Adventure", "Comedy", "Drama", "Romance"]   # tail dropped: no Western
    assert dec(3) == ["Action", "Adventure", "Comedy", "Drama", "War"]
    assert dec(1) == ["Drama", "War", "PAD", "PAD", "PAD"]                  # padded at the end
    assert dec(0) == ["Drama", "PAD", "PAD", "PAD", "PAD"]
    # ordinary fields: one id per column, starting at 1 (0 = PAD does not occur)
    assert int(X[:, :6].min()) >= 1


def test_valid_oov_empty_and_inner_empty(tmp_path):
    path, n, _ = _write_toy(tmp_path)
    d = D.build_csv_dataset(_cfg(path, n), "cpu")
    Xv = d.X["valid"].numpy()
    oov = d.vocab[6] - 1
    t = _tok(d, 6)
    assert Xv[3, 6:11].tolist() == [oov, 0, 0, 0, 0]                  # unseen genre -> OOV (a real slot)
    assert Xv[4, 6:11].tolist() == [0, 0, 0, 0, 0]                    # empty cell -> all PAD
    row = Xv[5, 6:11].tolist()                                         # "Drama^^War"
    assert [t.get(v, "PAD") if v else "PAD" for v in row] == ["Drama", "PAD", "War", "PAD", "PAD"]
    assert Xv[6, 0] == d.vocab[0] - 1                                  # unseen UserID -> OOV


def test_encode_is_fuxictr201_bitwise(tmp_path):
    """``_encode_seq_col`` equals the FuxiCTR 2.0.1 ``encode_sequence`` transcription, edge cases included."""
    path, n, _ = _write_toy(tmp_path)
    d = D.build_csv_dataset(_cfg(path, n), "cpu")
    keys, ids, oov = d.raw_maps[6]
    vocab = {k: i for k, i in zip(keys, ids) if k != ""}
    vocab["__PAD__"], vocab["__OOV__"] = 0, oov
    texts = _GEN + ["SciFi", "", "Drama^^War", "^", "Drama^", "^Drama", "A^B^C^D^E^F^G",
                    "Drama^Drama^Drama^Drama^Drama^Drama"]
    ref = _fx201_encode_sequence(texts, vocab, "^", 5)
    got = D._encode_seq_col(pa.array(texts, type=pa.string()), ("^", 5),
                            pa.array(keys, type=pa.string()), pa.array(ids, type=pa.int64()), oov)
    assert np.array_equal(got, ref)
    # truncating "pre" (keep the last 5) would differ on the 6-token row, so the side is checked
    ref_pre = _fx201_encode_sequence(texts, vocab, "^", 5, padding="pre")
    assert not np.array_equal(got, ref_pre)


def test_chunking_does_not_change_the_dataset(tmp_path, monkeypatch):
    path, n, _ = _write_toy(tmp_path)
    a = D.build_csv_dataset(_cfg(path, n), "cpu")
    monkeypatch.setattr(D, "_STR_BLOCK", 256)
    b = D.build_csv_dataset(_cfg(path, n), "cpu")
    assert a.vocab == b.vocab
    for s in ("tr", "valid", "te"):
        assert torch.equal(a.X[s], b.X[s]) and torch.equal(a.y[s], b.y[s])


def test_data_side_column_gate_goes_red():
    with pytest.raises(ValueError, match="expected 11 columns"):
        D._assert_x_cols("ml1m", np.zeros((3, 10), dtype=np.int64), 11, "tr")
    assert D._assert_x_cols("ml1m", np.zeros((3, 11), dtype=np.int64), 11, "tr")


# ================================================================ tower
_VOCAB = [6, 4, 9, 23, 7, 10, 9]


def _model(vocab=_VOCAB, seed=0):
    torch.manual_seed(seed)
    cfg = CF.Config(data="/dev/null", blind_test=True, world="ml1m", C=7, d=16, L=2, M=5,
                    kappa=0.0, variant=_VARIANT, emb_init_std=1e-4, device="cpu")
    return SingleTower(7, list(vocab), cfg, torch.device("cpu"))


def _X(B=64, seed=1):
    g = torch.Generator().manual_seed(seed)
    cols = [torch.randint(1, v, (B, 1), generator=g) for v in _VOCAB[:6]]
    k = torch.randint(0, 6, (B,), generator=g)                    # 0..5 real tokens (including all-PAD rows)
    gen = torch.randint(1, _VOCAB[6], (B, 5), generator=g)
    gen = torch.where(torch.arange(5).view(1, 5) < k.view(-1, 1), gen, torch.zeros_like(gen))
    return torch.cat(cols + [gen], 1).to(torch.int32), k


def test_seq_shape_gate_green_and_offsets():
    m = _model()
    assert m.slots == (1, 1, 1, 1, 1, 1, 5)
    assert tuple(m.offset.shape) == (11,)
    base = [0] + list(np.cumsum(_VOCAB[:-1]))
    assert m.offset.tolist() == base[:6] + [base[6]] * 5          # the 5 slots share the offset of the Genres table
    assert m.assert_seq_shape() is True
    assert m.tower.h == 7 * 16                                     # h = C * d (after pooling)


def test_pad_is_not_in_the_mean():
    m = _model()
    with torch.no_grad():
        m.emb.weight.normal_()                                     # distinct nonzero embeddings for real tokens
    X, k = _X()
    E = m.embed(X)
    assert E.shape == (64, 7, 16)
    Er = m.emb(X.long() + m.offset)
    for i in range(64):
        kk = int(k[i])
        want = Er[i, 6:6 + kk].mean(0) if kk else torch.zeros(16)
        assert torch.allclose(E[i, 6], want, atol=1e-6, rtol=1e-5), i
        assert torch.equal(E[i, :6], Er[i, :6])                    # ordinary fields unchanged
    # a nonzero PAD row leaves the mean unchanged (masked by id, not by zero rows)
    pad_genres = int(m.offset[6])
    with torch.no_grad():
        m.emb.weight[pad_genres] = 7.0
    assert torch.equal(m.embed(X), E)


def test_matches_fuxictr_masked_average_pooling_when_pad_is_zero():
    """With zero PAD rows (``freeze_pad_rows``) the pooling equals FuxiCTR 2.0.1 ``pooling.py:26-31``."""
    m = _model()
    with torch.no_grad():
        m.emb.weight.normal_()
    d = D.Data(vocab=list(_VOCAB), C=7, world="ml1m")
    assert D.freeze_pad_rows(m, d) == 7
    X, _ = _X()
    Er = m.emb(X.long() + m.offset)[:, 6:11]
    mask = Er.sum(dim=-1) != 0                                     # the FuxiCTR mask
    fx = Er.sum(1) / (mask.float().sum(-1, keepdim=True) + 1e-12)
    assert torch.allclose(m.embed(X)[:, 6], fx, atol=0, rtol=1e-6)
    assert D.assert_pad_rows_zero(m, d) == 7


def test_pad_rows_get_no_gradient_through_the_pool():
    m = _model()
    d = D.Data(vocab=list(_VOCAB), C=7, world="ml1m")
    D.freeze_pad_rows(m, d)
    X, _ = _X()
    m.train()
    z, _ = m(X)
    z.sum().backward()
    assert D.assert_pad_rows_zero(m, d) == 7


def test_seq_gate_goes_red(monkeypatch):
    m = _model()
    X, _ = _X()
    with pytest.raises(ValueError, match="dataset 'ml1m'"):
        m.embed(X[:, :10])                                         # one column short
    with pytest.raises(ValueError, match="dataset 'ml1m'"):
        m.embed(torch.cat([X, X[:, :1]], 1))                       # one column too many
    # changed offset: the third slot points into another table
    with torch.no_grad():
        m.offset[8] += 1
    with pytest.raises(ValueError, match="slot offsets"):
        m.assert_seq_shape()
    # changed slot table (recomputed from the registry, not self.slots): the offsets no longer fit
    m2 = _model()
    monkeypatch.setitem(B.DATASET_SEQ, "ml1m", {"Genres": ("^", 4)})
    with pytest.raises(ValueError, match="dataset 'ml1m'"):
        m2.assert_seq_shape()
    with pytest.raises(ValueError, match="dataset 'ml1m'"):
        m2.embed(X)


def test_old_dataset_path_is_unchanged():
    """Other datasets: ``slots is None``, one offset per field, ``embed`` = ``emb(X + offset)`` (no ``_pool_seq``)."""
    torch.manual_seed(0)
    cfg = CF.Config(data="/dev/null", blind_test=True, world="frappe", C=10, d=10, L=2, M=5,
                    kappa=0.0, variant=_VARIANT, emb_init_std=1e-4, device="cpu")
    m = SingleTower(10, [7] * 10, cfg, torch.device("cpu"))
    assert m.slots is None and tuple(m.offset.shape) == (10,)
    assert m.assert_seq_shape() is True
    X = torch.randint(0, 7, (32, 10), dtype=torch.int32)
    assert torch.equal(m.embed(X), m.emb(X.long() + m.offset))


# ================================================================ end to end
@pytest.mark.slow
def test_end_to_end_gates_green_on_synthetic_ml1m():
    pytest.importorskip("sklearn")
    from flmnet.train import retrain_seeds
    d = D.Data(vocab=list(_VOCAB), C=7, world="ml1m")
    for s, (B_, seed) in {"tr": (3000, 1), "valid": (1500, 2)}.items():
        X, k = _X(B_, seed)
        p = torch.sigmoid((X[:, 0].float() - 3) * 0.5 + 0.3 * (k.float() - 2.5))
        d.X[s] = X
        d.y[s] = torch.bernoulli(p, generator=torch.Generator().manual_seed(seed)).float()
    cfg = CF.Config(blind_test=True, world="ml1m", C=7, d=16, L=2, M=5, kappa=0.0,
                    variant=_VARIANT, emb_init_std=1e-4, eval_bs=2048, device="cpu")
    out = retrain_seeds(d, cfg, seeds=(110000,), verbose=False,
                        over={"max_epochs": 2, "bs": 512}, gate_rows=512)
    g = out["runs"][0]["gates"]
    assert g and all(g.values()), [k for k, v in g.items() if not v]
    assert out["all_gates_green"]
