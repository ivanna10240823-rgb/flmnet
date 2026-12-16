r"""Loading the CSV datasets.

``build`` returns a ``Data`` object with, for each split:

    X : (n, C_cat) int32 local ids of the categorical fields, in [0, vocab[j])  (not offset)
    y : (n,) float32 labels
    vocab : vocabulary size of each categorical field

The model adds the per-field offsets into its single embedding table.

Numeric fields (only datasets listed in ``NUMERIC_HEAD``) are the first ``n_num`` columns of the
header. They get no vocabulary and are stored as float32 in ``Xnum`` (C = n_num + C_cat); the model
embeds each as $e_f = v_f W_f$ with $W_f \in \mathbb R^d$ and no bias, as FuxiCTR does with
``nn.Linear(1, d, bias=False)``.

| split | use |
|---|---|
| ``tr`` | training (the whole ``train.csv``) |
| ``valid`` | model selection and stopping (the whole ``valid.csv``) |
| ``te`` | reported once for the selected checkpoint; not read when ``blind_test=True`` |
"""
from __future__ import annotations

import collections
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch

# The dataset tables live in flmnet/datasets.py (torch-free); they are re-exported here.
from .datasets import (  # noqa: F401
    CSV_DATASETS,
    DATASET_BS,
    DATASET_D,
    DATASET_MIN_COUNT,
    DATASET_NA_TO_PAD,
    DATASET_NA_VALUE,
    DATASET_PAD_ROW,
    DATASET_PREPROCESS,
    DATASET_ROWS,
    DATASET_STR_DTYPE,
    DATASET_VOCAB,
    LABEL,
    NUMERIC_EX2,
    NUMERIC_HEAD,
    assert_dataset_vocab,
    dataset_C,
    dataset_csv_cols,
    dataset_fields,
    dataset_label,
    dataset_seq,
    dataset_slots,
    dataset_x_cols,
    pad_rows,
    steps_per_epoch,
)

#: Split names.
SPLITS = ("tr", "valid", "te")


@dataclass
class Data:
    """The three splits and the vocabularies of a dataset."""

    X: dict = field(default_factory=dict)          # split -> (n, C) int32
    y: dict = field(default_factory=dict)          # split -> (n,) float32
    vocab: list = field(default_factory=list)
    # Raw value -> local id maps of each categorical field (built on the training split).
    raw_maps: list = field(default_factory=list)
    C: int = 0
    world: str = ""
    _dev: object = "cpu"
    #: Numeric field values (split -> (n, n_num) float32); empty when the dataset has none.
    #: Placed like ``X``: ``tr`` and ``te`` on the device, ``valid`` on the CPU.
    Xnum: dict = field(default_factory=dict)
    #: Number of leading numeric fields; ``X`` and ``vocab`` cover the remaining C - n_num fields.
    n_num: int = 0

    def summary(self):
        rows = " ".join(f"{s}={self.X[s].shape[0]:,}" for s in SPLITS if s in self.X)
        num = f" | {self.n_num} numeric fields (first {self.n_num} columns)" if self.n_num else ""
        return (f"[{self.world}] C={self.C} vocabularies {min(self.vocab)}-{max(self.vocab)} | {rows}"
                f" | training positive rate {float(self.y['tr'].float().mean()):.4f}{num}")


# ---------------------------------------------------------------- integer-coded CSV datasets
def _split_path(path, split):
    f = os.path.join(path, f"{split}.csv")
    if not os.path.exists(f):
        raise FileNotFoundError(
            f"{f} not found: a dataset directory must contain train.csv, valid.csv and test.csv "
            f"({path}/)")
    return f


def peek_fields(path, split="train", label=LABEL):
    r"""Header of a CSV file -> field names (all columns except ``label``, in header order).

    Reads only the schema.
    """
    import pyarrow.csv as pcsv
    names = list(pcsv.open_csv(_split_path(path, split)).schema.names)
    if label not in names:
        raise ValueError(f"{path}/{split}.csv has no column {label!r}; header: {names[:8]}...")
    return [c for c in names if c != label]


def _read_csv(path, split, fields, rows=0, n_num=0):
    """Stream ``{path}/{split}.csv`` -> (X raw ids (n, C - n_num) int64, N (n, n_num) float32 or
    ``None``, y float32).

    The BARS CSV files are already encoded (categorical values are integer ids). With
    ``n_num > 0`` the first ``n_num`` columns are returned unchanged as float32 in ``N`` and get no
    vocabulary. ``rows > 0`` reads only the first ``rows`` rows.
    """
    import pyarrow.csv as pcsv
    f = _split_path(path, split)
    t0 = time.time()
    rd = pcsv.open_csv(f)
    Xs, Ns, ys, got = [], [], [], 0
    while True:
        try:
            b = rd.read_next_batch()
        except StopIteration:
            break
        yb = np.asarray(b.column("label")).astype(np.float32)
        cols = [np.asarray(b.column(c)) for c in fields]
        if n_num:
            Nb = np.stack(cols[:n_num], 1).astype(np.float32)
            Xb = np.stack(cols[n_num:], 1).astype(np.int64)
        else:
            Nb = None
            Xb = np.stack(cols, 1).astype(np.int64)
        if rows and got + len(yb) > rows:
            Xb, yb = Xb[:rows - got], yb[:rows - got]
            if n_num:
                Nb = Nb[:rows - got]
        Xs.append(Xb)
        if n_num:
            Ns.append(Nb)
        ys.append(yb)
        got += len(yb)
        if rows and got >= rows:
            break
    X, y = np.concatenate(Xs), np.concatenate(ys)
    N = np.concatenate(Ns) if n_num else None
    print(f"  read {f}: {len(y):,} rows x {len(fields)} fields"
          + (f" (first {n_num} numeric)" if n_num else "")
          + f", positive rate {y.mean():.4f}, {time.time() - t0:.0f}s")
    return X, N, y


def _fit_maps(X, min_count):
    """Build the value -> id maps on the training split only.

    Values seen at least ``min_count`` times get ids 0..K-1 by decreasing frequency; all other
    values (including values unseen in training) map to the OOV id K. The same maps are applied to
    all three splits.
    """
    maps, vocab = [], []
    for j in range(X.shape[1]):
        uniq, cnt = np.unique(X[:, j], return_counts=True)
        keep = cnt >= min_count
        order = np.argsort(-np.where(keep, cnt, -1))
        nk = int(keep.sum())
        newid = np.full(len(uniq), nk, dtype=np.int64)          # default: OOV
        newid[order[:nk]] = np.arange(nk)
        maps.append((uniq, newid, nk))
        vocab.append(nk + 1)                                    # +1 for OOV
    return maps, vocab


def _apply(X, maps):
    """Apply the training-split maps to any split; unseen values map to OOV."""
    out = np.empty(X.shape, dtype=np.int64)
    for j, (uniq, newid, nk) in enumerate(maps):
        pos = np.searchsorted(uniq, X[:, j])
        pos = np.clip(pos, 0, len(uniq) - 1)
        hit = uniq[pos] == X[:, j]                              # unseen value -> OOV
        out[:, j] = np.where(hit, newid[pos], nk)
    return out


# ---------------------------------------------------------------- string-typed datasets
# Used only for datasets in datasets.DATASET_STR_DTYPE (KKBox, MovieLens-1M). Their columns are
# strings (encoded ids, free text, country codes), and they need a padding id, preprocessing and
# a per-field choice between PAD and OOV for missing values.
#
# Semantics follow FuxiCTR 2.x (preprocess/feature_processor.py and tokenizer.py): the vocabulary
# is built on the training split only, by decreasing frequency, keeping values with
# count >= min_count; the missing value is never in the vocabulary; ids start at 1 (0 is PAD) and
# OOV is the last id.


def _preprocess_col(col, fn):
    """Apply ``fn`` to every cell of a pyarrow string column (computed once per distinct value)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    dic = pc.dictionary_encode(col)
    new = pa.array([fn(v) for v in dic.dictionary.to_pylist()], type=pa.string())
    return pc.take(new, dic.indices)


def _str_ctx(world, fields):
    """Settings of the string-typed path for a dataset, or ``None`` for integer-coded datasets."""
    w = str(world)
    if w not in DATASET_STR_DTYPE:
        if w in DATASET_PAD_ROW:
            raise NotImplementedError(
                f"dataset {w!r} is in DATASET_PAD_ROW but not in DATASET_STR_DTYPE: padding ids are "
                f"only implemented for string-typed datasets")
        return None
    pad = w in DATASET_PAD_ROW
    na2pad = set(DATASET_NA_TO_PAD.get(w, ()))
    if na2pad and not pad:
        raise ValueError(f"dataset {w!r} is in DATASET_NA_TO_PAD but not in DATASET_PAD_ROW")
    seq = dataset_seq(w)
    if seq and not pad:
        raise ValueError(f"dataset {w!r} has multi-valued fields but is not in DATASET_PAD_ROW")
    return {"world": w, "na": DATASET_NA_VALUE.get(w, ""), "pad": pad,
            "pre": dict(DATASET_PREPROCESS.get(w, {})),
            "na_to_pad": [f in na2pad for f in fields],
            "label": dataset_label(w),
            # (splitter, slots) for multi-valued fields, None for ordinary fields
            "seq": [seq.get(f) for f in fields]}


#: Block size for streaming string-typed CSV files (larger blocks mean fewer batches; the counts
#: and the mapping do not depend on it).
_STR_BLOCK = 64 << 20


def _str_read_options():
    import pyarrow.csv as pcsv
    return pcsv.ReadOptions(block_size=_STR_BLOCK)


def _csv_str_options(fields, with_label, sctx=None):
    """pyarrow options for reading the field columns as strings.

    ``null_values=[]`` and ``strings_can_be_null=False`` read empty cells as ``""`` instead of null,
    like ``fill_null("")`` in FuxiCTR's ``preprocess``.
    """
    import pyarrow as pa
    import pyarrow.csv as pcsv
    src = list(fields)
    lab = sctx["label"] if sctx is not None else LABEL
    cols = ([lab] if with_label else []) + src
    return pcsv.ConvertOptions(column_types={c: pa.string() for c in src},
                               include_columns=cols,
                               null_values=[], strings_can_be_null=False)


def _scan_str_counts(path, split, fields, rows, sctx):
    """First pass over ``{split}.csv``: per-field ``{token: count}`` after preprocessing.

    The training split is read twice (counts, then ids) so that only the distinct values are kept
    in memory.
    """
    import pyarrow.compute as pc
    import pyarrow.csv as pcsv
    f = _split_path(path, split)
    t0 = time.time()
    rd = pcsv.open_csv(f, read_options=_str_read_options(),
                       convert_options=_csv_str_options(fields, with_label=False, sctx=sctx))
    cnt = [collections.Counter() for _ in fields]
    got = 0
    while True:
        try:
            b = rd.read_next_batch()
        except StopIteration:
            break
        take = b.num_rows if not rows else min(b.num_rows, rows - got)
        if take <= 0:
            break
        for j, c in enumerate(fields):
            col = b.column(c)
            if take < b.num_rows:
                col = col.slice(0, take)
            fn = sctx["pre"].get(c)
            if fn is not None:
                col = _preprocess_col(col, fn)
            if sctx["seq"][j] is not None:
                # Multi-valued field: count every token (no truncation), as FuxiCTR's
                # count_tokens does; the empty token is counted but never enters the vocabulary.
                col = pc.list_flatten(pc.split_pattern(col, pattern=sctx["seq"][j][0]))
            vc = pc.value_counts(col)
            cnt[j].update(dict(zip(vc.field("values").to_pylist(),
                                   vc.field("counts").to_pylist())))
        got += take
        if rows and got >= rows:
            break
    print(f"  counted {f}: {got:,} rows x {len(fields)} fields, "
          f"distinct values {min(len(c) for c in cnt):,}-{max(len(c) for c in cnt):,}, "
          f"{time.time() - t0:.0f}s")
    return cnt, got


def _fit_maps_str(counts, min_count, sctx):
    r"""Token counts -> per-field ``(keys, ids, oov)`` and vocabulary sizes (FuxiCTR 2.x semantics):

    | id | meaning |
    |---|---|
    | ``0`` | PAD (kept at zero, see ``freeze_pad_rows``) |
    | ``1..nk`` | values with ``count >= min_count``, by decreasing frequency |
    | ``nk+1`` | OOV (rare values and values unseen in training) |

    The vocabulary size is nk + 2. The missing value ``""`` is never in the vocabulary; it maps
    to OOV for categorical fields and to PAD for the fields in ``datasets.DATASET_NA_TO_PAD``.
    Ties in frequency are ordered by token (FuxiCTR uses insertion order); this keeps the ids
    reproducible and leaves the vocabulary sizes unchanged.
    """
    na = sctx["na"]
    maps, vocab = [], []
    for j, cnt in enumerate(counts):
        words = [t for t, k in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
                 if k >= min_count and t != na]
        keys, ids = list(words), list(range(1, len(words) + 1))
        oov = len(words) + 1
        if sctx["na_to_pad"][j]:
            keys.append(na)
            ids.append(0)                                # missing value -> PAD
        maps.append((keys, ids, oov))
        vocab.append(oov + 1)                            # nk + 2 (PAD, values, OOV)
    return maps, vocab


def _encode_seq_col(col, seq, vset, vids, oov):
    r"""One multi-valued column -> local ids of shape ``(n, s)`` (FuxiCTR 2.0.1 semantics).

    Split on the splitter; map each token to its id (unknown -> OOV, the missing value -> PAD);
    an empty cell gives a single ``""`` token and hence an all-PAD row; keep the first s tokens and
    pad at the end with 0 (``padding`` and ``truncating`` are ``"post"``).
    """
    import pyarrow.compute as pc
    sp, s = seq[0], int(seq[1])
    lst = pc.split_pattern(col, pattern=sp)
    n = len(lst)
    offs = np.asarray(lst.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
    offs = offs - offs[0]
    tok = pc.list_flatten(lst)
    pos = pc.index_in(tok, value_set=vset)
    ids = np.asarray(pc.fill_null(pc.take(vids, pos), oov).to_numpy(zero_copy_only=False),
                     dtype=np.int64)
    lens = np.diff(offs)
    row = np.repeat(np.arange(n, dtype=np.int64), lens)
    slot = np.arange(int(offs[-1]), dtype=np.int64) - np.repeat(offs[:-1], lens)
    keep = slot < s                                   # keep the first s tokens
    out = np.zeros((n, s), dtype=np.int64)            # 0 = PAD
    out[row[keep], slot[keep]] = ids[keep]
    return out


def _read_csv_str(path, split, fields, rows, sctx, maps):
    """Second pass (the only pass for valid/test): stream -> ``(X (n, C) int64 local ids, y float32)``.

    The mapping is done in pyarrow (``index_in``, ``take``, ``fill_null``).
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pcsv
    f = _split_path(path, split)
    t0 = time.time()
    rd = pcsv.open_csv(f, read_options=_str_read_options(),
                       convert_options=_csv_str_options(fields, with_label=True, sctx=sctx))
    vset = [pa.array(k, type=pa.string()) for k, _, _ in maps]
    vids = [pa.array(i, type=pa.int64()) for _, i, _ in maps]
    Xs, ys, got = [], [], 0
    while True:
        try:
            b = rd.read_next_batch()
        except StopIteration:
            break
        take = b.num_rows if not rows else min(b.num_rows, rows - got)
        if take <= 0:
            break
        yb = np.asarray(b.column(sctx["label"])).astype(np.float32)[:take]
        cols = []
        for j, c in enumerate(fields):
            col = b.column(c)
            if take < b.num_rows:
                col = col.slice(0, take)
            fn = sctx["pre"].get(c)
            if fn is not None:
                col = _preprocess_col(col, fn)
            if sctx["seq"][j] is not None:
                cols.append(_encode_seq_col(col, sctx["seq"][j], vset[j], vids[j], maps[j][2]))
                continue
            pos = pc.index_in(col, value_set=vset[j])    # unknown -> null
            ids = pc.fill_null(pc.take(vids[j], pos), maps[j][2])   # null -> OOV
            cols.append(np.asarray(ids.to_numpy(zero_copy_only=False), dtype=np.int64))
        # Ordinary fields give (n,), multi-valued fields (n, s); concatenate in field order.
        if any(q is not None for q in sctx["seq"]):
            Xs.append(np.column_stack([c2.reshape(len(yb), -1) for c2 in cols]))
        else:
            Xs.append(np.stack(cols, 1))
        ys.append(yb)
        got += take
        if rows and got >= rows:
            break
    X, y = np.concatenate(Xs), np.concatenate(ys)
    print(f"  read {f}: {len(y):,} rows x {len(fields)} fields (string-typed, mapped to local ids), "
          f"positive rate {y.mean():.4f}, {time.time() - t0:.0f}s")
    return X, y


def _read_split(cfg, split, fields, rows, n_num, maps, sctx):
    """One split -> ``(X local ids (n, C) int64, N or None, y)``."""
    if sctx is None:
        Xr, N, y = _read_csv(cfg.data, split, fields, rows, n_num)
        return _apply(Xr, maps), N, y
    X, y = _read_csv_str(cfg.data, split, fields, rows, sctx, maps)
    return X, None, y


# ---------------------------------------------------------------- padding rows
def freeze_pad_rows(model, data):
    r"""Keep the padding rows of the embedding table at zero with zero gradient.

    FuxiCTR uses ``nn.Embedding(..., padding_idx=0)`` per field. FLMNet has one flat table
    (``tower.SingleTower.emb``), so the padding rows (one per field) are zeroed once and a gradient
    hook zeroes their gradient on every backward pass; with zero value and zero gradient the Adam
    moments stay zero and the rows never change. Datasets without ``datasets.DATASET_PAD_ROW`` are left
    untouched (returns 0). Returns the number of rows.
    """
    rows = pad_rows(getattr(data, "world", ""), list(getattr(data, "vocab", []) or []))
    if not rows:
        return 0
    w = model.emb.weight
    idx = torch.as_tensor(rows, dtype=torch.long, device=w.device)
    with torch.no_grad():
        w.index_fill_(0, idx, 0.0)
    if not getattr(w, "_pad_frozen", False):
        w.register_hook(lambda g: g.index_fill(0, idx.to(g.device), 0.0))
        w._pad_frozen = True
    return len(rows)


def assert_pad_rows_zero(model, data):
    r"""Check that the padding rows are zero and, after a backward pass, have zero gradient."""
    rows = pad_rows(getattr(data, "world", ""), list(getattr(data, "vocab", []) or []))
    if not rows:
        return 0
    w = model.emb.weight
    idx = torch.as_tensor(rows, dtype=torch.long, device=w.device)
    bad = torch.nonzero(w.detach().index_select(0, idx).abs().sum(1)).flatten().tolist()
    if bad:
        raise AssertionError(
            f"padding rows of dataset {data.world!r} are not zero: "
            f"fields {bad} (rows {[rows[i] for i in bad]})")
    if w.grad is not None:
        g = float(w.grad.detach().index_select(0, idx).abs().sum())
        if g != 0.0:
            raise AssertionError(
                f"padding rows of dataset {data.world!r} received a gradient (sum |g| = {g:.3e})")
    return len(rows)


def _ids(X, device):
    r"""Local ids as int32 on the device (half the memory of int64; ``X + offset`` promotes back
    to int64 with identical values)."""
    return torch.as_tensor(np.ascontiguousarray(X, dtype=np.int32), device=device)


def _nums(N, device):
    r"""Numeric field values as float32 (the precision FuxiCTR uses); no normalization."""
    return torch.as_tensor(np.ascontiguousarray(N, dtype=np.float32), device=device)


def _assert_x_cols(world, X, want, split):
    """Datasets with multi-valued fields: ``X`` must have ``datasets.dataset_x_cols(world)`` columns."""
    if X.ndim != 2 or int(X.shape[1]) != int(want):
        raise ValueError(
            f"dataset {world!r}: X[{split}] has shape {tuple(X.shape)}, expected {want} columns"
            f" from the slot table {dataset_slots(world)}")
    return True


def build_csv_dataset(cfg, device):
    """Load a CSV dataset (BARS layout) into its splits.

    * ``train.csv`` -> ``tr`` (all rows; ``cfg.n_hold`` must be 0)
    * ``valid.csv`` -> ``valid`` (all rows, kept on the CPU as int32), used for model selection
    * ``test.csv`` -> ``te``, reported once for the selected checkpoint; skipped with ``blind_test``

    Numeric fields (``NUMERIC_HEAD``) go to ``d.Xnum`` as float32. String-typed datasets
    (``datasets.DATASET_STR_DTYPE``) use ``_scan_str_counts`` / ``_fit_maps_str`` / ``_read_csv_str``,
    with padding ids, preprocessing and per-field handling of missing values.
    """
    world = str(cfg.world)
    _lab = dataset_label(world)
    csv_fields = peek_fields(cfg.data) if _lab == LABEL else peek_fields(cfg.data, label=_lab)
    n_num = int(NUMERIC_HEAD.get(world, 0))
    # Header check: number of feature columns in the CSV (differs from C on KKBox).
    want = dataset_csv_cols(world)
    if want is not None and len(csv_fields) != want:
        raise ValueError(
            f"dataset {world!r} has {want} feature columns, but the header of {cfg.data}/train.csv "
            f"has {len(csv_fields)}: {csv_fields[:6]}...\n"
            f"Use the matching CSV files or update datasets.DATASET_CSV_COLS / datasets.CSV_DATASETS")
    # The fields and their number C come from the registry, not from cfg.C (Config.check
    # compares the two).
    fields = dataset_fields(world, csv_fields)
    C = dataset_C(world)
    if len(fields) != C:
        raise ValueError(
            f"dataset {world!r}: {len(fields)} field columns selected, "
            f"the registry gives C={C}")
    if int(cfg.n_hold):
        raise ValueError(f"n_hold={cfg.n_hold} must be 0: the full training split is used")
    if n_num >= len(fields):
        raise ValueError(
            f"dataset {world!r}: NUMERIC_HEAD={n_num} >= number of fields {len(fields)}"
            f"; no categorical field would remain")
    sctx = _str_ctx(world, fields)                  # None: integer-coded dataset
    if sctx is None:
        Xtr_raw, Ntr, ytr = _read_csv(cfg.data, "train", fields, cfg.n_train, n_num)
        maps, vocab = _fit_maps(Xtr_raw, cfg.min_count)
    else:
        counts, _ = _scan_str_counts(cfg.data, "train", fields, cfg.n_train, sctx)
        maps, vocab = _fit_maps_str(counts, cfg.min_count, sctx)
        Xtr_raw, Ntr = None, None
    print(f"  vocabularies (min_count={cfg.min_count}): {min(vocab)}-{max(vocab)}"
          + (f" (the {len(fields) - n_num} categorical fields only)" if n_num else "")
          + (f", sum {sum(vocab):,}" if sctx is not None else ""))
    if len(vocab) + n_num != C:
        raise ValueError(
            f"dataset {world!r}: {len(vocab)} vocabularies + {n_num} numeric fields != C {C}")
    # Per-field vocabulary check, only when the full training split was read (a truncated split
    # necessarily gives smaller vocabularies).
    _full = int(DATASET_ROWS.get(world, (0,))[0])
    if int(cfg.n_train) == 0 or int(cfg.n_train) >= _full:
        _sum = assert_dataset_vocab(world, fields, vocab)
        if _sum is not None:
            print(f"  vocabulary check passed: {len(fields)} fields match, sum {_sum:,}")
    elif world in DATASET_VOCAB:
        print(f"  vocabulary check skipped: training split truncated to {int(cfg.n_train):,} rows"
              f" (full: {_full:,}); use this run as a smoke test only")
    d = Data(vocab=vocab, raw_maps=maps, C=C, world=world, _dev=device,
             n_num=n_num)
    if sctx is None:
        Xtr = _apply(Xtr_raw, maps)
        del Xtr_raw
    else:
        Xtr, ytr = _read_csv_str(cfg.data, "train", fields, cfg.n_train, sctx, maps)
    # Datasets with multi-valued fields: X has sum_f s_f columns (11 on MovieLens-1M).
    _xc = dataset_x_cols(world)
    if _xc is not None:
        _assert_x_cols(world, Xtr, _xc, "tr")
        print(f"  X has {_xc} columns = sum of the slots {dataset_slots(world)}"
              f" (multi-valued fields {sorted(dataset_seq(world))}, mean over non-padding slots)")
    d.X["tr"] = _ids(Xtr, device)
    d.y["tr"] = torch.as_tensor(ytr, device=device)
    if n_num:
        d.Xnum["tr"] = _nums(Ntr, device)
    del Xtr, Ntr

    # Validation split: all rows, kept on the CPU as int32.
    Xv, Nv, yv = _read_split(cfg, "valid", fields, 0, n_num, maps, sctx)
    if _xc is not None:
        _assert_x_cols(world, Xv, _xc, "valid")
    d.X["valid"] = torch.as_tensor(Xv.astype(np.int32))
    d.y["valid"] = torch.as_tensor(yv)
    if n_num:
        d.Xnum["valid"] = _nums(Nv, "cpu")
    del Xv, Nv

    # With blind_test the test split is not read at all, so no code path can use it.
    if bool(getattr(cfg, "blind_test", False)):
        print("  blind_test: test.csv not read (selection uses the validation split only)"
              "", flush=True)
        return d
    Xte, Nte, yte = _read_split(cfg, "test", fields, cfg.n_test, n_num, maps, sctx)
    if _xc is not None:
        _assert_x_cols(world, Xte, _xc, "te")
    d.X["te"] = _ids(Xte, device)
    d.y["te"] = torch.as_tensor(yte, device=device)
    if n_num:
        d.Xnum["te"] = _nums(Nte, device)
    return d


def build(cfg, device):
    """Load the dataset ``cfg.world``."""
    if cfg.world in CSV_DATASETS:
        return build_csv_dataset(cfg, device)
    raise ValueError(
        f"unknown world={cfg.world!r}; known datasets: {sorted(CSV_DATASETS)}")
