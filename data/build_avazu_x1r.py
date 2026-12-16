#!/usr/bin/env python
r"""Build ``avazu_x1r``: the BARS Avazu_x1 data with its validation and test splits re-split at
random (Supplement S2, "Avazu re-split").

The released validation and test splits of Avazu_x1 behave like time blocks (their positive rates
differ by many standard errors), so they are pooled and re-split at random into parts of the
original sizes. The procedure is fixed and deterministic:

* ``train``: the released training split unchanged (28,300,276 rows). ``<dst>/train.csv`` is a
  symbolic link to ``<src>/train.csv``, so vocabularies, steps per epoch and schedule budgets are
  the same as on Avazu_x1.
* The released validation split (4,042,897 rows) followed by the released test split
  (8,085,794 rows) form a pool of 12,128,691 rows (pool indices ``0..4,042,896`` are the old
  validation rows). ``numpy.random.default_rng(20260929).permutation(12_128_691)`` shuffles the
  pool; the first 4,042,897 permuted rows form the new ``valid.csv`` and the remaining 8,085,794
  rows the new ``test.csv``. Rows are written in permuted order and copied byte for byte; the header
  is unchanged.
* The row counts equal those of Avazu_x1, so only the file contents (md5) distinguish the two.

Usage::

    python data/build_avazu_x1r.py --src <DATA_ROOT>/avazu_x1 --dst <DATA_ROOT>/avazu_x1r

Existing output files are never overwritten; files are written to a temporary name and renamed.
The script prints the row count (without header) and md5 of the three CSV files (for ``train`` the
md5 of the link target) and how many rows of the new splits come from the old validation split.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np

SEED = 20260929
N_TRAIN = 28_300_276
N_OLD_VALID = 4_042_897
N_OLD_TEST = 8_085_794
N_POOL = N_OLD_VALID + N_OLD_TEST          # 12,128,691
N_NEW_VALID = N_OLD_VALID                  # original sizes are kept
N_NEW_TEST = N_OLD_TEST


def md5_of(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def count_rows(path, chunk=1 << 24):
    """Number of data rows = number of newlines - 1 (header); the file must end with a newline."""
    n = 0
    last = b""
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            n += b.count(b"\n")
            last = b[-1:]
    assert last == b"\n", f"{path} does not end with a newline"
    return n - 1


def read_body(path, n_want):
    """-> (header bytes, list of row bytes); rows are split, not parsed."""
    with open(path, "rb") as f:
        raw = f.read()
    assert raw.endswith(b"\n") and b"\r" not in raw[:1 << 20], f"{path} has line endings other than \\n"
    k = raw.index(b"\n") + 1
    header, body = raw[:k], raw[k:-1].split(b"\n")
    assert len(body) == n_want, f"{path} has {len(body)} rows, expected {n_want}"
    return header, body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="BARS Avazu_x1 directory (train/valid/test.csv)")
    ap.add_argument("--dst", required=True, help="output directory of the re-split data")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    assert a.seed == SEED, f"the seed is fixed to {SEED}; got {a.seed}"

    src_tr = os.path.join(a.src, "train.csv")
    os.makedirs(a.dst, exist_ok=True)
    dst_tr = os.path.join(a.dst, "train.csv")
    dst_va, dst_te = os.path.join(a.dst, "valid.csv"), os.path.join(a.dst, "test.csv")
    for p in (dst_tr, dst_va, dst_te):
        if os.path.lexists(p):
            sys.exit(f"error: output exists and is not overwritten: {p}")

    # ---- pool = old validation rows, then old test rows (raw bytes) ----
    hv, pool = read_body(os.path.join(a.src, "valid.csv"), N_OLD_VALID)
    ht, body_te = read_body(os.path.join(a.src, "test.csv"), N_OLD_TEST)
    assert hv == ht, "the old validation and test files have different headers"
    header = hv
    pool.extend(body_te)
    del body_te
    assert len(pool) == N_POOL
    print(f"pool: old valid {N_OLD_VALID:,} + old test {N_OLD_TEST:,} = {len(pool):,} rows; "
          f"header {header.decode().strip()[:60]}...", flush=True)

    perm = np.random.default_rng(a.seed).permutation(N_POOL)
    print(f"permutation: default_rng({a.seed}).permutation({N_POOL}); perm[:5]={perm[:5].tolist()}", flush=True)
    iv, it = perm[:N_NEW_VALID], perm[N_NEW_VALID:]
    assert len(iv) == N_NEW_VALID and len(it) == N_NEW_TEST
    nv_from_old_valid = int((iv < N_OLD_VALID).sum())
    nt_from_old_valid = int((it < N_OLD_VALID).sum())
    print(f"ORIGIN new valid: {nv_from_old_valid:,} from old valid "
          f"({nv_from_old_valid / N_NEW_VALID:.4f}), {N_NEW_VALID - nv_from_old_valid:,} from old test", flush=True)
    print(f"ORIGIN new test: {nt_from_old_valid:,} from old valid "
          f"({nt_from_old_valid / N_NEW_TEST:.4f}), {N_NEW_TEST - nt_from_old_valid:,} from old test", flush=True)

    for dst, idx in ((dst_va, iv), (dst_te, it)):
        tmp = dst + ".tmp"
        with open(tmp, "wb") as f:
            f.write(header)
            for s in range(0, len(idx), 500_000):
                f.write(b"\n".join(pool[i] for i in idx[s:s + 500_000]) + b"\n")
        os.replace(tmp, dst)
        print(f"wrote {dst}", flush=True)
    del pool

    os.symlink(src_tr, dst_tr)
    print(f"symlink {dst_tr} -> {src_tr}", flush=True)

    want = {"train": N_TRAIN, "valid": N_NEW_VALID, "test": N_NEW_TEST}
    for nm, p in (("train", dst_tr), ("valid", dst_va), ("test", dst_te)):
        n = count_rows(p)
        with open(p, "rb") as f:
            h = f.readline()
        assert h == header, f"{nm}: header differs from the source"
        assert n == want[nm], f"{nm} has {n} rows, expected {want[nm]}"
        print(f"RESULT {nm} rows={n} md5={md5_of(p)} path={os.path.realpath(p)}", flush=True)


if __name__ == "__main__":
    main()
