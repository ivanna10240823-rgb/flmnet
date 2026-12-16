#!/usr/bin/env python3
"""Build the seven-field MovieLens-1M dataset (the ML_1M_7_x1 layout used by QNN, Li et al.,
KDD 2025), deterministically.

Source: https://files.grouplens.org/datasets/movielens/ml-1m.zip
        md5 c4d9eecfca2ab87c1945afe126590906 (checked)

Construction (Section 5.1):
- drop ratings of 3; Label = 1 if rating > 3 else 0;
- columns Label, UserID, Gender, Age, Occupation, MovieID, Release, Genres;
- UserID, Gender, Age, Occupation are the raw codes of users.dat; MovieID is the raw code;
- Genres keeps the order of movies.dat with '|' replaced by '^' (the FuxiCTR sequence splitter);
- Release is the decade YYYY // 10 * 10 of the year "(YYYY)" at the end of the title, with the
  1910s, 1920s and 1930s merged into "1930", giving 8 values. This bucketing is our own choice:
  the QNN authors published only the vocabulary size (10 = 8 values + PAD + OOV);
- split: perm = numpy.random.default_rng(2024).permutation(N) with N = 739,012 rows in the
  filtered order of ratings.dat; perm[:591209] -> train, the next 73,901 -> valid, the remaining
  73,902 -> test; rows are written in permuted order.

Usage: python data/build_ml1m.py --zip <ml-1m.zip> --out <dir>
Output: <out>/{train,valid,test}.csv and <out>/MD5SUMS. Needs only numpy and the standard library.
"""
import argparse
import hashlib
import io
import os
import re
import sys
import zipfile

import numpy as np

ZIP_MD5 = "c4d9eecfca2ab87c1945afe126590906"
N_EXPECT = 739_012
SPLIT = (591_209, 73_901, 73_902)
SEED = 2024
COLS = ["Label", "UserID", "Gender", "Age", "Occupation", "MovieID", "Release", "Genres"]
YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def release_bucket(year):
    dec = year // 10 * 10
    return str(max(dec, 1930))  # 1910s/1920s/1930s -> "1930"


def read_lines(zf, name):
    return io.TextIOWrapper(zf.open(name), encoding="latin-1").read().splitlines()


def build(zip_path, out_dir):
    got = md5_file(zip_path)
    if got != ZIP_MD5:
        sys.exit(f"zip md5 mismatch: {got} != {ZIP_MD5}")
    with zipfile.ZipFile(zip_path) as zf:
        users = {}
        for ln in read_lines(zf, "ml-1m/users.dat"):
            uid, g, age, occ, _zip = ln.split("::")
            users[uid] = (g, age, occ)
        movies = {}
        for ln in read_lines(zf, "ml-1m/movies.dat"):
            mid, title, genres = ln.split("::")
            m = YEAR_RE.search(title)
            if m is None:
                sys.exit(f"title without a year: {ln!r}")
            movies[mid] = (release_bucket(int(m.group(1))), genres.replace("|", "^"))
        rows = []
        for ln in read_lines(zf, "ml-1m/ratings.dat"):
            uid, mid, r, _ts = ln.split("::")
            r = int(r)
            if r == 3:
                continue
            g, age, occ = users[uid]
            rel, gen = movies[mid]
            rows.append(",".join(("1" if r > 3 else "0", uid, g, age, occ, mid, rel, gen)))
    if len(rows) != N_EXPECT:
        sys.exit(f"row count {len(rows)} != {N_EXPECT}")
    perm = np.random.default_rng(SEED).permutation(len(rows))
    os.makedirs(out_dir, exist_ok=True)
    a, b = SPLIT[0], SPLIT[0] + SPLIT[1]
    parts = {"train": perm[:a], "valid": perm[a:b], "test": perm[b:]}
    sums = []
    for name, idx in parts.items():
        p = os.path.join(out_dir, f"{name}.csv")
        with open(p, "w", encoding="ascii", newline="\n") as f:
            f.write(",".join(COLS) + "\n")
            for i in idx:
                f.write(rows[i] + "\n")
        sums.append(f"{md5_file(p)}  {name}.csv")
        print(f"{name}: {len(idx)} rows -> {p}")
    with open(os.path.join(out_dir, "MD5SUMS"), "w") as f:
        f.write("\n".join(sums) + "\n")
    print("\n".join(sums))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()
    build(args.zip, args.out)
