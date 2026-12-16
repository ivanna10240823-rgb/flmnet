#!/usr/bin/env python
"""Verify dataset files against the checksums in ``data/MD5SUMS``.

``data/MD5SUMS`` uses the ``md5sum`` format ``<md5>  <dataset>/<file>``; ``#`` starts a comment.
Two ways to call it:

    python scripts/verify_data.py --root /path/to/datasets            # every dataset under the root
    python scripts/verify_data.py --root /path/to/datasets frappe ml1m
    python scripts/verify_data.py --data /path/to/frappe --dataset frappe

With ``--root`` the files of dataset ``X`` are looked up in ``<root>/X/``; a dataset whose
directory does not exist is skipped unless it is named explicitly. Only ``.csv`` files are checked
unless ``--all`` is given (``ml1m/ml-1m.zip`` is the raw download used by ``data/build_ml1m.py``).
The exit code is 0 when every checked file matches and 1 otherwise.
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

MD5SUMS = Path(__file__).resolve().parents[1] / "data" / "MD5SUMS"


def read_table(path=MD5SUMS):
    """``{dataset: {file name: md5}}`` from an ``md5sum``-style file."""
    table = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        md5, rel = line.split(None, 1)
        dataset, _, name = rel.strip().partition("/")
        if not re.fullmatch(r"[0-9a-f]{32}", md5) or not name:
            raise ValueError(f"malformed line in {path}: {line!r}")
        table.setdefault(dataset, {})[name] = md5
    return table


def md5_file(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def check_dataset(dataset, directory, files, include_all=False):
    """Check one dataset directory; returns the number of missing or mismatching files."""
    bad = 0
    for name, want in sorted(files.items()):
        if not include_all and not name.endswith(".csv"):
            continue
        path = Path(directory) / name
        if not path.is_file():
            print(f"MISSING  {dataset}/{name}  ({path})")
            bad += 1
            continue
        got = md5_file(path)
        if got == want:
            print(f"OK       {dataset}/{name}")
        else:
            print(f"MISMATCH {dataset}/{name}  md5 {got}, expected {want}")
            bad += 1
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(description="Verify dataset files against data/MD5SUMS")
    ap.add_argument("datasets", nargs="*", help="datasets to check (with --root; default: all present)")
    ap.add_argument("--root", help="directory containing one sub-directory per dataset")
    ap.add_argument("--data", help="directory of a single dataset (use with --dataset)")
    ap.add_argument("--dataset", help="dataset name for --data")
    ap.add_argument("--all", action="store_true", help="also check non-CSV files (raw downloads)")
    ap.add_argument("--md5sums", default=str(MD5SUMS), help="checksum file (default: data/MD5SUMS)")
    a = ap.parse_args(argv)
    table = read_table(a.md5sums)
    if bool(a.root) == bool(a.data):
        ap.error("give exactly one of --root or --data")
    if a.data:
        if not a.dataset or a.datasets:
            ap.error("--data needs --dataset and no positional datasets")
        jobs = [(a.dataset, Path(a.data).expanduser())]
    else:
        root = Path(a.root).expanduser()
        names = a.datasets or sorted(b for b in table if (root / b).is_dir())
        if not names:
            print(f"no known dataset directory under {root}; known datasets: {sorted(table)}")
            return 1
        jobs = [(b, root / b) for b in names]
    bad = 0
    for dataset, directory in jobs:
        if dataset not in table:
            print(f"UNKNOWN  {dataset}: not listed in {a.md5sums} (known: {sorted(table)})")
            bad += 1
            continue
        bad += check_dataset(dataset, directory, table[dataset], include_all=a.all)
    print(f"{'all files match' if bad == 0 else f'{bad} file(s) missing or mismatching'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
