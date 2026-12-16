"""``scripts/verify_data.py``: the checksum table and the per-dataset check (no torch needed)."""
import hashlib

import verify_data as V


def test_table_lists_the_five_datasets():
    table = V.read_table()
    for world in ("criteo_x1", "avazu_x1r", "kkbox", "frappe", "ml1m"):
        assert {"train.csv", "valid.csv", "test.csv"} <= set(table[world]), world
    # The training split of avazu_x1r is the original Avazu_x1 file.
    assert table["avazu_x1r"]["train.csv"] == table["avazu_x1"]["train.csv"]


def _write(tmp_path, files):
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    return {n: hashlib.md5(t.encode()).hexdigest() for n, t in files.items()}


def test_check_dataset_reports_mismatch_and_missing_files(tmp_path, capsys):
    want = _write(tmp_path, {"train.csv": "a", "valid.csv": "b"})
    assert V.check_dataset("w", tmp_path, want) == 0
    assert V.check_dataset("w", tmp_path, dict(want, **{"train.csv": "0" * 32})) == 1
    assert V.check_dataset("w", tmp_path, dict(want, **{"test.csv": "0" * 32})) == 1
    # Non-CSV files are only checked with include_all=True.
    assert V.check_dataset("w", tmp_path, dict(want, **{"raw.zip": "0" * 32})) == 0
    assert V.check_dataset("w", tmp_path, dict(want, **{"raw.zip": "0" * 32}), include_all=True) == 1
    out = capsys.readouterr().out
    assert "MISMATCH w/train.csv" in out and "MISSING  w/test.csv" in out


def test_main_exit_codes(tmp_path):
    d = tmp_path / "frappe"
    d.mkdir()
    want = _write(d, {"train.csv": "x", "valid.csv": "y", "test.csv": "z"})
    sums = tmp_path / "MD5SUMS"
    sums.write_text("# comment\n" + "".join(f"{m}  frappe/{n}\n" for n, m in want.items()))
    assert V.main(["--root", str(tmp_path), "--md5sums", str(sums)]) == 0
    assert V.main(["--data", str(d), "--dataset", "frappe", "--md5sums", str(sums)]) == 0
    assert V.main(["--root", str(tmp_path), "nope", "--md5sums", str(sums)]) == 1
    (d / "valid.csv").write_text("changed")
    assert V.main(["--root", str(tmp_path), "--md5sums", str(sums)]) == 1
