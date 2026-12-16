"""Checks of scripts/reveal_test.py on temporary directories and synthetic data (no real CSV)."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

TOOL = Path(__file__).resolve().parents[1] / "scripts/reveal_test.py"
SPEC = importlib.util.spec_from_file_location("reveal_test", TOOL)
reveal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reveal)


def roster_text(rows):
    return ("1. Test roster\n\n| tag | seed | ckpt md5 |\n|---|---|---|\n"
            + "".join(f"| {tag} | {seed} | {md5} |\n" for tag, seed, md5 in rows))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)
    return root


def write_roster(repo, rows):
    path = repo / "roster.md"
    path.write_text(roster_text(rows), encoding="utf-8")
    return path


def test_G1_roster_file_is_read_and_hashed(repo):
    path = write_roster(repo, [("a", 1, "a" * 32)])
    meta, text = reveal.read_roster(path)
    assert meta["roster_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert meta["roster_path"] == str(path.resolve())
    assert text == path.read_text()


def test_G1_missing_roster_cli_is_red_without_torch(tmp_path):
    result = subprocess.run([sys.executable, "-S", str(TOOL), "--roster", str(tmp_path / "missing.md"),
                             "--data", "/no-data", "--ckpt", "/missing", "--out", str(tmp_path / "out")],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 2
    assert "roster check failed" in result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("rows", [[], [("a", 1, "placeholder")], [("", 1, "a" * 32)],
    [("a", "bad-seed", "a" * 32)], [("a", 1, "a" * 32), ("b", 2, "a" * 32)],
    [("a", 1, "a" * 32), ("a", 1, "b" * 32)]])
def test_G2_invalid_roster_is_red(rows):
    with pytest.raises(ValueError, match="roster check failed"):
        reveal.parse_roster(roster_text(rows))


@pytest.mark.parametrize("content", ["no table", "1. Test roster\nbody text",
    roster_text([("a", 1, "a" * 32)]).replace("ckpt md5", "path"),
    roster_text([("a", 1, "a" * 32)]) * 2,
    roster_text([("a", 1, "a" * 32)]) + "| bad row |\n"])
def test_G2_missing_or_malformed_table_is_red(content):
    with pytest.raises(ValueError, match="roster check failed"):
        reveal.parse_roster(content)


@pytest.mark.parametrize("mode", ["missing", "extra", "duplicate", "wrong"])
def test_G2_exact_membership_is_red(tmp_path, mode):
    paths = [tmp_path / name for name in ("a", "b", "c")]
    for i, path in enumerate(paths):
        path.write_bytes(bytes([i]))
    roster = reveal.parse_roster(roster_text([(p.name, i, reveal.file_hash(p))
                                            for i, p in enumerate(paths[:2])]))
    chosen = {"missing": paths[:1], "extra": paths, "duplicate": paths[:2] + paths[:1],
              "wrong": paths[1:]}[mode]
    with pytest.raises(ValueError, match="roster check failed"):
        reveal.match_checkpoints(chosen, roster)


def test_G2_complete_reordered_list_is_green(tmp_path):
    paths = [tmp_path / name for name in ("a", "b")]
    for i, path in enumerate(paths):
        path.write_bytes(bytes([i]))
    roster = reveal.parse_roster(roster_text([(p.name, i, reveal.file_hash(p))
                                            for i, p in enumerate(paths)]))
    assert [m["tag"] for m in reveal.match_checkpoints(paths[::-1], roster)] == ["a", "b"]


def test_G3_existing_receipt_is_red_before_evaluation(repo, monkeypatch):
    path = repo / "a.pt"
    path.write_bytes("synthetic checkpoint".encode())
    md5 = reveal.file_hash(path)
    roster_file = write_roster(repo, [("a", 1, md5)])
    out = repo / "out"
    out.mkdir()
    receipt = out / f"reveal_{md5}.json"
    receipt.write_text("old receipt")
    monkeypatch.setattr(reveal, "evaluate_members", lambda *a: pytest.fail("must not load data"))
    with pytest.raises(ValueError, match="repeat check failed"):
        reveal.main(["--roster", str(roster_file), "--ckpt", str(path), "--out", str(out), "--data", "/no-data"])
    assert receipt.read_text() == "old receipt"


def test_G3_lock_and_ensemble_receipt_are_red(tmp_path):
    with reveal.reveal_lock(tmp_path):
        with pytest.raises(ValueError, match="repeat check failed"):
            with reveal.reveal_lock(tmp_path):
                pytest.fail("must not run concurrently")
    members = [{"md5": "a" * 32}]
    paths = reveal.receipt_paths(tmp_path, members, True)
    paths[-1].write_text("ensemble receipt")
    with pytest.raises(ValueError, match="repeat check failed"):
        reveal.receipt_paths(tmp_path, members, True)


@pytest.mark.parametrize("expected", [None, float("nan"), float("inf"), 0.4])
def test_G4_invalid_reference_is_red(expected):
    with pytest.raises(ValueError, match="validation check failed"):
        reveal.admit_valid(0.5, expected)


def test_G4_tolerance_is_green_and_red():
    assert abs(reveal.admit_valid(0.5 + 1.9e-6, 0.5)) < 2e-6
    for actual in (0.5 + 2.1e-6, 0.5 - 2.1e-6, float("nan")):
        with pytest.raises(ValueError, match="validation check failed"):
            reveal.admit_valid(actual, 0.5)


@pytest.fixture
def synthetic(repo, monkeypatch):
    torch = pytest.importorskip("torch")
    import numpy as np
    from flmnet import ckpt, data as data_mod
    from flmnet.config import Config
    from flmnet.tower import SingleTower
    from flmnet.train import _eval

    reads = []
    fields = [f"f{i}" for i in range(10)]
    monkeypatch.setattr(data_mod, "peek_fields", lambda path: fields)

    def read(path, split, columns, rows=0, n_num=0):
        assert str(path) == str(repo / "synthetic")
        assert columns == fields
        reads.append(split)
        n = {"train": 24, "valid": 16, "test": 12}[split]
        rng = np.random.default_rng(n)
        assert n_num == 0                      # frappe: no numeric fields
        return (rng.integers(0, 3, (n, 10)), None,
                np.arange(n, dtype=np.float32) % 2)

    monkeypatch.setattr(data_mod, "_read_csv", read)
    cfg = Config(data=str(repo / "synthetic"), world="frappe", device="cpu", blind_test=True,
                 n_train=24, min_count=1, L=2, M=1, kappa=0.0,
                 variant="src=glob,init=author,flocal=1")
    dataset = data_mod.build(cfg, "cpu")
    paths, rows = [], []
    for seed in (110000, 110001):
        torch.manual_seed(seed)
        model = SingleTower(dataset.C, dataset.vocab, cfg, "cpu").to("cpu")
        auc, ll = _eval(model, dataset.X["valid"], dataset.y["valid"])
        tag = f"synthetic_s{seed}"
        path = repo / tag / f"ckpt_s{seed}.pt"
        path.parent.mkdir()
        ckpt.save(str(path), model, cfg, {"train_seed": seed, "best_valid_auc": auc, "best_valid_ll": ll})
        paths.append(path)
        rows.append((tag, seed, reveal.file_hash(path)))
    roster_file = write_roster(repo, rows)
    reads.clear()
    args = ["--roster", str(roster_file), "--data", cfg.data, "--out", str(repo / "out"), "--device", "cpu"]
    for path in paths[::-1]:
        args += ["--ckpt", str(path)]
    return dict(repo=repo, paths=paths, roster_file=roster_file, args=args, reads=reads)


def test_G4_all_valid_before_any_test_synthetic(synthetic, monkeypatch):
    from flmnet import train
    original = train._eval
    calls = []

    def evaluate(model, X, y, **kwargs):
        calls.append(len(y))
        result = original(model, X, y, **kwargs)
        return (result[0] + 0.01, result[1]) if len(calls) == 2 else result

    monkeypatch.setattr(train, "_eval", evaluate)
    with pytest.raises(ValueError, match="validation check failed"):
        reveal.main(synthetic["args"])
    assert calls == [16, 16]
    assert synthetic["reads"] == ["train", "valid", "test"]
    assert not list((synthetic["repo"] / "out").glob("*.json"))


@pytest.mark.parametrize("ensemble", [False, True])
def test_G5_all_members_reported_without_selection_synthetic(synthetic, monkeypatch, ensemble):
    import torch
    from flmnet import train
    original = train._eval
    calls, results, logits = [], [], []

    def evaluate(model, X, y, **kwargs):
        calls.append(len(y))
        result = original(model, X, y, **kwargs)
        results.append(result)
        if ensemble:
            if len(calls) <= 4:
                logits.append(kwargs["out"]["z"].clone())
            else:
                i = 0 if len(y) == 16 else 2
                assert torch.equal(X.reshape(-1), (logits[i] + logits[i + 1]) / 2)
        return result

    monkeypatch.setattr(train, "_eval", evaluate)
    assert reveal.main(synthetic["args"] + (["--ensemble"] if ensemble else [])) == 0
    assert calls == ([16, 16, 12, 12, 16, 12] if ensemble else [16, 16, 12, 12])
    paths = list((synthetic["repo"] / "out").glob("reveal_*.json"))
    assert len(paths) == 2 + ensemble
    members = [json.loads(p.read_text()) for p in paths if "ensemble" not in p.name]
    assert {x["seed"] for x in members} == {110000, 110001}
    for payload in members:
        i = payload["seed"] - 110000
        assert (payload["valid_auc"], payload["valid_logloss"]) == results[i]
        assert (payload["test_auc"], payload["test_logloss"]) == results[2 + i]
        assert payload["n_train"] == 24 and payload["n_valid"] == 16 and payload["n_test"] == 12
        assert payload["roster_sha256"] == hashlib.sha256(synthetic["roster_file"].read_bytes()).hexdigest()
        assert payload["tool_sha256"] == reveal.file_hash(TOOL, "sha256")
        assert payload["timestamp_utc"].endswith("+00:00") and payload["status"] == "complete"
    if ensemble:
        payload = json.loads(next(p for p in paths if "ensemble" in p.name).read_text())
        assert payload["ensemble_note"] == "ensemble of the members, not a single tower"
        assert payload["ensemble_K"] == 2 and "test_auc" not in payload
        assert (payload["ensemble_test_auc"], payload["ensemble_test_logloss"]) == results[-1]
    previous = {p: p.read_bytes() for p in paths}
    with pytest.raises(ValueError, match="repeat check failed"):
        reveal.main(synthetic["args"])
    assert previous == {p: p.read_bytes() for p in paths}


def test_G3_interrupted_test_refuses_retry_synthetic(synthetic, monkeypatch):
    from flmnet import train
    original = train._eval

    def evaluate(model, X, y, **kwargs):
        if len(y) == 12:
            raise RuntimeError("synthetic interruption")
        return original(model, X, y, **kwargs)

    monkeypatch.setattr(train, "_eval", evaluate)
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        reveal.main(synthetic["args"])
    receipts = list((synthetic["repo"] / "out").glob("*.json"))
    assert len(receipts) == 2
    assert all(json.loads(p.read_text())["status"] == "incomplete" for p in receipts)
    with pytest.raises(ValueError, match="repeat check failed"):
        reveal.main(synthetic["args"])


def test_G2_snapshot_identity_is_red_synthetic(synthetic):
    meta, content = reveal.read_roster(synthetic["roster_file"])
    members = reveal.match_checkpoints(synthetic["paths"], reveal.parse_roster(content))
    for field, value in (("seed", 9), ("tag", "wrong-tag"), ("md5", "0" * 32)):
        with pytest.raises(ValueError, match="roster check failed"):
            reveal.load_snapshot(dict(members[0], **{field: value}), synthetic["repo"] / "synthetic", "cpu")


def test_G1_roster_change_during_valid_is_red_synthetic(synthetic, monkeypatch):
    from flmnet import train
    original = train._eval

    def evaluate(model, X, y, **kwargs):
        assert len(y) == 16
        synthetic["roster_file"].write_text(synthetic["roster_file"].read_text() + "edit\n")
        return original(model, X, y, **kwargs)

    monkeypatch.setattr(train, "_eval", evaluate)
    with pytest.raises(ValueError, match="roster file changed"):
        reveal.main(synthetic["args"])


# ---------------- --verify-only ----------------

def test_verify_only_stops_before_lock_and_receipts(repo, monkeypatch, tmp_path):
    ckpts = []
    for i in range(2):
        path = tmp_path / f"c{i}.pt"
        path.write_bytes(f"synthetic checkpoint {i}".encode())
        ckpts.append(path)
    rows = [(f"t{i}", 110000 + i, reveal.file_hash(p)) for i, p in enumerate(ckpts)]
    roster_file = write_roster(repo, rows)
    seen = {}
    monkeypatch.setattr(reveal, "verify_members",
                        lambda members, data, device: seen.setdefault("n", len(members)))
    monkeypatch.setattr(reveal, "evaluate_members", lambda *a, **k: pytest.fail("must not evaluate the test split"))
    monkeypatch.setattr(reveal, "reveal_lock", lambda *a: pytest.fail("must not take the lock"))
    out = repo / "out"
    argv = ["--roster", str(roster_file), "--data", str(tmp_path / "data"), "--out", str(out), "--verify-only"]
    for p in ckpts:
        argv += ["--ckpt", str(p)]
    assert reveal.main(argv) == 0
    assert seen["n"] == 2 and not out.exists()
    with pytest.raises(ValueError, match="--ensemble cannot be combined with --verify-only"):
        reveal.main(argv + ["--ensemble"])
