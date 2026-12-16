r"""``scripts/reveal_test.py`` on MovieLens-1M, which has a multi-valued field.

Uses a synthetic dataset shaped like ``tests/test_ml1m_dataset.py`` (7 fields, Genres with up to 5
tokens, 11 columns in ``X``); the real CSV files are never opened. Checks that ``--verify-only``
loads the data without the test split and passes the validation check, that the test tensor has
shape ``(n, 11)``, that the receipts equal a direct ``_eval`` of the same checkpoint on the same
data (so pooling follows ``_pool_seq`` as in training), and that the checkpoint ``offset`` has one
entry per column (the 5 Genres slots share one offset). Needs torch and pyarrow.
"""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")

TOOL = ROOT / "scripts/reveal_test.py"
SPEC = importlib.util.spec_from_file_location("reveal_test_ml1m", TOOL)
reveal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reveal)

HEADER = "Label,UserID,Gender,Age,Occupation,MovieID,Release,Genres"
_GEN = ["Drama", "Drama^War", "Comedy^Drama^Romance", "Action^Adventure^Comedy^Drama^War",
        "Action^Adventure^Comedy^Drama^Romance^Western", "Comedy", "Drama", "Action^Drama",
        "Comedy^Romance", "War", "Drama^Comedy", "Romance"]


def _row(i, gen, uid=None):
    return ",".join([str(i % 2), uid or f"u{i % 3}", "MF"[i % 2], "25", "4", f"m{i % 4}", "1990", gen])


@pytest.fixture
def toy(tmp_path, monkeypatch):
    from flmnet import ckpt
    from flmnet import data as D
    from flmnet.config import Config
    from flmnet.tower import SingleTower
    from flmnet.train import _eval

    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)
    dataset = tmp_path / "ml1m_toy"
    dataset.mkdir()
    tr = [_row(i, g) for i, g in enumerate(_GEN)]
    va = tr[:4] + [_row(90, "SciFi"), _row(91, ""), _row(92, "Drama^^War"), _row(93, "Drama", uid="uNEW")]
    te = tr[4:9] + [_row(94, "War^Comedy"), _row(95, ""), _row(96, "Western^Drama^Comedy^War^Romance^Action")]
    for split, rr in (("train", tr), ("valid", va), ("test", te)):
        (dataset / f"{split}.csv").write_text(HEADER + "\n" + "\n".join(rr) + "\n", encoding="utf-8")
    cfg = Config(world="ml1m", data=str(dataset), d=16, n_train=len(tr), n_hold=0, blind_test=True,
                 device="cpu", min_count=1, L=2, M=1, kappa=0.0,
                 variant="src=glob,init=author,flocal=1")
    d = D.build(cfg, "cpu")
    assert "te" not in d.X and d.X["valid"].shape == (len(va), 11)
    paths, rows = [], []
    for seed in (110000, 110001):
        torch.manual_seed(seed)
        model = SingleTower(d.C, d.vocab, cfg, "cpu").to("cpu")
        with torch.no_grad():                        # spread the small initial embeddings so the AUC is not constant
            model.emb.weight.normal_(0, 0.5)
        model.eval()
        auc, ll = _eval(model, d.X["valid"], d.y["valid"])
        tag = f"ml1m_toy_s{seed}"
        path = repo / tag / f"ckpt_s{seed}.pt"
        path.parent.mkdir()
        ckpt.save(str(path), model, cfg, {"train_seed": seed, "best_valid_auc": auc, "best_valid_ll": ll})
        paths.append(path)
        rows.append((tag, seed, reveal.file_hash(path)))
    roster_file = repo / "roster.md"
    roster_file.write_text("## 4. Test roster\n\n| tag | seed | ckpt md5 |\n|---|---|---|\n"
                      + "".join(f"| {t} | {s} | {m} |\n" for t, s, m in rows), encoding="utf-8")
    args = ["--roster", str(roster_file), "--data", str(dataset), "--out", str(repo / "out"), "--device", "cpu"]
    for p in paths:
        args += ["--ckpt", str(p)]
    return dict(repo=repo, dataset=dataset, paths=paths, args=args, n=(len(tr), len(va), len(te)))


def test_ml1m_verify_only_is_blind_and_admits(toy, monkeypatch):
    from flmnet import data as D
    seen = []
    orig = D.build

    def spy(cfg, device):
        d = orig(cfg, device)
        seen.append(("te" in d.X, tuple(d.X["valid"].shape)))
        return d

    monkeypatch.setattr(D, "build", spy)
    assert reveal.main(toy["args"] + ["--verify-only"]) == 0
    assert seen == [(False, (toy["n"][1], 11))]
    assert not (toy["repo"] / "out").exists()


def test_ml1m_reveal_matches_direct_eval_and_offsets(toy):
    from flmnet import ckpt, data as D
    from flmnet.train import _eval
    assert reveal.main(toy["args"]) == 0
    receipts = sorted((toy["repo"] / "out").glob("reveal_*.json"))
    assert len(receipts) == 2
    # reference: the same checkpoint on the same data (test split loaded), plain `_eval`
    blob, cfg = reveal.load_snapshot({"ckpt": str(toy["paths"][0]), "md5": reveal.file_hash(toy["paths"][0]),
                                      "tag": "ml1m_toy_s110000", "seed": 110000}, str(toy["dataset"]), "cpu")
    d = D.build(cfg, "cpu")
    assert d.X["te"].shape == (toy["n"][2], 11) and d.X["tr"].shape == (toy["n"][0], 11)
    by_seed = {json.loads(p.read_text())["seed"]: json.loads(p.read_text()) for p in receipts}
    for i, path in enumerate(toy["paths"]):
        member = {"ckpt": str(path), "md5": reveal.file_hash(path), "tag": f"ml1m_toy_s{110000 + i}",
                  "seed": 110000 + i}
        blob, cfg = reveal.load_snapshot(member, str(toy["dataset"]), "cpu")
        model = reveal.snapshot_model(blob, cfg, d, "cpu")
        off = model.offset.tolist()
        assert len(off) == 11 and len(set(off[6:])) == 1          # the 5 Genres slots share one offset
        r = by_seed[110000 + i]
        assert (r["valid_auc"], r["valid_logloss"]) == _eval(model, d.X["valid"], d.y["valid"])
        assert (r["test_auc"], r["test_logloss"]) == _eval(model, d.X["te"], d.y["te"])
        assert r["n_test"] == toy["n"][2] and r["n_valid"] == toy["n"][1] and r["status"] == "complete"
        assert abs(r["valid_auc_delta"]) <= reveal.TOL
    del ckpt
