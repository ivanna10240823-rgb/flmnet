"""``scripts/dump_teacher.py`` on synthetic tensors: K-member logit mean, output format and checks."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flmnet.metrics import _auc  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "dump_teacher_k", Path(__file__).resolve().parents[1] / "scripts/dump_teacher.py")
dump = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dump)


@pytest.fixture
def fake_teacher(tmp_path, monkeypatch):
    y = torch.tensor([0., 1., 0., 1., 0., 1., 0., 1.])
    logits = torch.tensor([-1., 1., 0.3, 0.5, -0.2, -0.3, 0.2, 0.7])
    data = SimpleNamespace(X={"tr": torch.zeros(8, 10), "valid": torch.zeros(8, 10)},
                           y={"valid": y}, summary=lambda: "synthetic dataset")
    auc = float(_auc(y.numpy(), logits.numpy()))
    monkeypatch.setattr(dump, "Config", lambda **kw: SimpleNamespace(
        **kw, n_train=8, min_count=1, C=10, d=10, check=lambda: None))
    monkeypatch.setattr(dump, "build", lambda cfg, dev: data)

    def load(path, **kwargs):
        seed = int(Path(path).stem)
        return {}, None, dict(ckpt=str(path), md5=f"{seed:032x}", train_seed=seed,
                              tag=f"tag{seed}", kappa=2., ckpt_best_valid_auc=auc)

    monkeypatch.setattr(dump, "load_cf", load)
    monkeypatch.setattr(dump, "forward_split", lambda *a, **kw: (logits.clone(), 8))
    return tmp_path / "teacher.pt", auc, logits


def _argv(path, k, *extra):
    args = ["dump_teacher.py", "--data", "/synthetic", "--world", "frappe", "--out", str(path),
            "--device", "cpu"]
    for seed in range(k):
        args += ["--ckpt", f"{seed}.pt"]
    return args + list(extra)


@pytest.mark.parametrize("k", [2, 3, 4, 6])
def test_logit_mean_and_tensor_format(fake_teacher, monkeypatch, k):
    path, auc, logits = fake_teacher
    monkeypatch.setattr(sys, "argv", _argv(path, k))
    assert dump.main() == 0
    blob = torch.load(path, weights_only=False)
    side = json.loads(path.with_suffix(".json").read_text())
    assert side["K"] == side["n_members"] == len(side["members"]) == k
    assert side["gates"]["auc_gate"] is None and side["gates"]["expect_auc"] is None
    assert side["teacher_valid_auc"] == auc
    expected = logits.clone()
    for _ in range(k - 1):
        expected = expected + logits
    expected = expected / float(k)
    assert blob["zT"].dtype == torch.float32 and blob["zT"].shape == (8,)
    assert torch.equal(blob["zT"], expected)
    assert "zT" not in side
    assert side["build"]["blind_test"] is True
    for i, member in enumerate(side["members"]):
        assert member["seed"] == member["train_seed"] == i
        assert member["tag"] == f"tag{i}" and member["md5"] == f"{i:032x}"
        assert member["valid_auc_recomputed"] == auc


@pytest.mark.parametrize("offset", [0., 0.01])
def test_expected_auc_check(fake_teacher, monkeypatch, offset):
    path, auc, _ = fake_teacher
    monkeypatch.setattr(sys, "argv", _argv(path, 2, "--expect-auc", str(auc + offset)))
    if offset:
        with pytest.raises(SystemExit, match="teacher checks failed"):
            dump.main()
        assert not path.exists()
    else:
        assert dump.main() == 0
        side = json.loads(path.with_suffix(".json").read_text())
        assert side["gates"]["auc_gate"] is True


def test_member_auc_check_without_expected_auc(fake_teacher, monkeypatch):
    path, auc, _ = fake_teacher
    original = dump.load_cf

    def bad(*args, **kwargs):
        blob, cfg, meta = original(*args, **kwargs)
        meta["ckpt_best_valid_auc"] = auc - 0.01
        return blob, cfg, meta

    monkeypatch.setattr(dump, "load_cf", bad)
    monkeypatch.setattr(sys, "argv", _argv(path, 1))
    with pytest.raises(SystemExit, match="recomputed validation AUC differs"):
        dump.main()
    assert not path.exists()


@pytest.mark.parametrize("metadata_tag", [None, "metadata_tag"])
def test_load_cf_member_identity(tmp_path, metadata_tag):
    from flmnet import ckpt
    from flmnet.config import Config
    from flmnet.tower import SingleTower

    cfg = Config(data="/synthetic", world="frappe", device="cpu", blind_test=True, L=2, M=1, kappa=2.0, loss="cf",
                 variant="src=glob,init=author,flocal=1,fgate=1,fgroups=2,fdepth=2")
    model = SingleTower(10, [3] * 10, cfg, "cpu").to("cpu")
    path = tmp_path / "path_tag" / "ckpt_s110000.pt"
    path.parent.mkdir()
    result = {"train_seed": 110000, "best_valid_auc": 0.5}
    if metadata_tag:
        result["tag"] = metadata_tag
    ckpt.save(str(path), model, cfg, result)
    _, _, meta = dump.load_cf(str(path), data_dir="/synthetic", device="cpu")
    assert meta["train_seed"] == 110000
    assert meta["tag"] == (metadata_tag or "path_tag")
    assert meta["md5"] == dump.md5_file(path) and meta["ckpt"] == str(path)
