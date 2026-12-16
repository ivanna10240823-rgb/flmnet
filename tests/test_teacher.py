r"""Cross-seed distillation settings (Section 3.4): value checks on ``alpha`` and ``teacher``, the tag
of a distillation recipe, and the checks applied when the teacher logits are loaded.

The configuration checks and the recipe syntax do not need torch; loading a teacher file does.
"""
import dataclasses
import os

import pytest

from flmnet.config import Config, _NO_STRUCT_FIELDS
from conftest import pre_default_tag
from launch import parse_line, tag_of

BASE = ("L=4 M=5 k=2 src=glob init=author flocal=1 fgate=1 fgroups=2 fdepth=2 loss=cf "
        "over:emb_init_std=1e-4 ckpt=1")
TEACHER = "~/teacher/zT_k3.pt"


def _cfg(**kw):
    base = dict(data="/d", blind_test=True, L=4, M=5, kappa=2.0, rho=0.1, loss="cf",
                variant="src=glob,init=author,flocal=1,fgate=1,fgroups=2,fdepth=2")
    base.update(kw)
    return Config(**base)


@pytest.mark.parametrize("bad", [-1e-9, -0.5, 1.0000001, 2.0])
def test_alpha_out_of_range_is_red(bad):
    with pytest.raises(ValueError, match=r"alpha must lie in \[0, 1\]"):
        _cfg(alpha=bad, teacher=TEACHER).check()


@pytest.mark.parametrize("al", [1.0, 0.5, 1e-6])
def test_alpha_without_teacher_is_red(al):
    with pytest.raises(ValueError, match="requires a teacher"):
        _cfg(alpha=al, teacher="").check()


def test_teacher_with_alpha_zero_is_allowed():
    """A teacher file with zero weight is accepted; the distillation term is simply skipped."""
    c = _cfg(alpha=0.0, teacher=TEACHER)
    assert c.check() is c
    assert "distillation" not in c.summary()


def test_alpha_one_and_half_are_both_legal():
    for al in (1.0, 0.5):
        c = _cfg(alpha=al, teacher=TEACHER)
        assert c.check() is c
        assert f"alpha={al:g}" in c.summary()


def test_teacher_and_alpha_are_not_struct_fields():
    """``teacher`` and ``alpha`` are training settings; they do not change any tensor shape."""
    assert "alpha" not in _NO_STRUCT_FIELDS
    assert "teacher" not in _NO_STRUCT_FIELDS
    assert {"alpha", "teacher"} <= {f.name for f in dataclasses.fields(Config)}


def _tag(line):
    return pre_default_tag(line, tag_of(parse_line(line)))


def test_alpha_zero_does_not_enter_the_tag():
    assert _tag(BASE) == "L4M5k2_glob-author-flocal-fg-fgg2-fgd2-loss=cf_einit=0.0001"


def test_alpha_values_do_not_collide():
    t1 = _tag(f"{BASE} alpha=1.0 teacher={TEACHER} seeds=110000")
    t2 = _tag(f"{BASE} alpha=0.5 teacher={TEACHER} seeds=110000")
    assert t1 != t2
    assert "-a1" in t1 and "-a0.5" in t2
    assert "zT_k3" in t1 and "zT_k3" in t2
    assert t1.endswith("_s110000") and t2.endswith("_s110000")


def test_same_alpha_different_teacher_do_not_collide():
    assert _tag(f"{BASE} alpha=1.0 teacher=~/a/zT_k3.pt") != _tag(f"{BASE} alpha=1.0 teacher=~/a/zT_k5.pt")


def test_parse_line_expands_the_teacher_path():
    p = parse_line(f"{BASE} alpha=0.5 teacher={TEACHER}")
    assert p.alpha == 0.5
    assert p.teacher == os.path.expanduser(TEACHER) and "~" not in p.teacher


def test_teacher_row_count_and_nan_are_red(tmp_path):
    torch = pytest.importorskip("torch")
    from flmnet.train import _load_teacher

    good = tmp_path / "zT.pt"
    torch.save({"zT": torch.zeros(7, dtype=torch.float32), "n_rows": 7,
                "teacher_valid_auc": 0.815542}, good)
    z, meta = _load_teacher(str(good), 7)
    assert int(z.shape[0]) == 7 and meta["n_rows"] == 7
    assert meta["teacher_valid_auc"] == pytest.approx(0.815542)
    assert len(meta["md5"]) == 32

    with pytest.raises(ValueError, match="rows, the training split has"):
        _load_teacher(str(good), 8)

    bad = tmp_path / "zT_nan.pt"
    torch.save({"zT": torch.tensor([0.0, float("nan"), 1.0])}, bad)
    with pytest.raises(ValueError, match="NaN"):
        _load_teacher(str(bad), 3)

    with pytest.raises(FileNotFoundError):
        _load_teacher(str(tmp_path / "nope.pt"), 3)
