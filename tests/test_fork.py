r"""The fork used by cross-seed distillation (Section 3.4 and Supplement S3).

The student starts from the weights of an FLMNet-CF checkpoint taken at the end of an epoch
(converted by ``scripts/make_fork_snapshot.py``), replays the permutation stream up to that
epoch, resets the FuxiCTR stopping counter and starts at ``fork_lr``. None of this changes a
tensor shape, and a run without ``fork_from`` must follow exactly the same trajectory as before.
"""
import dataclasses
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from flmnet import ckpt as CK  # noqa: E402
from flmnet.config import _NO_STRUCT_FIELDS, Config  # noqa: E402
from flmnet.train import _fork_advance_perm, retrain  # noqa: E402
from test_train_smoke import _dataset, C, D  # noqa: E402

pytestmark = pytest.mark.slow

MAKE_FORK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "scripts", "make_fork_snapshot.py")
OVER = {"max_epochs": 6, "bs": 512}
SEED = 110000
SPE = 6                      # ceil(3000 / 512) steps per epoch on the synthetic dataset


def _cfg(tmp, kappa=2.0, **kw):
    kw.setdefault("loss", "cf" if kappa > 0 else "")
    return Config(blind_test=True, world="frappe", L=3, M=1, kappa=float(kappa), C=C, d=D, eval_bs=2048,
                  device="cpu", out=str(tmp), **kw)


def _trunk(tmp_path, over=None):
    """FLMNet-CF run on the synthetic dataset that saves its best checkpoint."""
    d = tmp_path / "trunk"
    d.mkdir(parents=True, exist_ok=True)
    out = retrain(_dataset(), _cfg(d), train_seed=SEED, verbose=False, over=(over or OVER),
                  gate_rows=512, ckpt_dir=str(d))
    return out, str(d)


def _step_snapshot(trunk, tdir):
    """Checkpoint -> fork snapshot at the end of the best epoch; returns ``(path, epoch)``."""
    E = int(trunk["best_epoch"])
    dst = os.path.join(tdir, f"ckpt_s{SEED}_t{E * SPE:08d}.pt")
    r = subprocess.run([sys.executable, MAKE_FORK, "--src", trunk["ckpt"], "--dst", dst,
                        "--best-epoch", str(E), "--spe", str(SPE)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return dst, E


def _teacher(tmp_path, n_tr, name="zT.pt"):
    """Synthetic teacher logits (only used to exercise the code path)."""
    g = torch.Generator().manual_seed(4242)
    p = os.path.join(str(tmp_path), name)
    os.makedirs(str(tmp_path), exist_ok=True)
    torch.save({"zT": torch.randn(n_tr, generator=g, dtype=torch.float32), "n_rows": int(n_tr),
                "kind": "logit_mean", "n_members": 2, "teacher_valid_auc": 0.5}, p)
    return p


def _student(tmp_path, ck, teacher, *, cap=0, fork_lr=1e-4, over=None, verbose=False):
    return retrain(_dataset(), _cfg(tmp_path, kappa=0.0, fork_from=ck, fork_lr=fork_lr, fork_cap=cap,
                                  alpha=1.0, teacher=teacher),
                   train_seed=SEED, verbose=verbose, over=(over or OVER), gate_rows=512)


def test_the_fork_fields_default_to_off():
    c = Config(world="frappe", C=C, d=D)
    assert (c.fork_from, c.fork_lr, c.fork_cap) == ("", 0.0, 0)


def test_unused_teacher_does_not_change_the_trajectory(tmp_path):
    """A teacher file with ``alpha=0`` must not touch any random stream or weight."""
    torch.set_num_threads(1)
    data = _dataset()
    tp = _teacher(tmp_path, int(data.X["tr"].shape[0]))
    a = retrain(data, _cfg(tmp_path / "a"), train_seed=SEED, verbose=False, over=OVER, gate_rows=512)
    b = retrain(_dataset(), _cfg(tmp_path / "b", teacher=tp, alpha=0.0), train_seed=SEED,
                verbose=False, over=OVER, gate_rows=512)
    assert len(a["hist"]) == len(b["hist"])
    for ha, hb in zip(a["hist"], b["hist"]):
        assert set(ha) == set(hb)
        for key in ha:
            assert ha[key] == hb[key], f"{key}: {ha[key]!r} != {hb[key]!r}"
    for key in ("best_valid_auc", "best_epoch", "converged", "gates"):
        assert a[key] == b[key], key
    assert "fork" not in a and "fork" not in b


def test_advancing_the_permutation_stream_matches_the_source_run():
    """After advancing E epochs, the next permutation equals the source run's epoch E+1."""
    n, E = 977, 3
    g1 = torch.Generator().manual_seed(90000 + SEED)
    perms = [torch.randperm(n, generator=g1) for _ in range(E + 1)]
    g2 = torch.Generator().manual_seed(90000 + SEED)
    _fork_advance_perm(g2, n, E, True)
    assert torch.equal(torch.randperm(n, generator=g2), perms[E])
    g3 = torch.Generator().manual_seed(90000 + SEED)
    _fork_advance_perm(g3, n, E - 1, True)
    assert not torch.equal(torch.randperm(n, generator=g3), perms[E])


def test_restore_relaxes_only_kappa_and_records_it(tmp_path):
    from flmnet.tower import SingleTower
    data = _dataset()
    cfg2 = _cfg(tmp_path, kappa=2.0)
    cfg0 = dataclasses.replace(cfg2, kappa=0.0, loss="")
    m2 = SingleTower(data.C, data.vocab, cfg2, "cpu")
    p = os.path.join(str(tmp_path), "k2.pt")
    CK.save(p, m2, cfg2, res={"snapshot_kind": "step", "snapshot_step": 6, "snapshot_epoch": 1.0,
                              "train_seed": SEED})
    blob = CK.load(p)
    m0 = SingleTower(data.C, data.vocab, cfg0, "cpu")
    with pytest.raises(ValueError, match="kappa"):
        CK.restore(blob, m0, cfg0)
    out = {}
    CK.restore(blob, m0, cfg0, allow_kappa_mismatch=True, out=out)
    assert out["kappa_relaxed"] == {"field": "kappa", "snapshot_kappa": 2.0, "run_kappa": 0.0}
    cfgL = dataclasses.replace(cfg0, L=4)
    mL = SingleTower(data.C, data.vocab, cfgL, "cpu")
    with pytest.raises(ValueError, match="checkpoint has L="):
        CK.restore(blob, mL, cfgL, allow_kappa_mismatch=True)
    out2 = {}
    CK.restore(blob, SingleTower(data.C, data.vocab, cfg2, "cpu"), cfg2, allow_kappa_mismatch=True,
               out=out2)
    assert out2 == {}


def test_a_distillation_fork_runs_and_records_everything(tmp_path, capsys):
    torch.set_num_threads(1)
    trunk, tdir = _trunk(tmp_path)
    ck, E = _step_snapshot(trunk, tdir)
    tp = _teacher(tmp_path, int(_dataset().X["tr"].shape[0]))
    fk = _student(tmp_path / "s", ck, tp, verbose=True)
    out = capsys.readouterr().out
    assert "fork from" in out and "cross-seed distillation" in out and "allowed for distillation" in out

    f = fk["fork"]
    for key in ("from", "kind", "step", "epoch", "epoch_completed", "steps_per_epoch", "gen_seed",
                "rule_state", "skipped_gates", "fork_lr", "cap", "capped", "stop_reason",
                "kappa_relaxed", "factory_gates_obs", "epochs_after_fork"):
        assert key in f, key
    assert f["kind"] == "step" and f["epoch"] == E and f["step"] == E * SPE
    assert f["gen_seed"] == 90000 + SEED
    assert f["rule_state"]["best"] is None and f["rule_state"]["bad_stop"] == 0
    assert f["rule_state"]["lr"] == pytest.approx(1e-4) and f["fork_lr"] == pytest.approx(1e-4)
    assert f["kappa_relaxed"] == {"field": "kappa", "snapshot_kappa": 2.0, "run_kappa": 0.0}
    assert fk["distill"] == "mse" and fk["monitor"] == "auc"
    # The first record is the source run's epoch E (same weights, same evaluation).
    assert fk["hist"][0]["epoch"] == float(E)
    assert abs(fk["hist"][0]["valid_auc"] - trunk["hist"][E]["valid_auc"]) <= 1e-6
    assert fk["hist"][0]["lr"] == pytest.approx(1e-4)
    # Initial-weight checks are recorded; failing ones are listed as skipped, never silently dropped.
    obs = f["factory_gates_obs"]
    assert set(obs) == {"std_z_step0", "chain_ratio_step-0"}
    if all(obs.values()):
        assert f["skipped_gates"] == [] and set(obs) <= set(fk["gates"])
    else:
        assert f["skipped_gates"] == sorted(obs) and not (set(obs) & set(fk["gates"]))
    for key in ("mu_gate_step0", "chain_ratio_final", "mu_gate_final"):
        assert key in fk["gates"], key


def test_the_cap_stops_the_run(tmp_path):
    torch.set_num_threads(1)
    trunk, tdir = _trunk(tmp_path)
    ck, E = _step_snapshot(trunk, tdir)
    tp = _teacher(tmp_path, int(_dataset().X["tr"].shape[0]))
    fk = _student(tmp_path / "cap", ck, tp, cap=1, over={**OVER, "max_epochs": 20})
    assert fk["fork"]["capped"] is True and fk["fork"]["stop_reason"] == "cap"
    assert fk["converged"] is False
    assert 0.0 < float(fk["best_valid_auc"]) <= 1.0
    assert len(fk["hist"]) == 2


def test_a_fork_refuses_a_plain_checkpoint(tmp_path):
    trunk, tdir = _trunk(tmp_path)
    with pytest.raises(ValueError, match="snapshot_kind"):
        retrain(_dataset(), _cfg(tmp_path / "bad", fork_from=trunk["ckpt"]), train_seed=SEED,
                verbose=False, over=OVER, gate_rows=512)


@pytest.mark.parametrize("epoch,step,pat", [(7.0, None, "does not match"),
                                            (1.5, 9, "not a multiple of steps_per_epoch")])
def test_inconsistent_or_mid_epoch_snapshots_are_red(tmp_path, epoch, step, pat):
    torch.set_num_threads(1)
    trunk, tdir = _trunk(tmp_path)
    ck, E = _step_snapshot(trunk, tdir)
    blob = CK.load(ck)
    blob["result"]["snapshot_epoch"] = epoch
    if step is not None:
        blob["result"]["snapshot_step"] = step
    bad = str(tmp_path / "bad_ck.pt")
    torch.save(blob, bad)
    with pytest.raises(ValueError, match=pat):
        retrain(_dataset(), _cfg(tmp_path / "bad", fork_from=bad), train_seed=SEED, verbose=False,
                over=OVER, gate_rows=512)


def test_fork_tag_segments():
    from launch import parse_line, tag_of

    def tag(line):
        return tag_of(parse_line(line))

    base = "L=4 M=5 k=2 src=glob init=author flocal=1 fgate=1 fgroups=2 fdepth=2 loss=cf seeds=110000"
    t0 = tag(base)
    assert "-frr" not in t0 and "-fcap" not in t0
    assert tag(base + " fork_cap=0") == t0
    fk = base + " fork_from=~/a/ckpt_s110000_t00153102.pt"
    tf = tag(fk)
    assert "-fork@t153102-o0-frr" in tf
    t1 = tag(fk + " fork_lr=1e-4")
    t2 = tag(fk + " fork_lr=1e-4 fork_cap=30")
    assert len({tf, t1, t2}) == 3
    assert t1 == tf.replace("-o0-frr", "-o0-frr-flr0.0001", 1)
    assert t2 == t1.replace("-flr0.0001", "-flr0.0001-fcap30", 1)
    a = tag(fk + " alpha=1.0 teacher=~/t/zT_m0m1.pt")
    b = tag(fk + " alpha=1.0 teacher=~/t/zT_m0m2.pt")
    assert a != b


def test_fork_fields_are_not_struct_fields(tmp_path):
    from flmnet.tower import SingleTower
    names = {f.name for f in dataclasses.fields(Config)}
    assert {"fork_from", "fork_lr", "fork_cap"} <= names
    assert not ({"fork_from", "fork_lr", "fork_cap"} & set(_NO_STRUCT_FIELDS))
    data = _dataset()
    a = _cfg(tmp_path)
    b = _cfg(tmp_path, fork_from="/x_t00000006.pt", fork_lr=1e-4, fork_cap=30)
    na = sum(p.numel() for p in SingleTower(data.C, data.vocab, a, "cpu").parameters())
    nb = sum(p.numel() for p in SingleTower(data.C, data.vocab, b, "cpu").parameters())
    assert na == nb
