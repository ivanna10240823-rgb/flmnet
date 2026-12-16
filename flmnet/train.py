r"""Training loop: trains one tower with the FuxiCTR/BARS recipe and returns a result dict.

The recipe and its checks live in ``protocol.py``. Two stopping rules are supported:

* ``stop_rule="fuxictr"`` (the FuxiCTR single counter): every evaluation without an AUC gain of
  ``min_delta`` multiplies the learning rate by ``lr_decay`` (floor ``min_lr``) and increments a
  counter; training stops after ``stop_patience`` consecutive misses and restores the best weights.
* ``stop_rule="budget"``: a fixed budget of ``sched_epochs`` epochs with a per-step cosine (or
  linear) learning-rate schedule, optionally with early stopping after ``budget_patience`` misses.

The best weights are always selected on the validation split; with ``eval_ema > 0`` evaluation,
selection and the saved checkpoint use the exponential moving average of the weights.

Implementation notes that affect reproducibility:

1. Evaluation points within an epoch are computed directly (``_rhythm``) rather than with
   ``bi % (spe // k)``, which can evaluate twice in a row when the step counts are coprime.
2. ``best_state`` is stored with ``copy=True``: on CPU ``.to("cpu")`` returns the same tensor, and
   the snapshot would otherwise alias the live weights.

Cross-seed distillation (Section 3.4) starts from a step snapshot of a trained FLMNet-CF run
(``fork_from``), replays the permutation stream up to that point, resets the stopping counter and
the best score, and trains with $(1-\alpha)\,\mathrm{BCE} + \alpha\,\mathrm{MSE}(z, z_T)$.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import ckpt as ckptmod
from .data import freeze_pad_rows
from .metrics import _auc
from .protocol import assert_fuxictr_parity, recipe, sched_desc
from .tower import SingleTower, analytic_step0_chain_ratio, analytic_step0_std_z, factory_q0

#: The observed std(z) at step 0 must lie within [1/10, 10] times the analytic value.
STD_Z_BAND = 10.0
#: std(x_L)/std(x_0) must not exceed 10 times its analytic value at initialization.
CHAIN_RATIO_BAND = 10.0


# ----------------------------------------------------------------------------- data helpers
def _valid_split(data, dev, host=False):
    """Validation split used for model selection: ``(X, y, X_numeric or None)``."""
    dev = "cpu" if host else dev
    Xe, ye = data.X["valid"], data.y["valid"]
    Ne = (getattr(data, "Xnum", None) or {}).get("valid")
    return Xe.to(dev).long(), ye.to(dev).float(), None if Ne is None else Ne.to(dev).float()


def _take(X, idx, dev):
    """Gather rows ``idx`` of ``X`` and move them to ``dev``."""
    return X[idx.to(X.device)].to(dev, non_blocking=True)


def _mfwd(model, xb, xnum=None, **kw):
    if xnum is None:
        return model(xb, **kw)
    return model(xb, xnum=xnum, **kw)


def _eval_n(model, X, y, xnum=None, **kw):
    if xnum is None:
        return _eval(model, X, y, **kw)
    return _eval(model, X, y, xnum=xnum, **kw)


def _md5_file(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _load_teacher(path, n_train):
    """Load the teacher logits $z_T$ (one per training row, in training-row order)."""
    pth = os.path.expanduser(str(path))
    if not os.path.exists(pth):
        raise FileNotFoundError(f"teacher file not found: {pth}")
    blob = torch.load(pth, map_location="cpu", weights_only=True)
    zT = blob["zT"] if isinstance(blob, dict) else blob
    zT = torch.as_tensor(zT).reshape(-1).float()
    if int(zT.shape[0]) != int(n_train):
        raise ValueError(f"teacher file {pth} has {int(zT.shape[0]):,} rows, the training split has "
                         f"{int(n_train):,}: the logits are aligned with the training rows")
    if not bool(torch.isfinite(zT).all()):
        raise ValueError(f"teacher file {pth} contains {int((~torch.isfinite(zT)).sum())} NaN/Inf values")
    meta = {"path": pth, "n_rows": int(zT.shape[0]), "md5": _md5_file(pth),
            "teacher_valid_auc": blob.get("teacher_valid_auc") if isinstance(blob, dict) else None,
            "members": blob.get("members") if isinstance(blob, dict) else None}
    return zT, meta


@torch.no_grad()
def _eval(model, X, y, bs=8192, out=None, xnum=None):
    """AUC and log loss of the clean forward pass; with ``out`` also stores the logits."""
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    zs = [_mfwd(model, X[b:b + bs].to(dev, non_blocking=True),
                None if xnum is None else xnum[b:b + bs].to(dev, non_blocking=True))[0]
          for b in range(0, X.shape[0], bs)]
    zc = torch.cat(zs)
    p = torch.sigmoid(zc).float().cpu().numpy()
    yn = y.float().cpu().numpy()
    if was:
        model.train()
    if out is not None:
        out["z"] = zc.detach().float().cpu().reshape(-1)
    ll = float(-(yn * np.log(np.clip(p, 1e-12, 1)) + (1 - yn) * np.log(np.clip(1 - p, 1e-12, 1))).mean())
    return _auc(yn, p), ll


@torch.no_grad()
def tower_stats(model, X, bs=8192, rows=131072, xnum=None):
    """Spread of the tower input, of the carrier after L layers and of the logit."""
    was = model.training
    model.eval()
    dev = next(model.parameters()).device
    n = min(int(rows), int(X.shape[0]))
    s0, sL, zs = [], [], []
    for b in range(0, n, bs):
        z, info = _mfwd(model, X[b:b + bs].to(dev, non_blocking=True),
                        None if xnum is None else xnum[b:b + bs].to(dev, non_blocking=True), return_x=True)
        xL = info["xL"]
        s0.append(float(info["x0"].std()))
        sL.append(float(xL.std()))
        zs.append(float(z.std()))
    if was:
        model.train()
    x0, xL = float(np.mean(s0)), float(np.mean(sL))
    return {"std_x0": x0, "std_xL": xL, "ratio_xL_x0": xL / max(x0, 1e-12), "std_z": float(np.mean(zs)),
            "rows": n}


# ----------------------------------------------------------------------------- shape checks
def _q0_from_recipe(model, R):
    return factory_q0(model.world, model.C, model.d, R["emb_init_std"])


def _check_shape_gates(st, model, where, verbose=True, R=None):
    """Compare std(z) at step 0 and std(x_L)/std(x_0) with their analytic values."""
    out = {}
    q0 = 1.0 if R is None else _q0_from_recipe(model, R)
    ratio_want = analytic_step0_chain_ratio(model.L, model.M, d=model.d, C=model.C, q0=q0)
    if where == "step-0":
        want = analytic_step0_std_z(model.L, model.M, d=model.d, C=model.C, q0=q0)
        lo, hi = want / STD_Z_BAND, want * STD_Z_BAND
        ok = lo <= st["std_z"] <= hi
        out["std_z_step0"] = bool(ok)
        if verbose:
            print(f"    init check: std(z) = {st['std_z']:.4f} (analytic {want:.4f}, band "
                  f"[{lo:.4f}, {hi:.4f}]) {'ok' if ok else 'FAILED'}; std(x0) = {st['std_x0']:.4f}",
                  flush=True)
    hi = ratio_want * CHAIN_RATIO_BAND
    ok = st["ratio_xL_x0"] <= hi
    out[f"chain_ratio_{where}"] = bool(ok)
    if verbose and not ok:
        print(f"    chain check FAILED ({where}): std(x_L)/std(x0) = {st['ratio_xL_x0']:.3f} > {hi:.3f}",
              flush=True)
    return out


# ----------------------------------------------------------------------------- optimizer
def _official_param_groups(model, R):
    """Two parameter groups as in FuxiCTR: weight decay on the embedding table only."""
    emb = {id(p) for m in model.modules() if isinstance(m, torch.nn.Embedding)
           for p in m.parameters(recurse=False)}
    lr, wd = float(R["lr"]), float(R["wd"])
    hit = [p for p in model.parameters() if p.requires_grad and id(p) in emb]
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in emb]
    if not hit or not rest:
        raise ValueError(f"degenerate parameter groups: {len(hit)} embedding, {len(rest)} other")
    return [{"params": hit, "lr": lr, "weight_decay": wd},
            {"params": rest, "lr": lr, "weight_decay": 0.0}]


def _make_opt(groups, R):
    if not bool(R.get("fused_adam", False)):
        return torch.optim.Adam(groups)
    bad = [p for g in groups for p in g["params"] if not (p.is_cuda and p.is_floating_point())]
    if bad:
        raise ValueError(f"fused_adam=True but {len(bad)} parameters are not floating-point CUDA tensors")
    return torch.optim.Adam(groups, fused=True)


def _rhythm(spe, per_epoch):
    """Batch indices (1-based) within an epoch at which an event fires ``per_epoch`` times."""
    if int(per_epoch) <= 0:
        return ()
    k = int(per_epoch)
    return tuple(sorted({max(1, math.ceil(spe * i / k)) for i in range(1, k + 1)}))


def _budget_lr(t, T, T0, lr0, lr_min, shape="cosine"):
    """Learning rate at step t of a budget of T steps with a constant segment of T0 steps."""
    p = 0.0 if t < T0 else (t - T0) / max(1, T - T0)
    if shape == "linear":
        return lr_min + (lr0 - lr_min) * (1.0 - min(1.0, p))
    return lr_min + (lr0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def build_model(data, cfg, dev, train_seed, R):
    """Seed the global generator and build the model (the seed fixes the initialization)."""
    torch.manual_seed(train_seed)
    cfg = dataclasses.replace(cfg, amp=bool(R["amp"]), emb_init_std=float(R["emb_init_std"]))
    cfg.check()
    model = SingleTower(data.C, data.vocab, cfg, dev).to(dev)
    freeze_pad_rows(model, data)
    return model, cfg


# ----------------------------------------------------------------------------- one step
def _fwd_loss_one(model, xb, yb, zt=None, alpha=0.0, xnum=None):
    """Label loss, plus distillation and the closed-form penalty when enabled."""
    z, info = _mfwd(model, xb, xnum)
    bce = F.binary_cross_entropy_with_logits(z, yb)
    loss = bce
    if alpha > 0.0:
        loss = (1.0 - alpha) * bce + alpha * F.mse_loss(z, zt)
    a = model.aux_loss(z, info)
    if a is not None:
        loss = loss + a
    return bce, loss, z


def _fwd_bwd(model, opt, xb, yb, zt=None, alpha=0.0, xnum=None):
    bce, loss, _z = _fwd_loss_one(model, xb, yb, zt=zt, alpha=alpha, xnum=xnum)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    return bce.detach(), loss.detach()


# ----------------------------------------------------------------------------- cross-seed fork
def _fork_advance_perm(g, n, epochs, shuffle):
    """Advance the permutation generator by ``epochs`` epochs, as the source run did."""
    for _ in range(int(epochs)):
        if shuffle:
            torch.randperm(int(n), generator=g)
        else:
            torch.randint(0, int(n), (int(n),), generator=g)
    return g


def _fork_start(model, cfg, R, dev, train_seed, g, n, spe, verbose=True):
    """Load the fork snapshot and set up the stopping rule for the distillation run."""
    path = str(cfg.fork_from)
    blob = ckptmod.load(path)
    res = blob.get("result") or {}
    kind = str(res.get("snapshot_kind", ""))
    if kind != "step":
        raise ValueError(f"{path}: snapshot_kind={kind!r}; fork_from needs a step snapshot "
                         f"(scripts/make_fork_snapshot.py)")
    relax_kappa = float(getattr(cfg, "alpha", 0.0) or 0.0) > 0.0
    rout = {}
    ckptmod.restore(blob, model, cfg, allow_kappa_mismatch=relax_kappa, out=rout)
    ep_raw = float(res["snapshot_epoch"])
    step = int(res.get("snapshot_step") or 0) or int(round(ep_raw * spe))
    if step < 1:
        raise ValueError(f"fork step must be >= 1, got step={step!r}")
    if abs(ep_raw * spe - step) > 0.5:
        raise ValueError(f"snapshot_epoch={ep_raw!r} times steps_per_epoch={spe} does not match "
                         f"snapshot_step={step}: the source run used a different batch size")
    if step % int(spe):
        raise ValueError(f"fork step {step} is not a multiple of steps_per_epoch={spe}: forks start "
                         f"at the end of a full epoch")
    fork_epoch = step // int(spe)
    fork_lr = float(getattr(cfg, "fork_lr", 0.0) or 0.0)
    st = {"best": None, "best_epoch": float("nan"), "best_valid_ll": float("nan"), "bad_stop": 0,
          "lr": fork_lr if fork_lr > 0.0 else float(R["lr"])}
    _fork_advance_perm(g, n, fork_epoch, bool(R["shuffle"]))
    gen_seed = 90000 + int(train_seed)
    fk = {"from": path, "kind": kind, "step": step, "epoch": fork_epoch, "epoch_completed": int(fork_epoch),
          "steps_per_epoch": int(spe), "gen_seed": int(gen_seed),
          "rule_state": {"best": st["best"], "best_epoch": st["best_epoch"], "bad_stop": int(st["bad_stop"]),
                         "lr": float(st["lr"])},
          "skipped_gates": [], "fork_lr": fork_lr, "cap": int(getattr(cfg, "fork_cap", 0) or 0),
          "capped": False, "stop_reason": "", "kappa_relaxed": rout.get("kappa_relaxed")}
    if verbose:
        kr = rout.get("kappa_relaxed")
        print(f"    fork from {os.path.basename(path)} (end of epoch {fork_epoch}, step {step}); stopping "
              f"counter and best score reset, start lr {float(st['lr']):.1e}, cap "
              f"{fk['cap']} epochs (0 = none); permutation stream replayed"
              + (f"; snapshot kappa={kr['snapshot_kappa']:g} differs from kappa={kr['run_kappa']:g} "
                 f"(allowed for distillation)" if kr else ""), flush=True)
    return fk, g


# ----------------------------------------------------------------------------- EMA
def _ema_init(model):
    with torch.no_grad():
        return {nm: p.detach().clone() for nm, p in model.named_parameters()}


def _ema_update(model, ema, beta):
    b = float(beta)
    with torch.no_grad():
        for nm, p in model.named_parameters():
            t = ema.get(nm)
            if t is not None:
                t.mul_(b).add_(p.detach(), alpha=1.0 - b)


@contextlib.contextmanager
def _ema_weights(model, ema):
    """Temporarily swap the EMA weights into the model (evaluation mode inside)."""
    was_training = bool(model.training)
    model.eval()
    saved = []
    for nm, p in model.named_parameters():
        t = ema.get(nm)
        if t is not None:
            saved.append((p, p.data))
            p.data = t
    try:
        yield
    finally:
        for p, d in saved:
            p.data = d
        if was_training:
            model.train()


# ----------------------------------------------------------------------------- training
def train_static(model, data, cfg, R, dev, train_seed=1000, verbose=True, tag="", eval_chunk=0,
                 host_data=False, head="", parity=True, gate_rows=65536):
    """Train ``model`` on ``data`` with recipe ``R``; returns the result dict of one seed."""
    if parity:
        assert_fuxictr_parity(R, cfg)
    blind = bool(getattr(cfg, "blind_test", False))
    if blind == ("te" in data.X):
        raise AssertionError(f"blind_test={blind} but the test split is "
                             f"{'loaded' if 'te' in data.X else 'absent'}")
    bs = int(R["bs"])
    Xtr, ytr = data.X["tr"], data.y["tr"]
    Xtr_n = (getattr(data, "Xnum", None) or {}).get("tr")
    n = int(Xtr.shape[0])
    if Xtr_n is not None and int(Xtr_n.shape[0]) != n:
        raise AssertionError(f"numeric training rows {int(Xtr_n.shape[0]):,} != categorical rows {n:,}")
    alpha = float(getattr(cfg, "alpha", 0.0) or 0.0)
    zT, teacher_meta = None, None
    Xva, yva, Xva_n = _valid_split(data, dev, host=host_data)
    if alpha > 0.0:
        zT, teacher_meta = _load_teacher(getattr(cfg, "teacher", ""), n)
        zT = zT.to(Xtr.device)
    spe = max(1, math.ceil(n / bs))
    ev = frozenset(_rhythm(spe, R["evals_per_epoch"]))
    eval_ema = float(getattr(cfg, "eval_ema", 0.0) or 0.0)
    eval_ema_on = bool(eval_ema > 0.0)
    eval_ema_state = None
    hist_raw = []
    budget_on = str(R.get("stop_rule")) == "budget"
    sched_shape = str(R.get("sched_shape", "cosine"))
    sched_epochs = int(R.get("sched_epochs", 0) or 0)
    sched_plateau = int(R.get("sched_plateau", 0) or 0)
    sched_lr_min = float(R.get("lr_min", 0.0) or 0.0)
    budget_patience = int(R.get("budget_patience", 0) or 0)
    budget_es = False
    ep_lr0 = float(R["lr"])
    if budget_on and str(getattr(cfg, "fork_from", "") or ""):
        raise ValueError("fork_from requires stop_rule=fuxictr (the fork restarts the FuxiCTR counter)")
    ec = int(eval_chunk) if int(eval_chunk or 0) > 0 else int(getattr(cfg, "eval_bs", 8192))
    g = torch.Generator().manual_seed(90000 + train_seed)
    fork = None
    if str(getattr(cfg, "fork_from", "") or ""):
        fork, g = _fork_start(model, cfg, R, dev, train_seed, g, n, spe, verbose=verbose)

    opt = _make_opt(_official_param_groups(model, R), R)
    for _g in opt.param_groups:
        _g["_base_lr"] = float(_g["lr"])
    fork_cap = int(getattr(cfg, "fork_cap", 0) or 0)
    fork_capped = False
    if fork is not None:
        for _g in opt.param_groups:
            _g["_base_lr"] = _g["lr"] = float(fork["rule_state"]["lr"])
    if verbose:
        print(f"  [train{tag}] {head}{n:,} training rows = {spe:,} steps per epoch, "
              f"{int(yva.shape[0]):,} validation rows\n"
              f"    recipe: lr={R['lr']:g} bs={bs} {'shuffle' if R['shuffle'] else 'sampling with replacement'}, "
              f"{R['evals_per_epoch']} evaluation(s) per epoch, clip={R['clip']:g}, wd={R['wd']:g} "
              f"(embedding only), fp32", flush=True)
        if budget_on:
            print(f"    {sched_desc(R)}: budget {sched_epochs} epochs = {sched_epochs * spe:,} steps "
                  f"(constant segment {sched_plateau} epochs), lr {float(R['lr']):g} -> {sched_lr_min:g} "
                  f"({sched_shape})" + (f", early stop after {budget_patience} misses" if budget_patience > 0
                                        else ""), flush=True)
        else:
            print(f"    stopping: FuxiCTR counter, stop after {R['stop_patience']} misses, lr x{R['lr_decay']} "
                  f"on every miss (floor {R['min_lr']:g}), max_epochs={R['max_epochs']:g}", flush=True)
        if str(getattr(cfg, "loss", "") or "") == "cf":
            print(f"    closed-form penalty: kappa={model.kappa:g}, rho={model.rho:g} "
                  f"(omega={model.rho / (1 - model.rho):.6f}); evaluation uses the clean forward pass",
                  flush=True)
        if alpha > 0.0:
            print(f"    cross-seed distillation: alpha={alpha:g}, MSE on logits, teacher "
                  f"{teacher_meta['path']} (md5 {teacher_meta['md5']}, {teacher_meta['n_rows']:,} rows)",
                  flush=True)
    va0, vll0 = _eval_n(model, Xva, yva, xnum=Xva_n, bs=ec)
    st0 = tower_stats(model, Xva, bs=ec, xnum=Xva_n)
    gates = _check_shape_gates(st0, model, where="step-0", verbose=verbose, R=R)
    if fork is not None:
        # The step-0 checks assume initial weights; on a fork they are recorded, not enforced.
        _fg = {k: gates[k] for k in ("std_z_step0", "chain_ratio_step-0") if k in gates}
        fork["factory_gates_obs"] = dict(_fg)
        if not all(_fg.values()):
            for k in _fg:
                gates.pop(k, None)
            fork["skipped_gates"] = sorted(_fg)
    mg0 = model.moment_gates(Xva[:int(gate_rows)], xnum=None if Xva_n is None else Xva_n[:int(gate_rows)])
    gates.update({f"{k}_step0": v for k, v in mg0.items() if k.endswith("_gate")})
    if verbose:
        print(f"    mean check (step 0, {mg0['rows']:,} rows): closed-form mean "
              f"{'equals' if mg0['mu_gate'] else 'DIFFERS FROM'} the clean logit "
              f"(max |mu - z| {mg0['mu_max_abs_gap']:.2e})", flush=True)
    t_fork = int(fork["step"]) if fork is not None else 0
    rec0 = {"step": t_fork, "epoch": t_fork / spe if fork is not None else 0.0, "valid_auc": va0,
            "valid_ll": vll0, "lr": float(opt.param_groups[0]["_base_lr"]), "tower_stats": st0}
    hist = [rec0]
    if eval_ema_on:
        eval_ema_state = _ema_init(model)
        if verbose:
            print(f"    EMA evaluation: beta={eval_ema:g} (mean age {1.0 / (1.0 - eval_ema):,.0f} steps); "
                  f"selection and checkpoint use the EMA weights", flush=True)
    if verbose:
        print(f"    ep {rec0['epoch']:5.2f}  valid AUC {va0:.5f} LL {vll0:.5f}  (before training)", flush=True)
    best, best_state, stop = (-1.0, float("nan")), None, False
    best_sc = -1.0
    best_epoch, best_valid_ll = float("nan"), float("nan")
    acc, acc_n = torch.zeros(2, device=dev), 0
    bad_stop, t, t0 = 0, 0, time.time()
    if fork is not None:
        t = int(fork["step"])
        best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    model.train()
    _max_ep_loop = int(R["max_epochs"])
    if budget_on:
        _max_ep_loop = int(sched_epochs)
    _T, _T0, _lr0 = int(sched_epochs) * int(spe), int(sched_plateau) * int(spe), float(R["lr"])
    for _epoch in range(_max_ep_loop):
        if budget_on:
            ep_lr0 = _budget_lr(t, _T, _T0, _lr0, sched_lr_min, sched_shape)
        perm = torch.randperm(n, generator=g) if R["shuffle"] else torch.randint(0, n, (n,), generator=g)
        perm = perm.to(Xtr.device)
        for bi, b0 in enumerate(range(0, n, bs), start=1):
            if budget_on:
                _lr_t = _budget_lr(t, _T, _T0, _lr0, sched_lr_min, sched_shape)
                for _gp in opt.param_groups:
                    _gp["_base_lr"] = _gp["lr"] = _lr_t
            idx = perm[b0:b0 + bs]
            xb, yb = _take(Xtr, idx, dev), _take(ytr, idx, dev)
            ztb = _take(zT, idx, dev) if zT is not None else None
            xnb = _take(Xtr_n, idx, dev) if Xtr_n is not None else None
            bce, loss = _fwd_bwd(model, opt, xb, yb, zt=ztb, alpha=alpha, xnum=xnb)
            if R["clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(R["clip"]))
            opt.step()
            if eval_ema_on:
                _ema_update(model, eval_ema_state, eval_ema)
            t += 1
            with torch.no_grad():
                acc[0] += bce
                acc[1] += loss
            acc_n += 1
            if bi not in ev:
                continue
            train_lr = float(opt.param_groups[0]["_base_lr"])
            train_lr_end = train_lr
            if budget_on:
                train_lr, train_lr_end = float(ep_lr0), float(opt.param_groups[0]["_base_lr"])
            if eval_ema_on:
                _ev_raw = _eval_n(model, Xva, yva, xnum=Xva_n, bs=ec)
                hist_raw.append([t / spe, _ev_raw[0], _ev_raw[1]])
                with _ema_weights(model, eval_ema_state):
                    va, vll = _eval_n(model, Xva, yva, xnum=Xva_n, bs=ec)
            else:
                va, vll = _eval_n(model, Xva, yva, xnum=Xva_n, bs=ec)
            tr_bce, tr_tot = (acc / max(1, acc_n)).tolist()
            acc.zero_()
            acc_n = 0
            rec = {"step": t, "epoch": t / spe, "valid_auc": va, "valid_ll": vll, "lr": train_lr,
                   "train_bce": tr_bce, "train_loss": tr_tot}
            if budget_on:
                rec["lr_end"] = train_lr_end
            mark = ""
            if va >= best_sc + float(R["min_delta"]):
                best_sc = va
                best, mark = (va, vll), "  <- best"
                best_epoch, best_valid_ll = t / spe, vll
                if eval_ema_on:
                    with _ema_weights(model, eval_ema_state):
                        best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                else:
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                bad_stop = 0
            elif budget_on:
                bad_stop += 1
                mark = f"  miss({bad_stop})" if budget_patience <= 0 else f"  miss({bad_stop}/{budget_patience})"
            else:
                bad_stop += 1
                mark = f"  miss({bad_stop}/{R['stop_patience']})"
                for gp in opt.param_groups:
                    gp["_base_lr"] = max(gp["_base_lr"] * float(R["lr_decay"]), float(R["min_lr"]))
                    gp["lr"] = gp["_base_lr"]
                mark += f" lr->{opt.param_groups[0]['_base_lr']:.1e}"
            hist.append(rec)
            model.tower._field_capture = True
            if verbose:
                print(f"    ep {t / spe:5.2f}  valid AUC {va:.5f} LL {vll:.5f} | train BCE {tr_bce:.5f} "
                      f"(gap {vll - tr_bce:+.5f}){mark}   [{time.time() - t0:5.0f}s]", flush=True)
            if budget_on:
                if budget_patience > 0 and bad_stop >= budget_patience:
                    if verbose:
                        print(f"    budget early stop after {bad_stop} misses", flush=True)
                    budget_es = True
                    break
                continue
            if bad_stop >= int(R["stop_patience"]):
                if verbose:
                    print(f"    converged: {bad_stop} consecutive evaluations without improvement", flush=True)
                stop = True
                break
            if fork is not None and fork_cap and (t - int(fork["step"])) / spe >= float(fork_cap):
                if verbose:
                    print(f"    fork reached its cap of {fork_cap} epochs; keeping the best weights", flush=True)
                fork_capped = True
                break
        if stop or fork_capped or budget_es:
            break
    optimizer_lr_stop = float(opt.param_groups[0]["lr"])
    if best_state is not None:
        model.load_state_dict(best_state)
    pool = "valid" if blind else "te"
    Xd = Xva if blind else data.X["te"]
    Xd_n = Xva_n if blind else (getattr(data, "Xnum", None) or {}).get("te")
    st1 = tower_stats(model, Xd, bs=ec, xnum=Xd_n)
    gates.update(_check_shape_gates(st1, model, where="final", verbose=verbose, R=R))
    mg1 = model.moment_gates(Xd[:int(gate_rows)], xnum=None if Xd_n is None else Xd_n[:int(gate_rows)])
    gates.update({f"{k}_final": v for k, v in mg1.items() if k.endswith("_gate")})
    field_out = model.tower.field_stats()
    if verbose:
        fs1 = mg1.get("field_stats") or {}
        print(f"    mean check (final, {pool}, {mg1['rows']:,} rows): "
              f"{'ok' if mg1['mu_gate'] else 'FAILED'} (max |mu - z| {mg1['mu_max_abs_gap']:.2e}); "
              f"std(x0)={st1['std_x0']:.4f} -> std(x_L)={st1['std_xL']:.4f}, std(z)={st1['std_z']:.4f}",
              flush=True)
        if int(fs1.get("cf_steps", 0)):
            print(f"    penalty over {fs1['cf_steps']:,} steps: mean V {fs1['cf_V_mean']:.4e} "
                  f"(diagonal {fs1['cf_V_diag_mean']:+.4e}, off-diagonal {fs1['cf_V_off_mean']:+.4e}), "
                  f"mean A {fs1['cf_A_mean']:.4e}", flush=True)
    if budget_on:
        _budget_done = bool(spe and t >= int(sched_epochs) * int(spe))
        _stop_reason = "budget" if _budget_done else "budget_es" if budget_es else "fuse"
        _converged = bool(_budget_done or budget_es)
    else:
        _stop_reason, _converged = ("fuxictr" if stop else "fuse"), stop
    out = {"best_valid_auc": best[0], "best_valid_ll": best_valid_ll, "tower_stats_step0": st0,
           "tower_stats_final": st1, "moment_gates_step0": mg0, "moment_gates_final": mg1, "gates": gates,
           "diag_pool": pool, "hist": hist, "train_seed": train_seed, "recipe": R, "blind_test": blind,
           "best_epoch": best_epoch, "epochs_run": t / spe if spe else 0.0,
           "optimizer_lr_end": optimizer_lr_stop, "converged": _converged,
           "final_lr": hist[-1]["lr"] if hist else float("nan"), "stop_reason": _stop_reason}
    out["alpha"] = alpha
    if alpha > 0.0:
        out["distill"], out["monitor"] = "mse", "auc"
    if fork is not None:
        out["fork"] = dict(fork)
        out["fork"]["epochs_after_fork"] = float(t / spe - fork["epoch"]) if spe else 0.0
        out["fork"]["capped"] = bool(fork_capped)
        out["fork"]["stop_reason"] = "cap" if fork_capped else "fuxictr" if stop else "loop_end"
    if eval_ema_on:
        out["hist_raw"] = list(hist_raw)
        out["eval_ema"] = {
            "beta": float(eval_ema), "avg_age_steps": float(1.0 / (1.0 - eval_ema)),
            "avg_age_epochs": float(1.0 / (1.0 - eval_ema) / max(1, spe)),
            "semantics": ("after every opt.step(): theta_ema <- beta*theta_ema + (1-beta)*theta over all "
                          "named_parameters (including the embedding table), starting from theta_0 without "
                          "bias correction; validation, stopping, learning-rate decay decisions, best_state "
                          "and the checkpoint use theta_ema; the decay acts on the optimizer"),
            "note": "hist and best_valid_auc refer to the EMA weights; hist_raw records the raw weights only"}
    if budget_on:
        out["sched"] = {
            "shape": str(sched_shape), "epochs": int(sched_epochs), "plateau": int(sched_plateau),
            "lr0": float(R["lr"]), "lr_min": float(sched_lr_min), "steps_per_epoch": int(spe),
            "lr_end": float(opt.param_groups[0]["_base_lr"]), "stop_reason": str(_stop_reason),
            "semantics": ("before every opt.step() all parameter groups get lr = eta_t with "
                          "p = 0 for t < T0 and (t - T0)/max(1, T - T0) otherwise, "
                          + ("eta_t = eta_min + (eta0 - eta_min)(1 - min(1, p)), " if sched_shape == "linear"
                             else "eta_t = eta_min + (eta0 - eta_min)(1 + cos(pi min(1, p)))/2, ")
                          + "T = E*spe, T0 = E0*spe; no step decay; the best epoch is selected by "
                            "validation AUC"),
            "note": ("budget schedule (differs from the FuxiCTR single counter); max_epochs is not used"
                     + ("; misses are reported only" if budget_patience <= 0
                        else f"; early stop after {int(budget_patience)} misses"))}
        if budget_patience > 0:
            out["sched"]["budget_patience"] = int(budget_patience)
        out["final_epoch_valid_auc"] = hist[-1]["valid_auc"] if hist else float("nan")
        out["final_epoch_valid_ll"] = hist[-1]["valid_ll"] if hist else float("nan")
    if teacher_meta is not None:
        out["teacher"] = teacher_meta
    out["field_stats"] = field_out
    if not blind:
        _Xte_n = (getattr(data, "Xnum", None) or {}).get("te")
        te, tll = _eval_n(model, data.X["te"], data.y["te"], xnum=_Xte_n, bs=ec)
        out["test_auc"], out["test_logloss"] = te, tll
    if verbose:
        allg = all(gates.values())
        if budget_on:
            verdict = "budget early stop" if budget_es else ("budget completed" if _converged else
                                                              "budget NOT completed")
        else:
            verdict = "converged" if stop else f"NOT converged within {R['max_epochs']:g} epochs"
        num = (f"best valid AUC {best[0]:.7f} LL {best_valid_ll:.5f}" if blind
               else f"test AUC {out['test_auc']:.7f} (best valid AUC {best[0]:.7f})")
        print(f"  [result{tag}] {num} at epoch {best_epoch:.2f} (stopped at {out['epochs_run']:.2f}, {verdict}); "
              f"checks {'all passed' if allg else _red_gates(gates)}", flush=True)
    return out


def _red_gates(gates):
    return "FAILED: " + str([k for k, v in gates.items() if not v])


def retrain(data, cfg, dev=None, train_seed=1000, verbose=True, tag="", over=None, eval_chunk=0,
            host_data=False, parity=True, ckpt_dir=None, gate_rows=65536):
    """Build and train one seed; saves the best checkpoint when requested."""
    R = recipe(**(over or {}))
    dev = dev or (cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = build_model(data, cfg, dev, train_seed, R)
    kappa_arm = float(model.kappa)
    head = f"{model.summary()}; "
    if not ckpt_dir and bool(getattr(cfg, "ckpt", False)):
        ckpt_dir = str(cfg.out)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
    out = train_static(model, data, cfg, R, dev, train_seed=train_seed, verbose=verbose, tag=tag,
                       eval_chunk=eval_chunk, host_data=host_data, head=head, parity=parity,
                       gate_rows=gate_rows)
    if ckpt_dir:
        out["ckpt"] = ckptmod.save(ckptmod.path_for(ckpt_dir, train_seed), model, cfg, res=out)
        if verbose:
            print(f"    checkpoint -> {out['ckpt']}", flush=True)
    return {"n_params_tower": model.tower.n_params(), "n_params_emb": model.n_params_emb(),
            "n_params_total": model.n_params(), "flops_per_sample": model.flops_per_sample(),
            "L": model.L, "M": model.M, "kappa": kappa_arm, "rho": model.rho, "cfg": cfg.asdict(), **out}


def retrain_seeds(data, cfg, seeds, tag="", verbose=True, over=None, eval_chunk=0, host_data=False,
                  parity=True, ckpt_dir=None, gate_rows=65536):
    """Train one run per seed and aggregate the selection metric."""
    rs = [retrain(data, cfg, train_seed=s, tag=f"{tag}/seed{s}", verbose=verbose, over=over,
                  eval_chunk=eval_chunk, host_data=host_data, parity=parity, ckpt_dir=ckpt_dir,
                  gate_rows=gate_rows) for s in seeds]
    blind = bool(rs[0].get("blind_test"))
    key = "valid_auc" if blind else "test_auc"
    a = np.array([r["best_valid_auc" if blind else "test_auc"] for r in rs], dtype=np.float64)
    ll = np.array([r["best_valid_ll" if blind else "test_logloss"] for r in rs], dtype=np.float64)
    out = {"runs": rs, "seeds": list(seeds), "blind_test": blind, "metric": key, "L": rs[0]["L"],
           "M": rs[0]["M"], "kappa": rs[0]["kappa"], key: float(a.mean()),
           f"{key}_each": [float(x) for x in a], f"{key}_range": float(a.max() - a.min()),
           "valid_ll" if blind else "test_logloss": float(ll.mean()),
           "all_converged": all(r["converged"] for r in rs),
           "all_gates_green": all(all(r["gates"].values()) for r in rs)}
    if verbose:
        print(f"  == [result{tag}] {'valid' if blind else 'test'} AUC {out[key]:.7f} over {len(a)} seed(s) "
              f"({', '.join(f'{x:.7f}' for x in a)}; range {out[f'{key}_range']:.2e}); "
              f"{'all converged' if out['all_converged'] else 'some runs did NOT converge'}, "
              f"{'all checks passed' if out['all_gates_green'] else 'some checks FAILED'}", flush=True)
    return out


def dump_json(path, obj):
    """Write ``obj`` as JSON (numpy scalars and tensors are converted)."""
    def _d(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, torch.Tensor):
            return o.tolist()
        return str(o)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=_d)
    return path
