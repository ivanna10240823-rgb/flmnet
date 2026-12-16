#!/usr/bin/env python
r"""Write the teacher logits for cross-seed distillation (Section 3.4); trains nothing.

The teacher is the logit mean of K FLMNet-CF checkpoints trained with different seeds,
$z_T = \frac1K \sum_k z^{(k)}$, evaluated with the clean forward pass on every row of the training
split. The output is a float32 vector aligned with the training rows (``train._load_teacher``
checks the row count).

Checks (nothing is written if one fails):

| check | requirement |
|---|---|
| per-member validation AUC | recomputed AUC within ``--tol`` (2e-6) of the checkpoint's ``best_valid_auc`` |
| teacher validation AUC | within ``--tol`` of ``--expect-auc`` when given; otherwise reported only |
| training rows | equal to ``Config.n_train`` of the dataset |
| finite values | no NaN or Inf |

The dataset must be built once and in full: ``flmnet.data.build`` assigns feature ids by
frequency on the training split, so truncating the split would change the encoding.

    python scripts/dump_teacher.py --data <dataset dir> --world frappe --out zT_k3.pt \
        --ckpt run_s110000/ckpt_s110000.pt --ckpt run_s110001/ckpt_s110001.pt \
        --ckpt run_s110002/ckpt_s110002.pt

``--rows N`` is for smoke tests only: it truncates both splits, skips the checks above and marks
the output ``smoke=true`` (such a file cannot be used as a teacher: the row check fails).
The summary is also written to ``<out>.json``.
"""
import argparse
import dataclasses
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from flmnet import ckpt as ckptmod  # noqa: E402
from flmnet.config import Config  # noqa: E402
from flmnet.data import build  # noqa: E402
from flmnet.metrics import _auc  # noqa: E402
from flmnet.tower import SingleTower  # noqa: E402

from _common import md5_file  # noqa: E402

TOL = 2e-6


def load_cf(path, *, data_dir, device):
    """Load an FLMNet-CF checkpoint; returns ``(blob, cfg, meta)``."""
    blob = ckptmod.load(path)
    names = {f.name for f in dataclasses.fields(Config)}
    raw = {k: v for k, v in blob["cfg"].items() if k in names}
    cfg0 = Config(**raw)
    if str(cfg0.loss or "") != "cf":
        raise SystemExit(f"{path}: loss={cfg0.loss!r}; teacher members must be FLMNet-CF checkpoints")
    cfg = dataclasses.replace(cfg0, data=str(data_dir), blind_test=True, device=str(device),
                              out=".", ckpt=False, alpha=0.0, teacher="")
    cfg.check()
    res = blob.get("result") or {}
    meta = {"ckpt": os.path.abspath(path), "md5": md5_file(path),
            "L": int(cfg0.L), "M": int(cfg0.M), "kappa": float(cfg0.kappa),
            "rho": float(cfg0.rho), "loss": str(cfg0.loss or ""),
            "variant": str(cfg0.variant or ""),
            "train_seed": None if res.get("train_seed") is None else int(res["train_seed"]),
            "ckpt_best_valid_auc": res.get("best_valid_auc"),
            "tag": res.get("tag") or blob.get("tag") or os.path.basename(os.path.dirname(os.path.abspath(path)))}
    return blob, cfg, meta


@torch.no_grad()
def forward_split(blob, cfg, data, split, *, device, batch, rows=0):
    """Clean forward pass (evaluation mode, no penalty) on one split; returns ``(z, rows used)``."""
    X = data.X[split]
    xnum = getattr(data, "Xnum", {}).get(split)
    n = int(X.shape[0]) if not rows else min(int(rows), int(X.shape[0]))
    model = SingleTower(data.C, data.vocab, cfg, device).to(device)
    ckptmod.restore(blob, model, cfg)
    model.eval()
    z = torch.empty(n, dtype=torch.float32)
    t0 = time.time()
    for s in range(0, n, batch):
        e = min(s + batch, n)
        if xnum is None:
            zb, _ = model(X[s:e].to(device).long())
        else:
            zb, _ = model(X[s:e].to(device).long(), xnum=xnum[s:e].to(device).float())
        z[s:e] = zb.float().cpu()
        if s and (s // batch) % 100 == 0:
            print(f"      ... {split} {e:,}/{n:,} [{time.time() - t0:.0f}s]", flush=True)
    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return z, n


def main():
    ap = argparse.ArgumentParser(description="Write the logit-mean teacher of K FLMNet-CF checkpoints")
    ap.add_argument("--data", required=True, help="dataset directory")
    ap.add_argument("--world", required=True, help="dataset name (datasets.CSV_DATASETS)")
    ap.add_argument("--out", required=True, help="output file (.pt); a summary is written to the .json next to it")
    ap.add_argument("--ckpt", action="append", required=True, help="member checkpoint (repeat for K members)")
    ap.add_argument("--expect-auc", type=float, default=None,
                    help="expected teacher validation AUC; checked only when given")
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rows", type=int, default=0, help="smoke test only: truncate the splits")
    a = ap.parse_args()
    smoke = bool(a.rows)
    dev = a.device if (a.device != "cuda" or torch.cuda.is_available()) else "cpu"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)

    base = Config(world=a.world, data=a.data, blind_test=True, device=dev, out=".")
    base.check()
    t0 = time.time()
    data = build(base, dev)
    print(f"dataset ready: {data.summary()} ({time.time() - t0:.0f}s)", flush=True)
    n_tr = int(data.X["tr"].shape[0])
    if not smoke and n_tr != int(base.n_train):
        raise SystemExit(f"training split has {n_tr:,} rows, Config.n_train is {base.n_train:,}")
    yv = np.asarray(data.y["valid"].float().cpu().numpy())

    members, z_va_sum, z_tr_sum = [], None, None
    for p in a.ckpt:
        blob, cfg, meta = load_cf(p, data_dir=a.data, device=dev)
        print(f"\n>> member seed={meta['train_seed']} kappa={meta['kappa']:g} md5 {meta['md5']}", flush=True)
        zv, nv = forward_split(blob, cfg, data, "valid", device=dev, batch=a.batch, rows=a.rows)
        auc_v = _auc(yv[:nv], zv.numpy())
        ref = meta.get("ckpt_best_valid_auc")
        d = None if ref is None else float(auc_v - float(ref))
        ok = smoke or (d is not None and abs(d) <= a.tol)
        print(f"    member validation AUC {auc_v:.7f}, checkpoint {ref}, difference "
              f"{'-' if d is None else f'{d:+.2e}'} {'ok' if ok else 'FAILED'}"
              + (" (smoke test: not checked)" if smoke else ""), flush=True)
        if not ok:
            raise SystemExit(f"{p}: recomputed validation AUC differs from the checkpoint by {d:+.2e} "
                             f"> {a.tol:g} (wrong weights or wrong dataset)")
        ztr, ntr = forward_split(blob, cfg, data, "tr", device=dev, batch=a.batch, rows=a.rows)
        z_va_sum = zv if z_va_sum is None else z_va_sum + zv
        z_tr_sum = ztr if z_tr_sum is None else z_tr_sum + ztr
        meta.update({"valid_auc_recomputed": float(auc_v), "valid_auc_delta": d})
        members.append(meta)

    S = float(len(members))
    z_va = z_va_sum / S
    zT = z_tr_sum / S
    auc_ens = _auc(yv[:int(z_va.shape[0])], z_va.numpy())
    d_ens = None if a.expect_auc is None else float(auc_ens - a.expect_auc)
    n_bad = int((~torch.isfinite(zT)).sum())
    gates = {
        "teacher_valid_auc": float(auc_ens),
        "expect_auc": a.expect_auc,
        "delta": d_ens,
        "auc_gate": None if d_ens is None else bool(smoke or abs(d_ens) <= a.tol),
        "n_rows": int(zT.shape[0]),
        "rows_gate": bool(smoke or int(zT.shape[0]) == int(base.n_train)),
        "n_nonfinite": n_bad,
        "finite_gate": bool(n_bad == 0),
        "smoke": smoke,
    }
    print(f"\nteacher ({len(members)} members, logit mean): validation AUC {auc_ens:.7f}, expected "
          f"{a.expect_auc}, difference {d_ens}"
          f" {'(not checked)' if d_ens is None else ('ok' if gates['auc_gate'] else 'FAILED')}"
          + (" (smoke test)" if smoke else "")
          + f"\n    training rows {gates['n_rows']:,} {'ok' if gates['rows_gate'] else 'FAILED'}, "
          f"non-finite {n_bad} {'ok' if gates['finite_gate'] else 'FAILED'}; "
          f"z_T mean {float(zT.mean()):+.6f} std {float(zT.std()):.6f} "
          f"min {float(zT.min()):+.4f} max {float(zT.max()):+.4f}", flush=True)
    if gates["auc_gate"] is False or not all(gates[k] for k in ("rows_gate", "finite_gate")):
        raise SystemExit("teacher checks failed: nothing written")

    blob_out = {"zT": zT, "n_rows": int(zT.shape[0]),
                "kind": "logit_mean", "n_members": len(members), "K": len(members),
                "teacher_valid_auc": float(auc_ens),
                "members": [{"ckpt": m["ckpt"], "md5": m["md5"], "train_seed": m["train_seed"],
                             "seed": m["train_seed"], "tag": m["tag"],
                             "kappa": m["kappa"], "valid_auc_recomputed": m["valid_auc_recomputed"]}
                            for m in members],
                "build": {"data": os.path.abspath(a.data), "n_train": int(base.n_train),
                          "min_count": int(base.min_count), "C": int(base.C), "d": int(base.d),
                          "blind_test": True, "split": "tr", "rows_used": int(zT.shape[0])},
                "gates": gates,
                "smoke": smoke,
                "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    tmp = a.out + ".tmp"
    torch.save(blob_out, tmp)
    os.replace(tmp, a.out)
    back = torch.load(a.out, map_location="cpu", weights_only=True)
    if not torch.equal(back["zT"], zT):
        os.remove(a.out)
        raise SystemExit("the written teacher file does not reload to the same tensor: removed")
    del back
    side = {k: v for k, v in blob_out.items() if k != "zT"}
    side["pt_md5"] = md5_file(a.out)
    side["pt_bytes"] = os.path.getsize(a.out)
    jp = os.path.splitext(a.out)[0] + ".json"
    with open(jp, "w") as f:
        json.dump(side, f, ensure_ascii=False, indent=1)
    print(f"\nteacher -> {a.out} ({side['pt_bytes'] / 1e6:.1f} MB, md5 {side['pt_md5']})\nsummary -> {jp}"
          + ("\nsmoke-test output: do not use it as a teacher" if smoke else ""), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
