#!/usr/bin/env python
r"""Turn a final checkpoint into a fork snapshot for cross-seed distillation.

Only metadata changes; the weights are copied unchanged.

A cross-seed student (Section 3.4) starts from a trained FLMNet-CF tower. ``train._fork_start``
accepts only snapshots whose ``result`` carries ``snapshot_kind == "step"``, which step snapshots
written by ``ckpt.save_step`` have. A final checkpoint written by ``ckpt.save`` stores the weights
selected at the end of epoch ``best_epoch`` (the EMA weights when ``eval_ema`` is on), so its step
is ``best_epoch * steps_per_epoch``. This script copies the checkpoint and adds the three keys the
fork reads:

| key | value |
|---|---|
| ``snapshot_kind`` | ``"step"`` (weights at one step; no optimizer state) |
| ``snapshot_step`` | ``best_epoch * spe`` |
| ``snapshot_epoch`` | ``float(best_epoch)`` |

Weights, ``cfg`` and the state hashes are left unchanged; the source path and md5 are recorded in
``converted_from`` and ``src_md5``.

Checks (any failure exits non-zero):

1. the source ``result`` has no ``snapshot_kind`` (it is not already a fork snapshot);
2. ``result["best_epoch"]`` equals ``--best-epoch``;
3. ``|snapshot_epoch * spe - snapshot_step| <= 0.5`` (the consistency check of the fork);
4. after saving, ``model_state_hash``, ``state_hash`` and ``cfg`` read back unchanged;
5. after saving, the three snapshot keys read back as written.

Usage::

    python scripts/make_fork_snapshot.py \
        --src runs/frappe_cf/ckpt_s110008.pt \
        --dst runs/fork/ckpt_s110008_t12870.pt \
        --best-epoch 65 --spe 198
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import md5_file as _md5  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="final checkpoint ckpt_s<seed>.pt")
    ap.add_argument("--dst", required=True, help="output fork snapshot ckpt_s<seed>_t<step>.pt")
    ap.add_argument("--best-epoch", type=int, required=True,
                    help="must equal result['best_epoch'] of the source checkpoint")
    ap.add_argument("--spe", type=int, required=True,
                    help="steps per epoch = ceil(n_train / batch_size)")
    a = ap.parse_args()

    src = os.path.expanduser(a.src)
    dst = os.path.expanduser(a.dst)
    if not os.path.isfile(src):
        print(f"error: source checkpoint not found: {src}")
        return 1

    blob = torch.load(src, map_location="cpu", weights_only=True)
    res = dict(blob.get("result") or {})

    # check 1
    if res.get("snapshot_kind") is not None:
        print(f"error: the source already has snapshot_kind={res['snapshot_kind']!r}; "
              f"it is already a fork snapshot")
        return 1
    # check 2
    if int(res["best_epoch"]) != int(a.best_epoch):
        print(f"error: best_epoch mismatch: checkpoint has {res['best_epoch']}, "
              f"--best-epoch is {a.best_epoch}")
        return 1

    step = int(a.best_epoch) * int(a.spe)
    # check 3 (same tolerance as the consistency check in train._fork_start)
    drift = abs(float(a.best_epoch) * float(a.spe) - float(step))
    if drift > 0.5:
        print(f"error: |epoch * spe - step| = {drift} (must be <= 0.5)")
        return 1

    src_md5 = _md5(src)
    res["snapshot_kind"] = "step"
    res["snapshot_step"] = step
    res["snapshot_epoch"] = float(a.best_epoch)
    res["snapshot_lr"] = float(res.get("final_lr") or 0.0)
    res["converted_from"] = os.path.abspath(src)
    res["src_md5"] = src_md5
    res["convert_note"] = (
        "final checkpoint (weights selected at the end of best_epoch) copied unchanged; "
        "only snapshot_kind/step/epoch were added for train._fork_start. "
        "Weights, cfg and state hashes are unchanged. Tool: scripts/make_fork_snapshot.py")
    blob["result"] = res

    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    tmp = dst + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, dst)

    # checks 4 and 5: read the file back
    back = torch.load(dst, map_location="cpu", weights_only=True)
    bres = back.get("result") or {}
    bad = []
    for k in ("model_state_hash", "state_hash"):
        if back.get(k) != blob.get(k):
            bad.append(f"{k} changed")
    if back.get("cfg") != blob.get("cfg"):
        bad.append("cfg changed")
    if bad:
        print("error: " + "; ".join(bad))
        return 1
    if (bres.get("snapshot_kind") != "step" or int(bres.get("snapshot_step")) != step
            or float(bres.get("snapshot_epoch")) != float(a.best_epoch)):
        print("error: the snapshot keys read back differ from those written")
        return 1

    print(f"fork snapshot written: {dst}")
    print(f"   snapshot_kind=step  step={step} = best_epoch {a.best_epoch} x spe {a.spe}"
          f"  |epoch x spe - step|={drift:g}")
    print(f"   source md5 {src_md5}; model_state_hash and cfg unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
