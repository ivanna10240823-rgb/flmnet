"""Model checkpoints: the weights of one selected model, its configuration and its result.

A checkpoint stores the model state, the configuration it was trained with and the result dict
of the run. ``model_state_hash`` is a content hash of the weights; ``state_hash`` combines it
with the (optional) training-state hash and is kept for compatibility with earlier results.
"""
from __future__ import annotations

import hashlib
import os

import torch

#: Checkpoint format version; ``load`` rejects any other version.
SCHEMA = 4

#: Configuration fields that must agree between a checkpoint and the model it is loaded into.
RESTORE_KEYS = ("C", "d", "L", "M", "kappa", "variant")


def path_for(outdir, seed):
    """Checkpoint path of one seed inside a run directory."""
    return os.path.join(outdir, f"ckpt_s{int(seed)}.pt")


def _hash_update(h, value):
    """Feed ``value`` into hash ``h`` deterministically (tensors by dtype, shape and bytes)."""
    if isinstance(value, torch.Tensor):
        x = value.detach().cpu().contiguous()
        h.update(b"tensor\x00")
        h.update(str(x.dtype).encode())
        h.update(str(tuple(x.shape)).encode())
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, dict):
        h.update(b"dict\x00")
        for key in sorted(value, key=lambda x: repr(x)):
            _hash_update(h, key)
            _hash_update(h, value[key])
    elif isinstance(value, (list, tuple)):
        h.update(("list" if isinstance(value, list) else "tuple").encode() + b"\x00")
        for item in value:
            _hash_update(h, item)
    else:
        h.update(type(value).__name__.encode() + b"\x00" + repr(value).encode() + b"\x00")


def state_hash(value):
    """SHA-256 content hash of a (nested) state."""
    h = hashlib.sha256()
    _hash_update(h, value)
    return h.hexdigest()


def save(path, model, cfg, res=None, training_state=None):
    """Write a checkpoint atomically; adds the state hashes to ``res`` when it is a dict."""
    model_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    model_hash = state_hash(model_state)
    training_hash = state_hash(training_state) if training_state is not None else None
    joint_hash = state_hash({"model": model_hash, "training": training_hash})
    if isinstance(res, dict):
        res["model_state_hash"] = model_hash
        res["training_state_hash"] = training_hash
        res["state_hash"] = joint_hash
    blob = {"schema": SCHEMA, "world": str(cfg.world), "cfg": cfg.asdict(), "model": model_state,
            "training_state": training_state, "model_state_hash": model_hash,
            "training_state_hash": training_hash, "state_hash": joint_hash, "result": res}
    tmp = str(path) + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)
    return path


def load(path):
    """Load a checkpoint on the CPU (tensors only, ``weights_only=True``)."""
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if int(blob.get("schema", -1)) != SCHEMA:
        raise ValueError(f"checkpoint schema {blob.get('schema')} != {SCHEMA}")
    return blob


def _variant_key(v):
    from .variant import GateSpec
    return str(GateSpec.parse(str(v or "")))


def restore(blob, model, cfg, *, allow_kappa_mismatch=False, out=None):
    """Load the weights of ``blob`` into ``model`` after checking ``RESTORE_KEYS``.

    The tensor shapes would also match for a different ``kappa``; the check prevents loading a
    model trained with another penalty weight by accident. Cross-seed distillation passes
    ``allow_kappa_mismatch=True`` (it starts from an FLMNet-CF snapshot and trains with kappa=0)
    and the difference is reported in ``out['kappa_relaxed']``."""
    old = blob["cfg"]
    relaxed = None
    for key in RESTORE_KEYS:
        if key == "variant":
            got, want = _variant_key(old.get(key, "")), _variant_key(getattr(cfg, key, ""))
        else:
            got, want = old.get(key), getattr(cfg, key, "")
        if got == want:
            continue
        if key == "kappa" and allow_kappa_mismatch:
            relaxed = {"field": "kappa", "snapshot_kappa": float(got), "run_kappa": float(want)}
            continue
        raise ValueError(f"checkpoint has {key}={old.get(key)!r}, the model has {getattr(cfg, key)!r}")
    if relaxed is not None and out is not None:
        out["kappa_relaxed"] = dict(relaxed)
    model.load_state_dict(blob["model"], strict=True)
    model.to(model.device)
    return model
