"""Evaluate a fixed list of checkpoints on the test split, once each, without any selection.

Importing this module does not import torch.

The roster file (``--roster``) is Markdown with a single heading ``Test roster`` followed by a
table with the columns ``tag``, ``seed`` and ``ckpt md5``. The checkpoints passed with ``--ckpt``
must match the roster exactly. Every checkpoint must first reproduce its recorded validation AUC
(within ``TOL``); only then is the test split read. The sha256 of the roster is stored in each
receipt, and the run fails if the roster or a checkpoint changes during validation.

Receipts are written to ``--out`` as ``reveal_<md5>.json`` (and ``reveal_ensemble_<sha256>.json``
with ``--ensemble``). An ``incomplete`` receipt is written before any test computation, so an
interrupted run cannot be repeated in the same directory; existing receipts are never overwritten.
Use one fixed output directory per evaluation.

``--verify-only`` stops after the validation check: the data are loaded with ``blind_test=True``
(``test.csv`` is not read), no lock is taken and no receipt is written.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#: Tolerance between the recomputed and the recorded validation AUC.
TOL = 2e-6


def file_hash(path, algorithm="md5"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def read_roster(path):
    """Roster file -> (provenance, text); the provenance is its path and sha256."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise ValueError(f"roster check failed: roster file not found: {p}")
    content = p.read_bytes()
    return {"roster_path": str(p), "roster_sha256": hashlib.sha256(content).hexdigest()}, \
        content.decode("utf-8")


def parse_roster(content):
    lines = content.splitlines()
    headings = [i for i, line in enumerate(lines)
                if line.strip().lstrip(chr(35) + "0123456789. ").strip(" *") == "Test roster"]
    if len(headings) != 1:
        raise ValueError("roster check failed: the file must contain exactly one 'Test roster' table")
    rows = []
    for line in lines[headings[0] + 1:]:
        if not line.strip() and not rows:
            continue
        if not line.strip().startswith("|"):
            break
        rows.append([x.strip().strip("`") for x in line.strip().strip("|").split("|")])
    columns = ["tag", "seed", "ckpt md5"]
    if (len(rows) < 3 or sorted(rows[0]) != sorted(columns) or len(rows[1]) != 3
            or not all(re.fullmatch(r":?-{3,}:?", x) for x in rows[1])):
        raise ValueError("roster check failed: need a non-empty table with the columns tag, seed, ckpt md5")
    roster, identities = {}, set()
    for cells in rows[2:]:
        if len(cells) != 3:
            raise ValueError("roster check failed: a table row has the wrong number of cells")
        row = dict(zip(rows[0], cells))
        if not row["tag"] or not re.fullmatch(r"\d+", row["seed"]):
            raise ValueError("roster check failed: tag must be non-empty and seed a non-negative integer")
        md5 = row["ckpt md5"].lower()
        if not re.fullmatch(r"[0-9a-f]{32}", md5):
            raise ValueError("roster check failed: ckpt md5 must be a full 32-digit hex digest")
        identity = (row["tag"], int(row["seed"]))
        if md5 in roster or identity in identities:
            raise ValueError("roster check failed: duplicate md5 or (tag, seed)")
        roster[md5] = {"tag": identity[0], "seed": identity[1], "md5": md5}
        identities.add(identity)
    return roster


def match_checkpoints(paths, roster):
    members = {}
    for path in paths:
        p = Path(path).expanduser().resolve()
        md5 = file_hash(p)
        if md5 in members:
            raise ValueError("roster check failed: the same checkpoint (md5) was given twice")
        members[md5] = str(p)
    if set(members) != set(roster):
        raise ValueError(f"roster check failed: {len(set(roster) - set(members))} roster entries missing, "
                         f"{len(set(members) - set(roster))} checkpoints not in the roster")
    return [dict(row, ckpt=members[md5]) for md5, row in roster.items()]


def receipt_paths(out, members, ensemble=False):
    paths = [Path(out) / f"reveal_{m['md5']}.json" for m in members]
    if ensemble:
        digest = hashlib.sha256("\n".join(sorted(m["md5"] for m in members)).encode()).hexdigest()
        paths.append(Path(out) / f"reveal_ensemble_{digest}.json")
    for path in paths:
        if os.path.lexists(path):
            raise ValueError(f"repeat check failed: receipt {path} exists and is not overwritten")
    return paths


@contextmanager
def reveal_lock(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / ".reveal.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise ValueError("repeat check failed: a lock file exists (concurrent run or interrupted run)") from None
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        lock.unlink()


def admit_valid(actual, expected):
    if expected is None or not all(math.isfinite(float(x)) for x in (actual, expected)):
        raise ValueError("validation check failed: recomputed AUC or best_valid_auc missing or not finite")
    delta = float(actual) - float(expected)
    if abs(delta) > TOL:
        raise ValueError(f"validation check failed: difference {delta:+.8g} exceeds {TOL}; test not computed")
    return delta


def load_snapshot(member, data_dir, device):
    from flmnet import ckpt
    from flmnet.config import Config

    path = member["ckpt"]
    with open(path, "rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest() if hasattr(hashlib, "file_digest") else file_hash(path)
        if digest != member["md5"]:
            raise ValueError("roster check failed: the checkpoint changed after it was verified")
        stream.seek(0)
        blob = ckpt.load(stream)
    result = blob.get("result") or {}
    tag = result.get("tag") or blob.get("tag") or Path(path).parent.name
    if result.get("train_seed") != member["seed"] or tag != member["tag"]:
        raise ValueError("roster check failed: tag or seed of the checkpoint differs from the roster")
    names = {f.name for f in dataclasses.fields(Config)}
    raw = blob["cfg"]
    if any(v for k, v in raw.items() if k not in names):
        raise ValueError("the checkpoint has non-default config fields unknown to this version; refusing to drop them")
    raw = {k: v for k, v in raw.items() if k in names}
    cfg = dataclasses.replace(Config(**raw), data=str(data_dir), device=str(device),
                              blind_test=False, n_test=0, out=".", ckpt=False,
                              alpha=0.0, teacher="")
    cfg.check()
    return blob, cfg


def snapshot_model(blob, cfg, data, device):
    """Rebuild the tower as in training (``blind_test=True``) and restore its weights."""
    from flmnet import ckpt
    from flmnet.tower import SingleTower

    construction_cfg = dataclasses.replace(cfg, blind_test=True)
    model = SingleTower(data.C, data.vocab, construction_cfg, device).to(device)
    ckpt.restore(blob, model, construction_cfg)
    model.eval()
    return model


def verify_members(members, data_dir, device):
    """Check every member on the validation split; return one row per member, raise on failure.

    The data are loaded with ``blind_test=True``, so the test split is never read.
    """
    from flmnet.data import build
    from flmnet.train import _eval_n

    data, dataset_key, rows = None, None, []
    for member in members:
        blob, cfg = load_snapshot(member, data_dir, device)
        cfg = dataclasses.replace(cfg, blind_test=True)
        key = (cfg.world, cfg.C, cfg.n_train, cfg.min_count)
        if data is None:
            dataset_key = key
            data = build(cfg, device)
            if "te" in data.X or "te" in data.y:
                raise ValueError("data check failed: --verify-only must load the data without the test split")
        elif key != dataset_key:
            raise ValueError("data check failed: members use different encodings and cannot share the data")
        model = snapshot_model(blob, cfg, data, device)
        auc, ll = _eval_n(model, data.X["valid"], data.y["valid"], xnum=data.Xnum.get("valid"))
        expected = (blob.get("result") or {}).get("best_valid_auc")
        delta = admit_valid(auc, expected)
        if not math.isfinite(ll):
            raise ValueError("validation check failed: LogLoss is not finite")
        rows.append(dict(member, valid_auc=auc, valid_logloss=ll, ckpt_best_valid_auc=expected,
                         valid_auc_delta=delta, n_valid=int(data.X["valid"].shape[0])))
        print(f"[valid] {member['tag']} s{member['seed']} recomputed AUC={auc:.12f} "
              f"recorded {float(expected):.12f} diff {delta:+.3e} logloss={ll:.12f} "
              f"n={rows[-1]['n_valid']}", flush=True)
        del model, blob
    return rows


def atomic_finish(path, payload):
    """Atomically replace a receipt claimed by this run with its final content."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def evaluate_members(members, data_dir, device, paths, provenance, ensemble=False):
    import torch
    from flmnet.data import build
    from flmnet.train import _eval, _eval_n

    data, dataset_key, valid, valid_sum = None, None, [], None
    for member in members:
        blob, cfg = load_snapshot(member, data_dir, device)
        key = (cfg.world, cfg.C, cfg.n_train, cfg.min_count)
        if data is None:
            dataset_key = key
            data = build(cfg, device)
            if cfg.blind_test or "te" not in data.X or "te" not in data.y:
                raise ValueError("data check failed: the test split is missing")
        elif key != dataset_key:
            raise ValueError("data check failed: members use different encodings and cannot share the data")
        model = snapshot_model(blob, cfg, data, device)
        logits = {} if ensemble else None
        # _eval_n passes the numeric field values (Criteo) to the model; with xnum=None it is
        # plain _eval.
        auc, ll = _eval_n(model, data.X["valid"], data.y["valid"],
                          xnum=data.Xnum.get("valid"), out=logits)
        expected = (blob.get("result") or {}).get("best_valid_auc")
        delta = admit_valid(auc, expected)
        if not math.isfinite(ll):
            raise ValueError("validation check failed: LogLoss is not finite")
        valid.append({"valid_auc": auc, "valid_logloss": ll,
                      "ckpt_best_valid_auc": expected, "valid_auc_delta": delta})
        if ensemble:
            valid_sum = logits["z"] if valid_sum is None else valid_sum + logits["z"]
        del model, blob

    current, _ = read_roster(provenance["roster_path"])
    if current != {k: provenance[k] for k in current}:
        raise ValueError("roster check failed: the roster file changed during validation")
    for member in members:
        if file_hash(member["ckpt"]) != member["md5"]:
            raise ValueError("roster check failed: a checkpoint changed during validation")
    common = dict(provenance, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                  data=str(Path(data_dir).expanduser().resolve()), device=str(device),
                  n_train=int(data.X["tr"].shape[0]), n_valid=int(data.X["valid"].shape[0]),
                  n_test=int(data.X["te"].shape[0]))
    for path in paths:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(dict(common, status="incomplete"), stream, ensure_ascii=False)
            stream.flush()
            os.fsync(stream.fileno())

    test_sum = None
    for member, va, path in zip(members, valid, paths):
        blob, cfg = load_snapshot(member, data_dir, device)
        model = snapshot_model(blob, cfg, data, device)
        logits = {} if ensemble else None
        auc, ll = _eval_n(model, data.X["te"], data.y["te"],
                          xnum=data.Xnum.get("te"), out=logits)
        payload = dict(common, **member, **va, status="complete", test_auc=auc, test_logloss=ll)
        atomic_finish(path, payload)
        if ensemble:
            test_sum = logits["z"] if test_sum is None else test_sum + logits["z"]
        del model, blob

    if ensemble:
        class Logits(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

            def forward(self, x):
                return x.reshape(-1), None

        k = len(members)
        va, vl = _eval(Logits(), (valid_sum / k).reshape(-1, 1), data.y["valid"])
        ta, tl = _eval(Logits(), (test_sum / k).reshape(-1, 1), data.y["te"])
        atomic_finish(paths[-1], dict(common, status="complete", ensemble_K=k,
                      ensemble_members=members, ensemble_kind="logit_mean",
                      ensemble_note="ensemble of the members, not a single tower", ensemble_valid_auc=va,
                      ensemble_valid_logloss=vl, ensemble_test_auc=ta, ensemble_test_logloss=tl))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roster", required=True,
                        help="roster file (Markdown with a 'Test roster' table)")
    parser.add_argument("--data", required=True, help="dataset directory with train.csv, valid.csv, test.csv")
    parser.add_argument("--ckpt", required=True, action="append", help="checkpoint file; repeat for each roster entry")
    parser.add_argument("--out", required=True, help="output directory for the receipts")
    parser.add_argument("--device", default="cpu", help="evaluation device")
    parser.add_argument("--ensemble", action="store_true",
                        help="also report the ensemble that averages the members' logits")
    parser.add_argument("--verify-only", action="store_true",
                        help="stop after the validation check (test.csv is not read, no receipt is written)")
    args = parser.parse_args(argv)
    if args.verify_only and args.ensemble:
        raise ValueError("--ensemble cannot be combined with --verify-only")
    provenance, content = read_roster(args.roster)
    members = match_checkpoints(args.ckpt, parse_roster(content))
    out = Path(args.out).expanduser().resolve()
    receipt_paths(out, members, args.ensemble)
    if args.verify_only:
        verify_members(members, os.path.expanduser(args.data), args.device)
        print(f"--verify-only: all {len(members)} checkpoints passed the validation check; test not read")
        return 0
    provenance["tool_sha256"] = file_hash(__file__, "sha256")
    with reveal_lock(out):
        paths = receipt_paths(out, members, args.ensemble)
        evaluate_members(members, os.path.expanduser(args.data), args.device,
                         paths, provenance, args.ensemble)
    print(f"done: {len(members)} member receipts" + (" and one ensemble receipt" if args.ensemble else ""))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        raise SystemExit(2)
