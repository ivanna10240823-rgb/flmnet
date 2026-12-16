#!/usr/bin/env python
r"""Train the runs of a recipe file (``configs/*.txt``) and write one ``run.json`` per run.

    python scripts/launch.py --recipe configs/frappe_cf.txt --data <dataset dir> --out <output dir>
    python scripts/launch.py --recipe configs/frappe_kd.txt --data <dataset dir> --out <output dir> \
        --set teacher=/path/zT_k3.pt fork_from=/path/ckpt_s110000_t00004000.pt --seeds 110008

Recipe format: one run per line (``#`` starts a comment), space-separated ``key=value`` tokens:

    world=frappe L=2 M=13 k=1 d=10 src=glob init=author flocal=1 fgate=1 fgroups=2 fdepth=2 \
        loss=cf ckpt=1 eval_ema=0.99949088 seeds=110008 over:bs=1024 over:lr=8e-3 ...

* ``world`` is the dataset name (``datasets.CSV_DATASETS``); ``--world`` is used when it is absent.
* ``L``, ``M``, ``k`` (kappa) and ``d`` are the model factors; ``src``, ``init``, ``flocal``,
  ``fgate``, ``fgroups`` and ``fdepth`` are passed to ``variant.GateSpec.parse`` (only the FLMNet
  values are accepted; unknown keys are rejected).
* ``loss=cf`` enables the closed-form penalty; ``rho`` is the masking rate (default 0.1).
* ``alpha``, ``teacher``, ``fork_from``, ``fork_lr`` and ``fork_cap`` configure cross-seed
  distillation (MSE on logits, stopping counter reset at the fork). ``distill=mse``,
  ``monitor=auc``, ``fork_order=0`` and ``fork_rule_reset=1`` are accepted for explicitness.
* ``over:key=value`` overrides an entry of the training recipe (``protocol.recipe``). Without
  ``over:stop_rule`` the default strategy is used (``protocol.DEFAULT_STRATEGY``); without
  ``eval_ema`` the default EMA factor ``protocol.DEFAULT_EVAL_EMA`` is used.
* ``--set k=v ...`` appends tokens to every line (later tokens override earlier ones);
  ``--seeds a b`` appends ``seeds=a/b``. Unfilled placeholders such as ``teacher=<TEACHER>`` are
  rejected.

A run whose ``<out>/<tag>/run.json`` already exists is skipped.
"""
import argparse
import dataclasses
import os
import re
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flmnet.config import RHO as RHO_DEFAULT, Config  # noqa: E402
from flmnet.protocol import (DEFAULT_EVAL_EMA, RETRAIN, apply_default_strategy,  # noqa: E402
                             assert_dataset_bs, assert_dataset_eval_ema, assert_dataset_wd,
                             recipe, sched_desc, strategy_waiver)
from flmnet.variant import GateSpec  # noqa: E402

# torch, flmnet.data and flmnet.train are imported in main(): parse_line and tag_of are pure
# string functions and work without torch.

SEEDS = (110000, 110001)
D_DEFAULT = int(Config.d)
FORK_LR_DEFAULT = float(Config.fork_lr)
FORK_CAP_DEFAULT = int(Config.fork_cap)
#: EMA factor used when a line does not set ``eval_ema``.
EVAL_EMA_DEFAULT = float(DEFAULT_EVAL_EMA)
#: Reference value for the tag: any non-zero EMA factor is written as ``-ema=<beta>``.
EVAL_EMA_TAG_BASE = float(Config.eval_ema)

#: ``over:`` keys parsed as integers (other numeric keys are floats, true/false are booleans).
_OVER_INT = ("max_epochs", "bs", "evals_per_epoch", "stop_patience", "sched_epochs", "sched_plateau",
             "budget_patience")
_OVER_STR = ("stop_rule", "sched_shape")
_PLACEHOLDER = re.compile(r"^<[^<>]+>$")
#: Keys that only confirm the released behaviour; any other value is rejected.
_FIXED = {"distill": "mse", "monitor": "auc", "fork_order": "0", "fork_rule_reset": "1", "frr": "1"}


@dataclasses.dataclass
class RecipeLine:
    """One parsed recipe line."""

    L: int = 3
    M: int = 1
    k: float = 0.0
    spec: GateSpec = dataclasses.field(default_factory=GateSpec)
    over: dict = dataclasses.field(default_factory=dict)
    defaulted: frozenset = frozenset()
    seeds: tuple = None
    world: str = ""
    rho: float = RHO_DEFAULT
    rho_f: float = 0.0
    ckpt: bool = False
    loss: str = ""
    alpha: float = 0.0
    teacher: str = ""
    distill: str = ""
    fork_from: str = ""
    fork_lr: float = FORK_LR_DEFAULT
    fork_cap: int = FORK_CAP_DEFAULT
    d: int = D_DEFAULT
    eval_ema: float = EVAL_EMA_DEFAULT
    eval_ema_explicit: bool = False

    @property
    def seed_list(self):
        return list(self.seeds or SEEDS)


def _bool(val):
    return val.lower() in ("1", "true", "yes")


def parse_line(line):
    """Parse one recipe line into a ``RecipeLine``."""
    a = RecipeLine()
    spec_kv = []
    kv = {}
    for tok in line.split():
        key, eq, val = tok.partition("=")
        if not eq:
            raise ValueError(f"recipe token {tok!r} is not of the form key=value")
        kv.pop(key, None)
        kv[key] = val
    for key, val in kv.items():
        if _PLACEHOLDER.match(val):
            raise ValueError(f"recipe placeholder {key}={val} was not filled (use --set {key}=...)")
        if key in _FIXED:
            v = val.lower() if key in ("distill", "monitor") else str(int(val))
            if v != _FIXED[key]:
                raise ValueError(f"{key}={val!r} is not supported; this release uses {key}={_FIXED[key]}")
            if key == "distill":
                a.distill = v
        elif key == "L":
            a.L = int(val)
        elif key == "M":
            a.M = int(val)
        elif key in ("k", "kappa"):
            a.k = float(val)
        elif key == "world":
            a.world = str(val)
        elif key == "loss":
            a.loss = val
        elif key == "rho":
            a.rho = float(val)
        elif key in ("rho_f", "rhof"):
            a.rho_f = float(val)
        elif key == "ckpt":
            a.ckpt = _bool(val)
        elif key == "alpha":
            a.alpha = float(val)
        elif key == "teacher":
            a.teacher = os.path.expanduser(val)
        elif key in ("fork_from", "fork"):
            a.fork_from = os.path.expanduser(val)
        elif key in ("fork_lr", "flr"):
            a.fork_lr = float(val)
        elif key == "fork_cap":
            a.fork_cap = int(val)
        elif key == "d":
            a.d = int(val)
        elif key in ("eval_ema", "ema"):
            a.eval_ema = float(val)
            a.eval_ema_explicit = True
        elif key == "seeds":
            a.seeds = tuple(int(s) for s in val.split("/"))
        elif key.startswith("over:"):
            name = key[len("over:"):]
            a.over[name] = (str(val) if name in _OVER_STR else int(val) if name in _OVER_INT
                            else val.lower() == "true" if val.lower() in ("true", "false") else float(val))
        else:
            spec_kv.append(f"{key}={val}")
    if a.distill and a.alpha <= 0.0:
        raise ValueError("distill=mse requires alpha > 0")
    a.spec = GateSpec.parse(",".join(spec_kv))
    a.defaulted = apply_default_strategy(a.over)
    return a


def sch_segment(over):
    """Tag segment of the budget schedule, e.g. ``-sch=cos40es2``."""
    _se, _sp = int(over.get("sched_epochs", 0)), int(over.get("sched_plateau", 0))
    _es = int(over.get("budget_patience", 0))
    _shape = {"cosine": "cos", "linear": "lin"}.get(str(over.get("sched_shape", "cosine")),
                                                   str(over.get("sched_shape", "cosine")))
    return f"-sch={_shape}{_se}" + (f"p{_sp}" if _sp else "") + (f"es{_es}" if _es else "")


def tag_of(a):
    """Run tag (output directory name); only non-default settings appear in it."""
    t = f"L{a.L}M{a.M}k{a.k:g}_{a.spec.tag()}"
    if str(a.loss):
        t += f"-loss={a.loss}"
    if float(a.rho) != RHO_DEFAULT:
        t += f"-rho{a.rho:g}"
    if float(a.rho_f) != 0.0:
        t += f"-rhof{a.rho_f:g}"
    if float(a.alpha) > 0:
        t += f"-a{float(a.alpha):g}"
        if str(a.teacher):
            t += "-t" + os.path.splitext(os.path.basename(str(a.teacher)))[0]
        t += "-dmse"
    if float(a.eval_ema) != EVAL_EMA_TAG_BASE:
        t += f"-ema={float(a.eval_ema):g}"
    if str(a.over.get("stop_rule", "fuxictr")) == "budget":
        t += sch_segment(a.over)
    if str(a.fork_from):
        b = os.path.basename(str(a.fork_from))
        mt, me = re.search(r"_t(\d+)\.pt$", b), re.search(r"_e(\d+)\.pt$", b)
        t += (f"-fork@t{int(mt.group(1))}" if mt else f"-fork@e{int(me.group(1))}" if me
              else f"-fork@{os.path.splitext(b)[0]}")
        t += "-o0-frr"
        if float(a.fork_lr) != FORK_LR_DEFAULT:
            t += f"-flr{float(a.fork_lr):g}"
    if int(a.fork_cap) != FORK_CAP_DEFAULT:
        t += f"-fcap{int(a.fork_cap)}"
    if int(a.d) != D_DEFAULT:
        t += f"-emb{int(a.d)}"
    for name in sorted(a.over):
        if name in a.defaulted:
            continue
        v = a.over[name]
        t += f"_{name}={v:g}" if isinstance(v, float) else f"_{name}={v}"
    if a.seeds and tuple(a.seeds) != SEEDS:
        t += "_s" + "-".join(str(s) for s in a.seeds)
    return t.replace("emb_init_std", "einit")


def build_config(a, data, out, device=""):
    """``Config`` of one recipe line (validated)."""
    recipe(**a.over)
    cfg = Config(data=data, world=str(a.world), blind_test=True, L=a.L, M=a.M, kappa=a.k,
                 variant=str(a.spec), d=int(a.d), rho=a.rho, rho_f=a.rho_f, ckpt=bool(a.ckpt), loss=a.loss,
                 alpha=float(a.alpha), teacher=str(a.teacher), fork_from=str(a.fork_from),
                 fork_lr=float(a.fork_lr), fork_cap=int(a.fork_cap), eval_ema=float(a.eval_ema),
                 emb_init_std=float(a.over.get("emb_init_std", Config.emb_init_std)),
                 device=device, out=out, tag=tag_of(a))
    return cfg.check()


def dataset_gates(a):
    """Dataset-specific recipe checks (weight decay, batch size, EMA factor)."""
    w = str(a.world)
    assert_dataset_wd(w, a.over.get("wd"), explicit="wd" in a.over)
    _bs = assert_dataset_bs(w, a.over.get("bs"), explicit="bs" in a.over)
    if "bs" not in a.over and int(_bs) != int(RETRAIN["bs"]):
        raise ValueError(f"dataset {w!r} uses bs={int(_bs)}; the recipe line must set over:bs={int(_bs)}")
    _explicit = a.eval_ema_explicit or "eval_ema" in a.over
    _val = a.over["eval_ema"] if "eval_ema" in a.over else a.eval_ema if _explicit else None
    assert_dataset_eval_ema(w, _val, explicit=_explicit)


def read_recipe(path, extra=()):
    """Non-comment lines of a recipe file, each with the ``extra`` tokens appended."""
    with open(path) as f:
        lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    tail = " ".join(extra)
    return [(ln + " " + tail).strip() for ln in lines]


def launch_record(a, line, tag, cfg, res):
    """Summary of the run settings stored in ``run.json``."""
    spec = a.spec
    return {"L": a.L, "M": a.M, "kappa": a.k, "world": str(cfg.world), "variant": str(spec),
            "variant_tag": spec.tag(), "over": dict(a.over), "seeds": a.seed_list, "tag": tag,
            "line": line, "rho": float(a.rho), "omega": float(a.rho) / (1.0 - float(a.rho)),
            "rho_f": float(a.rho_f),
            "omega_f": float(a.rho_f) / (1.0 - float(a.rho_f)) if float(a.rho_f) > 0.0 else 0.0,
            "ckpt": bool(a.ckpt), "loss": str(a.loss), "bs": int(a.over.get("bs", RETRAIN["bs"])),
            "d": int(a.d), "fork_from": str(a.fork_from), "fork_lr": float(a.fork_lr),
            "fork_cap": int(a.fork_cap), "eval_ema": float(a.eval_ema), "alpha": float(a.alpha),
            "teacher": str(a.teacher), "ckpt_paths": [r.get("ckpt") for r in res["runs"]],
            "n_params_tower": res["runs"][0]["n_params_tower"],
            "n_params_emb": res["runs"][0]["n_params_emb"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train every run of a recipe file and write run.json per run")
    ap.add_argument("--recipe", required=True, help="recipe file (configs/*.txt), one run per line")
    ap.add_argument("--data", required=True, help="dataset directory with train/valid/test.csv")
    ap.add_argument("--out", required=True, help="output directory; each run writes <out>/<tag>/")
    ap.add_argument("--world", default="", help="dataset name (a world= token in the line takes precedence; "
                                                "a mismatch is an error)")
    ap.add_argument("--set", nargs="+", default=[], metavar="KEY=VAL",
                    help="tokens appended to every line (fill placeholders, override keys)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="override the seeds (same as --set seeds=a/b)")
    ap.add_argument("--device", default="")
    ap.add_argument("--host_data", action=argparse.BooleanOptionalAction, default=False,
                    help="keep the training split in host memory and copy each batch to the device")
    ap.add_argument("--dry_run", action="store_true", help="parse the recipe and print tags and configs only")
    a = ap.parse_args(argv)
    extra = list(a.set) + ([f"seeds={'/'.join(str(s) for s in a.seeds)}"] if a.seeds else [])
    lines = read_recipe(a.recipe, extra)
    if not lines:
        raise SystemExit(f"recipe file {a.recipe} contains no run")
    parsed = []
    for line in lines:
        p = parse_line(line)
        if a.world and p.world and p.world != a.world:
            raise SystemExit(f"recipe line has world={p.world!r} but --world is {a.world!r}")
        p.world = p.world or a.world or str(Config.world)
        dataset_gates(p)
        parsed.append((line, p))
    worlds = {p.world for _, p in parsed}
    if len(worlds) != 1:
        raise SystemExit(f"a recipe file must use a single dataset, got {sorted(worlds)}")
    os.makedirs(a.out, exist_ok=True)
    if a.dry_run:
        for line, p in parsed:
            tag = tag_of(p)
            cfg = build_config(p, a.data, os.path.join(a.out, tag), a.device)
            print(f"{tag}\n   {cfg.summary()}")
        return 0
    import torch
    from flmnet.data import build
    from flmnet.train import dump_json, retrain_seeds
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    base = Config(data=a.data, world=parsed[0][1].world, blind_test=True, device=dev, out=a.out)
    base.check()
    t0 = time.time()
    data = build(base, dev)
    print(f"dataset ready: {data.summary()} ({time.time() - t0:.0f}s)", flush=True)
    n_bad = 0
    for line, p in parsed:
        tag = tag_of(p)
        outdir = os.path.join(a.out, tag)
        if os.path.exists(os.path.join(outdir, "run.json")):
            print(f"skip {tag}: run.json exists", flush=True)
            continue
        os.makedirs(outdir, exist_ok=True)
        print(f"\n>> {tag}  <- `{line}`  [{time.strftime('%H:%M:%S')}]", flush=True)
        cfg = build_config(p, a.data, outdir, dev)
        t1 = time.time()
        try:
            _waive = strategy_waiver(p.over)
            print(f"\n{'(default strategy) ' if 'stop_rule' in p.defaulted else ''}{sched_desc(p.over)}", flush=True)
            if _waive:
                print(f"note: {_waive}", flush=True)
            res = retrain_seeds(data, cfg, seeds=p.seed_list, tag=f" {tag}", verbose=True,
                                host_data=a.host_data, over=p.over or None, parity=True)
            res["launch"] = launch_record(p, line, tag, cfg, res)
            if res["runs"] and res["runs"][0].get("fork"):
                res["fork"] = res["runs"][0]["fork"]
            if _waive:
                res["parity_waived"] = _waive
            dump_json(os.path.join(outdir, "run.json"), res)
        except Exception:
            n_bad += 1
            with open(os.path.join(outdir, "FAILED.txt"), "w") as f:
                f.write(traceback.format_exc())
            print(f"FAILED: {tag}, see {outdir}/FAILED.txt", flush=True)
            traceback.print_exc()
            continue
        print(f"done: {tag} -> valid AUC {res['valid_auc']:.7f} (range {res['valid_auc_range']:.2e}; "
              f"{'converged' if res['all_converged'] else 'NOT converged'}, "
              f"{'checks passed' if res['all_gates_green'] else 'checks FAILED'}) {time.time() - t1:.0f}s",
              flush=True)
    return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
