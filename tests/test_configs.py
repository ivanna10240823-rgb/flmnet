"""The ten recipes in ``configs/``: parsing, dataset checks, ``Config`` validation and the old-to-new tag map
(no torch needed)."""
import csv
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(ROOT, "configs")


def _launch():
    spec = importlib.util.spec_from_file_location("launch", os.path.join(ROOT, "scripts", "launch.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = _launch()


def _rows():
    with open(os.path.join(CONFIGS, "tag_map.tsv")) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def _line(row):
    extra = ([f"teacher=/x/{row['teacher']}", f"fork_from=/x/{row['fork_from']}"]
             if row["teacher"] else [])
    (line,) = L.read_recipe(os.path.join(CONFIGS, row["recipe"]), extra)
    return line


def test_tag_map_covers_all_ten_recipes():
    rows = _rows()
    names = sorted(r["recipe"] for r in rows)
    on_disk = sorted(n for n in os.listdir(CONFIGS) if n.endswith(".txt"))
    assert names == on_disk and len(names) == 10
    assert len({r["new_tag"] for r in rows}) == 10


@pytest.mark.parametrize("row", _rows(), ids=lambda r: r["recipe"])
def test_recipe_tag_and_config(row):
    p = L.parse_line(_line(row))
    L.dataset_gates(p)
    cfg = L.build_config(p, "/nonexistent/data", "/nonexistent/out")
    assert L.tag_of(p) == row["new_tag"] == cfg.tag
    if row["note"] == "same":
        assert row["old_tag"] == row["new_tag"]
    else:
        assert row["old_tag"] != row["new_tag"]
    # Every recipe is single-seed, saves a checkpoint, and uses either the penalty or distillation.
    assert len(p.seed_list) == 1 and p.ckpt
    if row["recipe"].endswith("_cf.txt"):
        assert p.loss == "cf" and p.k > 0 and p.alpha == 0
    else:
        assert p.k == 0 and p.alpha == 1.0 and p.distill == "mse" and p.fork_from


def test_avazu_kappa_and_small_dataset_bs():
    get = {r["recipe"]: L.parse_line(_line(r)) for r in _rows()}
    assert get["avazu_cf.txt"].k == 0.25
    for name in ("frappe_cf.txt", "frappe_kd.txt", "ml1m_cf.txt", "ml1m_kd.txt"):
        assert get[name].over["bs"] == 1024


def test_unfilled_placeholder_is_red():
    (line,) = L.read_recipe(os.path.join(CONFIGS, "frappe_kd.txt"))
    with pytest.raises(ValueError, match="placeholder"):
        L.parse_line(line)


@pytest.mark.parametrize("tok", ["probe=1", "over:eval_ema_shadow=0.99", "co_seed=7", "le_k=2",
                                 "damp_alpha=0.1", "st_seed=3", "traj=1", "rsave=all", "form=dense"])
def test_retired_keys_are_red(tok):
    (line,) = L.read_recipe(os.path.join(CONFIGS, "frappe_cf.txt"))
    with pytest.raises(Exception):
        p = L.parse_line(line + " " + tok)
        L.build_config(p, "/nonexistent/data", "/nonexistent/out")
