"""Shared test setup: put the repository root and ``scripts/`` on the path (works without ``pip install``)
and provide small helpers used by several test files."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def pre_default_tag(line, tag):
    r"""Remove the two default-strategy segments (``-ema=0.9999`` and ``-sch=cos40es2``) from ``tag``, but only
    those that the recipe line does not set explicitly, so that assertions can use the shorter tag."""
    from launch import EVAL_EMA_DEFAULT, sch_segment
    from flmnet.protocol import DEFAULT_STRATEGY
    toks = {tok.partition("=")[0] for tok in line.split()}
    if not toks & {"eval_ema", "ema"}:
        tag = tag.replace(f"-ema={EVAL_EMA_DEFAULT:g}", "", 1)
    if "over:stop_rule" not in toks:
        tag = tag.replace(sch_segment(DEFAULT_STRATEGY), "", 1)
    return tag
