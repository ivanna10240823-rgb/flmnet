r"""EMA weights for evaluation, stopping and the saved checkpoint (``config.eval_ema`` =
$\beta_{\rm eval}$).

Semantics:

> after every ``opt.step()``, for all ``model.parameters()`` (including the embedding table,
> updated densely): $\theta_{\rm ema}\leftarrow\beta\theta_{\rm ema}+(1-\beta)\theta$;
> $\theta_{\rm ema}$ starts at $\theta_0$, without bias correction.
> The validation pass at the end of each epoch uses $\theta_{\rm ema}$: the stopping rule is
> unchanged but reads the EMA validation AUC, so ``best_valid_auc``, ``best_epoch``, ``converged``
> and ``hist`` follow the EMA model, and ``ckpt_s<seed>.pt`` stores the EMA weights.
> Learning-rate cuts still act on the optimizer (raw model).
> The raw model is also evaluated each epoch and recorded in ``hist_raw`` only.

* EM-G1: ``eval_ema=0`` changes nothing: the three EMA functions are never called, ``hist`` and the
  result keys are unchanged, the tag is unchanged (catches: results of older runs no longer
  comparable)
* EM-G2: the recursion equals $\beta\theta_{\rm ema}+(1-\beta)\theta$ exactly, starts at $\theta_0$,
  no bias correction (catches: a different average than documented)
* EM-G3: with EMA on, stopping, cuts, ``best`` and ``hist`` read the EMA metric; raw only goes to
  ``hist_raw`` (catches: the run does not measure what it claims)
* EM-G4: ``best_state`` (and the saved checkpoint) is taken while $\theta_{\rm ema}$ is loaded
  (catches: reported numbers and saved weights from different models)
* EM-G5: ``Config.check()``: $\beta$ outside $(0,1)$ fails (catches: an undefined setting running
  silently)

EM-G1 (tags, parsing) and EM-G5 need no torch; the rest needs torch and scikit-learn and is
skipped per test (``skipif``; a module-level ``importorskip`` would also skip the torch-free
tests).
"""
import sys
from pathlib import Path

import pytest

from flmnet.config import Config, _NO_STRUCT_FIELDS
from flmnet.protocol import FUXICTR_PARITY

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

#: Criteo dataset ($C{=}39$, $d{=}10$).
C_B, D_B = 39, 10
#: Base recipe line: the field-local tower with ``fgate(2,2)``.
V3_LINE = ("L=4 M=5 k=2 src=glob init=author flocal=1 loss=cf "
           "fgate=1 fgroups=2 fdepth=2 over:emb_init_std=1e-4 seeds=110000")
#: Two values of beta (mean age about 2000 and 5000 steps).
BETAS = (0.9995, 0.9998)


def _tag(line):
    """Recipe line -> tag (``scripts/launch.py``)."""
    import launch as sv
    return sv.tag_of(sv.parse_line(line))


# ============================================== EM-G1: tags and the two tables
def test_em_g1_tag_token_only_appears_when_eval_ema_is_not_zero():
    r"""EM-G1, tags: $\beta\ne0$ adds ``-ema=<beta>`` to the tag; $\beta=0$ adds nothing.

    Runs that differ only in beta must not share a directory, and the tags of runs with EMA
    off must stay unchanged.
    """
    # Without `eval_ema` a line uses beta = 0.9999 (`protocol.DEFAULT_EVAL_EMA`). The tag
    # segment follows the actual value relative to `EVAL_EMA_TAG_BASE` = 0, so only an explicit 0
    # adds nothing, and the default line has the same tag as an explicit `eval_ema=0.9999`.
    base = _tag(V3_LINE + " eval_ema=0")
    assert "ema=" not in base, f"EMA off must not add an ema segment: {base}"
    assert "-ema=0.9999" in _tag(V3_LINE), _tag(V3_LINE)
    assert _tag(V3_LINE) == _tag(V3_LINE + " eval_ema=0.9999")
    tags = set()
    for b in BETAS + (0.9,):
        got = _tag(V3_LINE + f" eval_ema={b}")
        assert f"-ema={b:g}" in got, f"beta={b}: tag lacks -ema={b:g}: {got}"
        assert "ema=" in got, "the tag must contain `ema=`"
        assert got != base
        tags.add(got)
    assert len(tags) == 3, "the three tags must differ"
    # the alias `ema=` and the full name `eval_ema=` give the same tag
    assert _tag(V3_LINE + " ema=0.9995") == _tag(V3_LINE + " eval_ema=0.9995")
    # a fork uses the FuxiCTR counter (SC-G7), so it needs `over:stop_rule=fuxictr` explicitly
    forked = _tag(V3_LINE + " eval_ema=0.9995 fork_from=/x/fork_state_s110000_drop.pt "
                            "fork_order=0 fork_cap=8 over:stop_rule=fuxictr")
    assert "-ema=0.9995-fork@" in forked, forked


def test_em_g1_queue_line_reaches_config_and_the_two_bearing_tables_are_untouched():
    r"""EM-G1, configuration: ``eval_ema`` reaches ``Config`` and is in neither table.

    It is a training option that changes no tensor shape, so it is not in
    ``config._NO_STRUCT_FIELDS`` (structural quantities) nor in ``protocol.FUXICTR_PARITY``
    (the protocol settings).
    """
    import launch as sv
    assert sv.parse_line(V3_LINE + " eval_ema=0.9995").eval_ema == 0.9995
    # a recipe line defaults to beta = 0.9999; the `Config` field defaults to 0
    from flmnet.protocol import DEFAULT_EVAL_EMA
    assert sv.parse_line(V3_LINE).eval_ema == 0.9999 == DEFAULT_EVAL_EMA == sv.EVAL_EMA_DEFAULT
    assert sv.parse_line(V3_LINE + " eval_ema=0").eval_ema == 0.0 == float(Config.eval_ema)
    assert sv.EVAL_EMA_TAG_BASE == 0.0
    assert "eval_ema" not in _NO_STRUCT_FIELDS
    assert "eval_ema" not in FUXICTR_PARITY
    assert float(Config(C=C_B, d=D_B).eval_ema) == 0.0


def test_em_g1_search_variants_passes_eval_ema_into_config_and_run_json():
    r"""``scripts/launch.py`` passes ``eval_ema`` into ``Config`` and always records it in
    the ``launch`` block of the result."""
    src = (ROOT / "scripts" / "launch.py").read_text(encoding="utf-8")
    assert "eval_ema=float(a.eval_ema)" in src
    assert '"eval_ema": float(a.eval_ema)' in src
    # the default comes from `protocol.DEFAULT_EVAL_EMA`, the tag base from the `Config` default
    assert 'EVAL_EMA_DEFAULT = float(DEFAULT_EVAL_EMA)' in src
    assert 'EVAL_EMA_TAG_BASE = float(Config.eval_ema)' in src


# ===================================================== EM-G5: Config.check()
def _v3_cfg(**kw):
    base = dict(C=C_B, d=D_B, loss="cf", kappa=2.0,
                variant="src=glob,init=author,flocal=1,fgate=1,fgroups=2,fdepth=2")
    base.update(kw)
    return Config(**base)


@pytest.mark.parametrize("beta", [-0.1, -1.0, 1.0, 1.5, 2.0])
def test_em_g5_beta_out_of_the_open_interval_goes_red(beta):
    r"""EM-G5: $\beta$ must be ``0`` (off) or in the open interval $(0,1)$.

    $\beta{=}1$ would freeze $\theta_{\rm ema}$ at the start and $\beta{<}0$ has no meaning.
    ``0`` is the off value (the ``Config.eval_ema`` default) and is tested below.
    """
    with pytest.raises(ValueError, match="eval_ema must be 0"):
        _v3_cfg(eval_ema=beta).check()


def test_em_g5_the_off_sentinel_and_the_legal_ladder_pass():
    r"""``0`` (off), the two values above and the common 0.9 / 0.99 pass."""
    for b in (0.0, 0.9, 0.99, 0.999) + BETAS:
        assert _v3_cfg(eval_ema=b).check() is not None, f"beta={b:g} rejected"


# ==================================================================== tests that need torch
# No module-level `pytest.importorskip`: it would also skip the torch-free tests above.
try:
    import torch
    import sklearn                                                    # noqa: F401
    _HAS_TORCH = True
except Exception:                                                     # pragma: no cover
    torch = None
    _HAS_TORCH = False

needs_torch = pytest.mark.skipif(
    not _HAS_TORCH, reason="needs torch")

if _HAS_TORCH:
    from flmnet import train as TR                                     # noqa: E402
    from flmnet.train import retrain                                   # noqa: E402
    from test_train_smoke import _dataset, C, D                         # noqa: E402
else:                                                                 # pragma: no cover
    C, D = 10, 10

OVER = {"max_epochs": 2, "bs": 512}
SEED = 110000


def _cfg_run(tmp, **kw):
    base = dict(blind_test=True, world="frappe", L=3, M=1, kappa=2.0, loss="cf", C=C, d=D, eval_bs=2048,
                device="cpu", out=str(tmp))
    base.update(kw)
    return Config(**base)


@needs_torch
@pytest.mark.slow
def test_em_g1_the_ema_path_is_never_entered_when_off(tmp_path, monkeypatch):
    r"""With ``eval_ema=0``, ``_ema_init``, ``_ema_update`` and ``_ema_weights`` are never
    called.

    The three are replaced by stand-ins that raise, and a full ``retrain`` is run.
    """
    def boom(*a, **kw):                                               # noqa: E306
        raise AssertionError("EMA evaluation is off but an EMA function was called")
    for nm in ("_ema_init", "_ema_update", "_ema_weights"):
        monkeypatch.setattr(TR, nm, boom)
    out = retrain(_dataset(), _cfg_run(tmp_path / "off"), train_seed=SEED, verbose=False,
                  over=OVER, gate_rows=512)
    assert "hist_raw" not in out, "EMA off must not write `hist_raw`"
    assert "eval_ema" not in out, "EMA off must not write an `eval_ema` block"


@needs_torch
@pytest.mark.slow
def test_em_g1_off_is_bitwise_identical_to_not_having_the_field(tmp_path):
    r"""``eval_ema=0.0`` given explicitly gives the same run as omitting it: every key and float
    of ``hist``, ``best_valid_auc``, ``gates`` and the top-level keys agree."""
    torch.set_num_threads(1)
    a = retrain(_dataset(), _cfg_run(tmp_path / "a"), train_seed=SEED, verbose=False,
                over=OVER, gate_rows=512)
    b = retrain(_dataset(), _cfg_run(tmp_path / "b", eval_ema=0.0), train_seed=SEED,
                verbose=False, over=OVER, gate_rows=512)
    assert set(a) == set(b), f"top-level keys differ: {sorted(set(a) ^ set(b))}"
    assert a["best_valid_auc"] == b["best_valid_auc"]
    assert a["best_epoch"] == b["best_epoch"]
    assert a["converged"] == b["converged"]
    assert len(a["hist"]) == len(b["hist"])
    for ha, hb in zip(a["hist"], b["hist"]):
        assert set(ha) == set(hb)
        for key in ha:
            assert ha[key] == hb[key], f"{key} differs: {ha[key]!r} != {hb[key]!r}"


# ==================================================== EM-G2: recursion, start, no bias correction
@needs_torch
def test_em_g2_the_recurrence_is_exactly_beta_theta_plus_one_minus_beta():
    r"""EM-G2: two steps computed by hand agree with the implementation exactly, start at
    $\theta_0$, and use no bias correction.

    * exact: following ``_ema_update`` (``mul_(beta)`` then ``add_(theta, alpha=1 - beta)``);
    * algebra: $\theta_{\rm ema}^{(2)}=\beta^2\theta_0+\beta(1-\beta)\theta_1+(1-\beta)\theta_2$
      (``allclose``: a different floating-point path);
    * no bias correction: after one step $\theta_{\rm ema}=\beta\theta_0+(1-\beta)\theta_1$,
      not $\theta_1$ (an Adam-style $1/(1-\beta^t)$ correction would give $\theta_1$).
    """
    from flmnet.train import _ema_init, _ema_update
    g = torch.Generator().manual_seed(7)

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.rand(5, 3, generator=g))

    m, beta = _M(), 0.9
    th0 = m.w.detach().clone()
    ema = _ema_init(m)
    assert torch.equal(ema["w"], th0), "the start must be theta_0"

    with torch.no_grad():
        m.w.copy_(torch.rand(5, 3, generator=g))
    th1 = m.w.detach().clone()
    _ema_update(m, ema, beta)
    ref1 = th0.clone().mul_(beta).add_(th1, alpha=1.0 - beta)
    assert torch.equal(ema["w"], ref1), "first step differs"
    assert not torch.equal(ema["w"], th1), "the first step equals theta_1: bias correction"

    with torch.no_grad():
        m.w.copy_(torch.rand(5, 3, generator=g))
    th2 = m.w.detach().clone()
    _ema_update(m, ema, beta)
    ref2 = ref1.clone().mul_(beta).add_(th2, alpha=1.0 - beta)
    assert torch.equal(ema["w"], ref2), "second step differs"
    closed = beta ** 2 * th0 + beta * (1 - beta) * th1 + (1 - beta) * th2
    assert torch.allclose(ema["w"], closed, rtol=0, atol=1e-6)


@needs_torch
def test_em_g2_the_update_covers_every_parameter_including_the_embedding_table():
    r"""EM-G2: the EMA covers all ``named_parameters()`` (including the embedding table, updated
    densely) but no ``named_buffers()``."""
    from flmnet.train import _ema_init, _ema_update, _ema_weights

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(11, 4)
            self.lin = torch.nn.Linear(4, 1)
            self.register_buffer("buf", torch.ones(4))

    m = _M()
    ema = _ema_init(m)
    assert set(ema) == {nm for nm, _ in m.named_parameters()}
    assert "emb.weight" in ema and "buf" not in ema
    th0_emb = m.emb.weight.detach().clone()
    with torch.no_grad():
        m.emb.weight.add_(1.0)          # the whole table changes (dense), not only the accessed rows
        m.buf.mul_(3.0)
    _ema_update(m, ema, 0.5)
    assert torch.equal(ema["emb.weight"], th0_emb.clone().mul_(0.5)
                       .add_(m.emb.weight.detach(), alpha=0.5))
    # inside the block the parameters are the EMA copy, buffers are the live ones
    with _ema_weights(m, ema):
        assert torch.equal(m.emb.weight.data, ema["emb.weight"])
        assert torch.equal(m.state_dict()["emb.weight"], ema["emb.weight"])
        assert float(m.state_dict()["buf"][0]) == 3.0
        assert m.training is False, "the EMA pass must run in eval()"
    assert not torch.equal(m.emb.weight.data, ema["emb.weight"]), "weights not restored on exit"


# ==================================================== EM-G3 / EM-G4: stopping reads EMA, saving stores EMA
class _ScriptedEval:
    r"""Replace ``train._eval`` by a script that returns predefined ``(auc, ll)`` pairs in order.

    With EMA on, each epoch evaluates raw first, then EMA (the raw pass only goes to
    ``hist_raw``); the step-0 pass happens before $\theta_{\rm ema}$ exists and uses raw.
    """

    def __init__(self, pairs):
        self.pairs, self.i = list(pairs), 0

    def __call__(self, model, X, y, bs=8192, zt=None, out=None):
        assert self.i < len(self.pairs), f"script exhausted (call {self.i})"
        auc, ll = self.pairs[self.i]
        self.i += 1
        return (float(auc), float(ll))


@needs_torch
@pytest.mark.slow
def test_em_g3_the_stop_rule_reads_the_ema_metric_not_the_raw_one(tmp_path, monkeypatch):
    r"""EM-G3: with EMA and raw moving in opposite directions, the cut and the stop happen at
    the epochs decided by EMA, and ``best`` comes from the EMA curve.

    Script (``stop_patience=2``, ``min_delta=1e-6``):

    | epoch | raw (``hist_raw`` only) | EMA (``hist`` and the counter) | rule |
    |---|---|---|---|
    | 0 (step 0) | 0.50 | - | instrument only |
    | 1 | 0.60 | **0.70** | improves: best = 0.70 at ep1 |
    | 2 | **0.80** | 0.60 | miss (1/2): lr x 0.1 |
    | 3 | **0.90** | 0.55 | miss (2/2): stop |

    raw keeps improving: a rule reading raw would report ``best=0.90`` at ep3 and never cut.
    """
    torch.set_num_threads(1)
    real_eval = TR._eval
    script = _ScriptedEval([(0.50, 0.50),                      # step 0 (raw)
                           (0.60, 0.40), (0.70, 0.30),         # ep1: raw, ema
                           (0.80, 0.20), (0.60, 0.35),         # ep2: raw, ema
                           (0.90, 0.10), (0.55, 0.36)])        # ep3: raw, ema
    monkeypatch.setattr(TR, "_eval", script)
    out = retrain(_dataset(), _cfg_run(tmp_path / "on", eval_ema=0.9), train_seed=SEED,
                  verbose=False, over={**OVER, "max_epochs": 5}, gate_rows=512)
    # ---- `hist` follows the EMA curve (the step-0 entry is raw) ----
    assert [h["valid_auc"] for h in out["hist"]] == [0.50, 0.70, 0.60, 0.55]
    # ---- `hist_raw` follows raw, entries `[epoch, auc, ll]` ----
    assert len(out["hist_raw"]) == 3
    for rec in out["hist_raw"]:
        assert len(rec) == 3, f"`hist_raw` entries must be [epoch, auc, ll]: {rec}"
    assert [r[1] for r in out["hist_raw"]] == [0.60, 0.80, 0.90]
    assert [r[2] for r in out["hist_raw"]] == [0.40, 0.20, 0.10]
    assert [r[0] for r in out["hist_raw"]] == [1.0, 2.0, 3.0]
    # ---- reported numbers and stopping follow EMA ----
    assert out["best_valid_auc"] == 0.70 and out["best_epoch"] == 1.0
    assert out["converged"] is True
    assert out["epochs_run"] == 3.0, "the stop did not happen at the epoch decided by EMA"
    # ---- `hist` has the same keys as with EMA off (`hist_raw` is a separate key) ----
    #   restore the real `_eval` first: the run used 7 calls (step 0 + 3 epochs x 2).
    assert script.i == 7, f"number of `_eval` calls changed: {script.i} (expected 1 + 3 x 2)"
    monkeypatch.setattr(TR, "_eval", real_eval)
    base = retrain(_dataset(), _cfg_run(tmp_path / "off2"), train_seed=SEED, verbose=False,
                   over=OVER, gate_rows=512)
    assert set(out["hist"][0]) == set(base["hist"][0])
    assert set(out["hist"][-1]) == set(base["hist"][-1])
    assert out["eval_ema"]["beta"] == 0.9


@needs_torch
@pytest.mark.slow
def test_em_g4_the_saved_checkpoint_is_the_ema_weight_not_the_raw_one(tmp_path, monkeypatch):
    r"""EM-G4: ``best_state`` (restored at the end and saved as ``ckpt_s<seed>.pt``) is taken
    while $\theta_{\rm ema}$ is loaded.

    Two pieces of evidence:
    * position: in an improving epoch ``_ema_weights`` is entered twice (evaluation and saving),
      otherwise once, so the weights are saved inside the block;
    * saved file: with the same seed, data and recipe, the checkpoints with EMA on and off
      differ (with beta = 0.9 $\theta_{\rm ema}$ lags behind raw).
    """
    torch.set_num_threads(1)
    real = TR._ema_weights
    calls = {"n": 0}

    def spy(model, ema):
        calls["n"] += 1
        return real(model, ema)
    monkeypatch.setattr(TR, "_ema_weights", spy)
    on = retrain(_dataset(), _cfg_run(tmp_path / "on", eval_ema=0.9), train_seed=SEED,
                 verbose=False, over=OVER, gate_rows=512, ckpt_dir=str(tmp_path / "on"))
    n_ep = len(on["hist"]) - 1
    n_best = sum(1 for h in on["hist"][1:] if h["valid_auc"] == on["best_valid_auc"])
    assert calls["n"] >= n_ep + n_best, (
        f"`_ema_weights` entered {calls['n']} times ({n_ep} epochs, {n_best} improvements)"
        f"; `best_state` was not taken inside the block")
    monkeypatch.setattr(TR, "_ema_weights", real)
    off = retrain(_dataset(), _cfg_run(tmp_path / "off"), train_seed=SEED, verbose=False,
                  over=OVER, gate_rows=512, ckpt_dir=str(tmp_path / "off"))
    sa = torch.load(on["ckpt"], map_location="cpu", weights_only=False)["model"]
    sb = torch.load(off["ckpt"], map_location="cpu", weights_only=False)["model"]
    assert set(sa) == set(sb)
    assert not torch.equal(sa["emb.weight"], sb["emb.weight"]), (
        "EMA on and off saved identical checkpoints: the raw weights were saved")
