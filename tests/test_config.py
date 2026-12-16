r"""``Config``: structural widths are never configuration fields, the field set is fixed, and the
value checks reject inconsistent settings. These tests do not need torch."""
import dataclasses

import pytest

from flmnet.config import LOSS_CHOICES, Config, _NO_STRUCT_FIELDS, _assert_no_struct_field


def test_default_config_passes():
    c = Config()
    assert c.check() is c
    assert c.check().check() is c


def test_no_struct_field_present():
    names = {f.name for f in dataclasses.fields(Config)}
    assert not names & set(_NO_STRUCT_FIELDS)


def test_struct_field_check_turns_red(monkeypatch):
    fake = dataclasses.make_dataclass("FakeCfg", [("h", int, 64)])
    monkeypatch.setattr("flmnet.config.Config", fake)
    with pytest.raises(AssertionError, match="structural widths"):
        _assert_no_struct_field()


def test_config_field_set_is_pinned():
    allowed = {"world", "data", "min_count", "C", "d", "n_train", "n_test", "n_hold", "blind_test", "L",
               "M", "kappa", "rho", "rho_f", "loss", "teacher", "alpha", "ckpt", "variant", "fork_from", "fork_lr",
               "fork_cap", "eval_ema", "emb_init_std", "amp", "eval_bs", "seed", "device", "out", "tag",
               "verbose", "extra"}
    assert {f.name for f in dataclasses.fields(Config)} == allowed
    assert LOSS_CHOICES == ("", "cf")


def test_h_is_not_reachable_through_config():
    assert not hasattr(Config(), "h")
    with pytest.raises(TypeError):
        Config(h=64)


@pytest.mark.parametrize("over,pat", [
    ({"n_hold": 1000}, "n_hold must be 0"),
    ({"amp": True}, "fp32"),
    ({"C": 0, "world": "tiny_fixture"}, r"C \(number of fields\)"),
    ({"C": 40}, "has C=39 fields"),
    ({"n_train": 33_003_327}, "rows in train.csv"),
    ({"n_test": 4_587_168}, "rows in test.csv"),
    ({"d": 0}, "embedding dimension"),
    ({"emb_init_std": 0.0}, "emb_init_std"),
    ({"L": 0}, "number of layers"),
    ({"M": 0}, "gate units per coordinate"),
    ({"kappa": -1.0}, "kappa"),
    ({"kappa": 1.0}, "requires loss='cf'"),
    ({"loss": "se"}, "loss must be one of"),
    ({"variant": "src=self"}, "unsupported tower option"),
    ({"variant": "mask=full"}, "unknown tower option"),
    ({"eval_ema": 1.0}, "eval_ema"),
    ({"eval_ema": -0.5}, "eval_ema"),
    ({"alpha": 0.5}, "requires a teacher"),
    ({"alpha": 1.5, "teacher": "t.pt"}, r"alpha must lie in \[0, 1\]"),
    ({"fork_lr": 1e-4}, "fork_lr > 0 requires fork_from"),
    ({"fork_lr": -1.0}, "fork_lr must be >= 0"),
    ({"fork_cap": 3}, "fork_cap > 0 requires fork_from"),
    ({"fork_cap": -1}, "fork_cap must be >= 0"),
])
def test_value_checks_turn_red(over, pat):
    with pytest.raises(ValueError, match=pat):
        Config(**over).check()


@pytest.mark.parametrize("removed", ["sample", "sample_k", "distill", "monitor", "fork_order",
                                     "fork_rule_reset", "fork_hist", "fork_save_state", "emb_lr_mult",
                                     "a_est", "rdrop_alpha", "rho_role", "gate_src"])
def test_removed_options_are_not_accepted(removed):
    with pytest.raises(TypeError):
        Config(**{removed: 1})


def test_distillation_and_fork_settings_pass():
    Config(world="frappe", alpha=1.0, teacher="zT.pt", fork_from="ckpt_t100.pt", fork_lr=1e-4,
           fork_cap=60).check()


def test_min_count_is_a_dataset_quantity():
    for w, want in (("criteo_x1", 1), ("avazu_x1r", 1), ("frappe", 1), ("kkbox", 10)):
        assert int(Config(world=w).min_count) == want
    c = Config(world="criteo_x1")
    c.check()
    assert int(c.min_count) == 1
    with pytest.raises(ValueError, match="min_categr_count"):
        Config(world="kkbox", min_count=1).check()
    assert int(Config(world="tiny", C=4).min_count) == 1
