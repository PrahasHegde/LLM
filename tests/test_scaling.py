"""Scaling-study helpers: the fits recover known laws, and the run recipe matches Tier 2."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import scaling  # noqa: E402


def test_fit_power_recovers_exact_law():
    x = np.array([1e6, 3e6, 1e7, 3e7])
    p = scaling.fit_power(x, 50.0 * x ** -0.2)
    assert p["alpha"] == pytest.approx(0.2, rel=1e-9)
    assert p["A"] == pytest.approx(50.0, rel=1e-9)


def test_fit_saturating_recovers_irreducible_loss():
    x = np.array([1e6, 3e6, 1e7, 3e7, 1e8])
    y = 1.7 + 400.0 * x ** -0.35
    p = scaling.fit_saturating(x, y, grid=20000)
    assert p["E"] == pytest.approx(1.7, abs=2e-3)
    assert p["alpha"] == pytest.approx(0.35, rel=1e-2)
    assert float(scaling.predict(p, 1e9)) == pytest.approx(1.7 + 400.0 * 1e9 ** -0.35, rel=1e-3)


def test_sizes_follow_the_tier2_recipe():
    stats = [scaling.model_stats(s) for s in scaling.SIZES.values()]
    params = [s["params"] for s in stats]
    assert params == sorted(params)
    for s in stats:
        assert s["tokens"] % scaling.BATCH_TOKENS == 0
        assert s["tokens"] / s["params"] == pytest.approx(scaling.TOKENS_PER_PARAM, rel=0.01)
    for s in scaling.SIZES.values():
        assert s.n_embd % s.n_head == 0 and s.n_embd // s.n_head == 64
        assert 6e-4 <= s.lr <= 3e-3


def test_train_cmd_sets_size_and_budget(tmp_path):
    s = scaling.SIZES["s1"]
    cmd = scaling.train_cmd("s1", s, tmp_path)
    args = dict(zip(cmd[2::2], cmd[3::2]))
    assert args["--n_embd"] == "128" and args["--n_layer"] == "4" and args["--data_dir"] == "data/fineweb"
    assert int(args["--max_steps"]) == scaling.model_stats(s)["steps"]
    assert scaling.train_cmd("s1", s, tmp_path, max_steps=7)[cmd.index("--max_steps") + 1] == "7"
