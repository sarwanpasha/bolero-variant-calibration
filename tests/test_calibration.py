"""Tests for the CS-CVC calibration benchmark."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_benchmark as rb  # noqa: E402


def test_ece_perfect_calibration_is_near_zero():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.99, 200_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    assert rb.compute_ece(y, p, n_bins=10) < 0.01


def test_ece_detects_miscalibration():
    p = np.full(1000, 0.9)
    y = np.zeros(1000, dtype=int)
    y[:500] = 1
    assert rb.compute_ece(y, p) == pytest.approx(0.4, abs=1e-6)


def test_hierarchical_beta_is_monotone_and_bounded():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 3000)
    strata = rng.choice(["Neuron|REGULATORY", "Glia|REGULATORY", "Neuron|INTRONIC", "Glia|INTERGENIC"], 3000)
    y = (rng.uniform(size=3000) < p ** 1.5).astype(int)
    cal = rb.HierarchicalBetaCalibrator().fit(p, y, strata)
    grid = np.linspace(0.01, 0.99, 50)
    for g in np.unique(strata):
        out = cal.predict(grid, np.array([g] * grid.size))
        assert np.all((out > 0) & (out < 1))
        assert np.all(np.diff(out) >= -1e-9)


def test_unseen_stratum_falls_back_to_global_curve():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.05, 0.95, 2000)
    strata = rng.choice(["A", "B"], 2000)
    y = (rng.uniform(size=2000) < p).astype(int)
    cal = rb.HierarchicalBetaCalibrator().fit(p, y, strata)
    out = cal.predict(p, np.array(["UNSEEN"] * 2000))
    assert np.all(np.isfinite(out))
    assert np.all((out > 0) & (out < 1))


def test_delong_identical_predictors_have_zero_difference():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    s = rng.normal(size=400) + y
    diff, z, pval = rb.delong_roc_test(y, s, s)
    assert diff == pytest.approx(0.0, abs=1e-12)
    assert pval == pytest.approx(1.0)


def test_delong_better_predictor_is_significant():
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 1500)
    good = y + rng.normal(scale=0.6, size=1500)
    weak = y + rng.normal(scale=2.5, size=1500)
    diff, z, pval = rb.delong_roc_test(y, good, weak)
    assert diff > 0
    assert pval < 0.01


@pytest.mark.skipif(not (ROOT / "data" / "zeng2024_bolero_enriched.parquet").exists(),
                    reason="benchmark data not downloaded")
def test_prepared_benchmark_integrity():
    df, feats = rb.prepare_data()
    assert len(df) == 3383
    assert df["Chromosome"].nunique() == 22
    assert set(df["Tissue"].unique()) == {"Neuron", "Glia"}
    assert set(df["label"].unique()) <= {0, 1}
    assert (df.loc[df["label"] == 1, "PIP"] > 0.5).all()
    for cols in feats.values():
        for c in cols:
            assert c in df.columns


def test_no_hardcoded_workspace_paths():
    for name in ["fetch_data.py", "run_benchmark.py", "make_figures.py"]:
        assert "/workspace" not in (ROOT / name).read_text()
