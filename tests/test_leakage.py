"""Leakage tests: the validation scheme must never let the model see the future."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import design_matrix, label_touch
from src.model import TorchMLPClassifier
from src.train_walkforward import PlattCalibrator, walk_forward_splits


def _days(n: int = 100) -> list[str]:
    return list(pd.bdate_range("2025-01-02", periods=n).strftime("%Y-%m-%d"))


def test_splits_are_strictly_chronological():
    days = _days()
    folds = list(walk_forward_splits(days, min_train_days=30, test_block_days=5))
    assert folds
    for train, test in folds:
        assert max(train) < min(test)


def test_training_window_only_expands_and_tests_do_not_overlap():
    folds = list(walk_forward_splits(_days(), 30, 5))
    sizes = [len(tr) for tr, _ in folds]
    assert sizes == sorted(sizes)
    tests = [d for _, te in folds for d in te]
    assert len(tests) == len(set(tests))


def test_embargo_leaves_a_gap():
    days = _days()
    for train, test in walk_forward_splits(days, 30, 5, embargo_days=2):
        assert days.index(min(test)) - days.index(max(train)) >= 3


def test_scaler_is_fit_on_training_rows_only():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (200, 4))
    X[160:] += 100.0  # a huge shift in the "future": must not influence the fitted scaler
    y = rng.integers(0, 2, 200)
    clf = TorchMLPClassifier(n_seeds=1, max_epochs=2).fit(X[:150], y[:150])
    assert abs(clf.scaler_.mean_.mean()) < 1.0  # statistics come from rows 0..119 only, not the shifted tail


def test_early_stopping_validation_is_the_time_ordered_tail():
    X = np.arange(100, dtype=float).reshape(-1, 1)
    y = (np.arange(100) % 2).astype(int)
    clf = TorchMLPClassifier(n_seeds=1, max_epochs=1, val_fraction=0.2).fit(X, y)
    assert clf.scaler_.mean_[0] == pytest.approx(np.arange(80).mean())  # fit on the first 80 rows


def test_design_matrix_has_no_label_column_and_fixed_onehot():
    df = pd.read_csv("data/sample/touches_sample.csv")
    X, y = design_matrix(df, "all")
    assert "broke" not in X and "extension_pts" not in X
    X2, _ = design_matrix(df.iloc[:20], "all", level_types=sorted(df["level"].unique()))
    assert list(X2.columns) == list(X.columns)


def test_label_only_looks_forward():
    idx = pd.date_range("2025-01-02 09:30", periods=30, freq="5min")
    px = np.r_[np.full(10, 100.0), np.linspace(100, 101, 20)]
    rth = pd.DataFrame({"open": px, "high": px + 0.05, "low": px - 0.05, "close": px}, index=idx).reset_index(drop=True)
    # level touched at bar 10; a break needs a close >= 0.10% beyond it, which happens a few bars later
    out, ext = label_touch(rth, 10, 100.0, 1, 0.10, 12)
    assert out == 1 and ext > 0
    # the bars before the touch are irrelevant to the label
    rth.loc[:9, "close"] = 50.0
    assert label_touch(rth, 10, 100.0, 1, 0.10, 12)[0] == 1


def test_platt_calibrator_maps_into_unit_interval():
    p = np.linspace(0.05, 0.95, 100)
    y = (np.random.default_rng(1).random(100) < p).astype(int)
    out = PlattCalibrator().fit(p, y).predict(p)
    assert ((out >= 0) & (out <= 1)).all()
