"""Expanding-window walk-forward validation.

Rules enforced here (and checked in tests/test_leakage.py):
  * splits are made on *trading days*, never on rows, so one session is never half train / half test;
  * every test block lies strictly after its training window (optionally separated by an embargo);
  * scalers / imputers / calibrators are fit on training data only, inside each fold;
  * probability calibration (Platt) is fit on the most recent slice of the training window, never on test data;
  * there is no random train_test_split anywhere.

Usage:
    python -m src.train_walkforward --data data/sample/touches_sample.csv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from .config import load_config
from .features import LABEL, design_matrix
from .model import build_models


def walk_forward_splits(days: list[str], min_train_days: int, test_block_days: int,
                        embargo_days: int = 0) -> Iterator[tuple[list[str], list[str]]]:
    """Yield (train_days, test_days) with an expanding training window.

    `days` must be sorted. With embargo_days = e, the last e days before each test block are dropped
    from training (useful if labels ever overlap across sessions).
    """
    n = len(days)
    start = min_train_days
    while start < n:
        test = days[start:start + test_block_days]
        train = days[:max(start - embargo_days, 0)]
        if len(train) >= min_train_days - embargo_days and test:
            yield train, test
        start += test_block_days


class PlattCalibrator:
    """Sigmoid calibration: logistic regression on the logit of the raw probability."""

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return self.lr_.predict_proba(self._logit(p))[:, 1]

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).reshape(-1, 1)


def _fit_predict(model: Any, Xtr, ytr, Xte) -> np.ndarray:
    m = clone(model)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def run_walk_forward(dataset: pd.DataFrame, cfg: dict[str, Any], feature_set: str | None = None) -> pd.DataFrame:
    """Run all models through the walk-forward loop and return out-of-sample predictions (long format)."""
    wf = cfg["walk_forward"]
    feature_set = feature_set or wf["feature_set"]
    dataset = dataset.sort_values(["date"], kind="stable").reset_index(drop=True)
    X_all, y_all = design_matrix(dataset, feature_set)  # one-hot layout is fixed across folds
    days = sorted(dataset["date"].unique())
    models = build_models(cfg)
    out: list[pd.DataFrame] = []

    for fold, (train_days, test_days) in enumerate(walk_forward_splits(
            days, wf["min_train_days"], wf["test_block_days"], wf["embargo_days"])):
        tr = dataset["date"].isin(train_days).to_numpy()
        te = dataset["date"].isin(test_days).to_numpy()
        assert dataset.loc[tr, "date"].max() < dataset.loc[te, "date"].min(), "train must precede test"
        Xtr, ytr, Xte, yte = X_all[tr].to_numpy(), y_all[tr].to_numpy(), X_all[te].to_numpy(), y_all[te].to_numpy()
        if len(np.unique(ytr)) < 2:
            logging.warning("fold %d skipped: a single class in the training window", fold)
            continue

        # calibration slice = the most recent days of the training window
        n_cal_days = max(int(len(train_days) * wf["calibration_fraction"]), 1)
        cal_days = set(train_days[-n_cal_days:])
        is_cal = dataset.loc[tr, "date"].isin(cal_days).to_numpy()
        fold_preds = {"prior": np.full(len(yte), ytr.mean())}  # trivial baseline: always the training base rate

        for name, model in models.items():
            fold_preds[name] = _fit_predict(model, Xtr, ytr, Xte)
            if wf["calibrate"] and len(np.unique(ytr[~is_cal])) == 2 and len(np.unique(ytr[is_cal])) == 2:
                m = clone(model).fit(Xtr[~is_cal], ytr[~is_cal])
                cal = PlattCalibrator().fit(m.predict_proba(Xtr[is_cal])[:, 1], ytr[is_cal])
                fold_preds[f"{name}_cal"] = cal.predict(m.predict_proba(Xte)[:, 1])

        meta = dataset.loc[te, ["date", "level"]].reset_index(drop=True)
        for name, p in fold_preds.items():
            out.append(meta.assign(fold=fold, model=name, y=yte, proba=p,
                                   extension_pts=dataset.loc[te, "extension_pts"].to_numpy()))
        logging.info("fold %d | train %s..%s (%d days) | test %s..%s (%d touches)", fold, train_days[0],
                     train_days[-1], len(train_days), test_days[0], test_days[-1], int(te.sum()))
    if not out:
        raise ValueError("Not enough days for a single walk-forward fold; lower walk_forward.min_train_days.")
    return pd.concat(out, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/sample/touches_sample.csv", help="touch dataset CSV")
    parser.add_argument("--config", default=None)
    parser.add_argument("--feature-set", choices=["base", "physics_simple", "all"], default=None)
    parser.add_argument("--out", default=None, help="where to write the OOS predictions CSV")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    dataset = pd.read_csv(args.data)
    preds = run_walk_forward(dataset, cfg, args.feature_set)
    reports = Path(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else reports / "oos_predictions.csv"
    preds.to_csv(out, index=False)
    logging.info("Saved %d out-of-sample predictions -> %s", len(preds), out)
    if not args.no_report:
        from .evaluate import evaluate_predictions, write_report
        summary = evaluate_predictions(preds)
        print(summary.round(3).to_string())
        write_report(preds, summary, reports)


if __name__ == "__main__":
    main()
