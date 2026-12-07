"""Out-of-sample evaluation of the walk-forward predictions.

Only predictions made on data the model had never seen are scored here. Metrics:
  * discrimination: ROC-AUC (with a day-block bootstrap interval), F1, accuracy vs. majority-class baseline
  * probability quality: Brier score, log loss, expected calibration error, reliability diagram
  * errors: confusion matrix
  * a deliberately crude risk/return proxy: take the side the model favours when it is confident,
    +1 unit if right, -1 if wrong (even odds, no costs, no slippage). It is NOT a backtest of a strategy;
    it only turns "how often is the model right when it is confident" into Sharpe / drawdown numbers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             roc_auc_score)

CONFIDENCE = 0.60  # act only if P(break) >= 0.60 (bet on break) or <= 0.40 (bet on hold)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def bootstrap_auc(df: pd.DataFrame, n: int = 300, seed: int = 0) -> tuple[float, float]:
    """95% interval for the AUC, resampling whole trading days (touches in one day are correlated)."""
    rng = np.random.default_rng(seed)
    groups = {d: g for d, g in df.groupby("date")}
    days = list(groups)
    vals = []
    for _ in range(n):
        sample = pd.concat([groups[d] for d in rng.choice(days, len(days))])
        if sample["y"].nunique() == 2:
            vals.append(roc_auc_score(sample["y"], sample["proba"]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def signal_returns(df: pd.DataFrame, threshold: float = CONFIDENCE) -> pd.Series:
    """Daily sum of the +1/-1 payoffs of the confident calls (see module docstring)."""
    long_break = df["proba"] >= threshold
    long_hold = df["proba"] <= 1 - threshold
    payoff = np.where(long_break, np.where(df["y"] == 1, 1, -1), np.where(long_hold, np.where(df["y"] == 0, 1, -1), 0))
    return pd.Series(payoff, index=df.index).groupby(df["date"]).sum()


def risk_return(daily: pd.Series) -> dict[str, float]:
    if daily.empty or daily.std() == 0:
        return {"sharpe_proxy": np.nan, "max_drawdown": 0.0, "hit_rate": np.nan, "n_trades": 0}
    equity = daily.cumsum()
    return {"sharpe_proxy": float(daily.mean() / daily.std() * np.sqrt(252)),
            "max_drawdown": float((equity - equity.cummax()).min()), "total": float(equity.iloc[-1])}


def evaluate_predictions(preds: pd.DataFrame, threshold: float = CONFIDENCE) -> pd.DataFrame:
    """One row of metrics per model."""
    rows = []
    for name, df in preds.groupby("model", sort=False):
        y, p = df["y"].to_numpy(), df["proba"].to_numpy()
        label = (p >= 0.5).astype(int)
        two_classes = len(np.unique(y)) == 2
        lo, hi = bootstrap_auc(df) if two_classes and name != "prior" else (np.nan, np.nan)
        confident = (p >= threshold) | (p <= 1 - threshold)
        rr = risk_return(signal_returns(df, threshold))
        rows.append({
            "model": name, "n_oos": len(df),
            "auc": (0.5 if name == "prior" else roc_auc_score(y, p)) if two_classes else np.nan, "auc_lo": lo, "auc_hi": hi,
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-4, 1 - 1e-4), labels=[0, 1]),
            "ece": expected_calibration_error(y, p),
            "accuracy": accuracy_score(y, label), "majority_acc": max(y.mean(), 1 - y.mean()),
            "f1": f1_score(y, label, zero_division=0),
            "coverage": float(confident.mean()), **{k: rr.get(k, np.nan) for k in ("sharpe_proxy", "max_drawdown", "total")},
        })
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------------------
# Plots + markdown report
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_auc(summary: pd.DataFrame, path: Path) -> None:
    plt = _plt()
    s = summary.drop(index="prior", errors="ignore")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(s.index, s["auc"], color="#3f6fb5", width=0.55,
           yerr=[s["auc"] - s["auc_lo"], s["auc_hi"] - s["auc"]], capsize=3)
    ax.axhline(0.5, color="k", ls="--", lw=1)
    ax.set_ylim(0.3, 0.9)
    ax.set_ylabel("out-of-sample ROC-AUC (95% day-block bootstrap)")
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_reliability(preds: pd.DataFrame, path: Path, models: list[str]) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for m in models:
        d = preds[preds["model"] == m]
        if d.empty:
            continue
        q = pd.qcut(d["proba"], q=min(8, d["proba"].nunique()), duplicates="drop")
        g = d.groupby(q, observed=True).agg(p=("proba", "mean"), f=("y", "mean"))
        ax.plot(g["p"], g["f"], marker="o", label=m)
    ax.set_xlabel("predicted P(break)")
    ax.set_ylabel("observed break frequency")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(preds: pd.DataFrame, model: str, path: Path) -> None:
    plt = _plt()
    d = preds[preds["model"] == model]
    cm = confusion_matrix(d["y"], (d["proba"] >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(3.8, 3.5))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set_xticks([0, 1], ["hold", "break"])
    ax.set_yticks([0, 1], ["hold", "break"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(model, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_equity(preds: pd.DataFrame, path: Path, models: list[str]) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in models:
        d = preds[preds["model"] == m]
        if not d.empty:
            ax.plot(signal_returns(d).cumsum().to_numpy(), label=m)
    ax.set_ylabel("cumulative +1/-1 payoff (proxy, no costs)")
    ax.set_xlabel("out-of-sample trading days")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(preds: pd.DataFrame, summary: pd.DataFrame, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "metrics.csv")
    shown = [m for m in ("logistic", "random_forest", "gradient_boosting", "mlp", "mlp_cal") if m in summary.index]
    plot_auc(summary, out / "auc.png")
    plot_reliability(preds, out / "reliability.png", shown)
    plot_equity(preds, out / "equity_proxy.png", shown)
    if "mlp" in summary.index:
        plot_confusion(preds, "mlp", out / "confusion_mlp.png")
    try:
        text = summary.round(3).to_markdown()
    except ImportError:  # `tabulate` is optional
        text = summary.round(3).to_string()
    (out / "metrics.md").write_text(text, encoding="utf-8")
