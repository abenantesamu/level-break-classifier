"""Models: a small PyTorch MLP (Dropout + BatchNorm + L2 + early stopping) and the sklearn baselines.

Every model exposes the sklearn-style `fit(X, y)` / `predict_proba(X)` interface so the walk-forward
loop can treat them all the same way. Scaling happens *inside* `fit`, on the training data only.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch import nn


class _Net(nn.Module):
    def __init__(self, n_in: int, hidden: list[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))  # one logit: P(break)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Tabular MLP for binary classification.

    - Regularisation: Dropout, BatchNorm, L2 (AdamW `weight_decay`) and early stopping.
    - Early stopping uses the *last* `val_fraction` of the training rows (rows must be time-ordered),
      never a random split.
    - The scaler is fit on the training rows only; validation rows are transformed with it.
    - `n_seeds` independent networks are averaged to reduce the variance of tiny-sample training.
    """

    def __init__(self, hidden: tuple[int, ...] = (32, 16), dropout: float = 0.3, weight_decay: float = 0.01,
                 lr: float = 3e-3, batch_size: int = 32, max_epochs: int = 300, patience: int = 20,
                 val_fraction: float = 0.2, n_seeds: int = 3, random_seed: int = 42, scaler: str = "standard"):
        self.hidden = hidden
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.n_seeds = n_seeds
        self.random_seed = random_seed
        self.scaler = scaler

    # -- helpers ---------------------------------------------------------
    def _make_scaler(self):
        return RobustScaler() if self.scaler == "robust" else StandardScaler()

    @staticmethod
    def _tensor(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(a, dtype=np.float32))

    def _fit_one(self, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, seed: int) -> nn.Module:
        torch.manual_seed(seed)
        net = _Net(Xtr.shape[1], list(self.hidden), self.dropout)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        xt, yt = self._tensor(Xtr), self._tensor(ytr)
        xv, yv = self._tensor(Xva), self._tensor(yva)
        gen = torch.Generator().manual_seed(seed)
        best, best_state, bad = np.inf, copy.deepcopy(net.state_dict()), 0
        for _ in range(self.max_epochs):
            net.train()
            order = torch.randperm(len(xt), generator=gen)  # shuffling *inside* the training window is fine
            for s in range(0, len(order), self.batch_size):
                b = order[s:s + self.batch_size]
                if len(b) < 2:  # BatchNorm needs more than one row
                    continue
                opt.zero_grad()
                loss_fn(net(xt[b]), yt[b]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val_loss = loss_fn(net(xv), yv).item()
            if val_loss < best - 1e-4:
                best, best_state, bad = val_loss, copy.deepcopy(net.state_dict()), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        return net

    # -- sklearn API -----------------------------------------------------
    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.classes_ = np.array([0, 1])
        n_val = max(int(len(X) * self.val_fraction), 1)
        split = len(X) - n_val  # time-ordered tail
        self.scaler_ = self._make_scaler().fit(X[:split])  # statistics from the training part only
        Xtr, Xva = self.scaler_.transform(X[:split]), self.scaler_.transform(X[split:])
        self.nets_ = [self._fit_one(Xtr, y[:split], Xva, y[split:], self.random_seed + s)
                      for s in range(self.n_seeds)]
        return self

    def predict_proba(self, X) -> np.ndarray:
        Xs = self._tensor(self.scaler_.transform(np.asarray(X, dtype=float)))
        with torch.no_grad():
            p = np.mean([torch.sigmoid(n(Xs)).numpy() for n in self.nets_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_models(cfg: dict[str, Any]) -> dict[str, Any]:
    """All models compared in the walk-forward run: three baselines + the neural net."""
    m = cfg["models"]
    seed = m["random_seed"]
    mlp = m["mlp"]
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=m["logistic"]["C"], max_iter=2000)),
        "random_forest": RandomForestClassifier(random_state=seed, n_jobs=-1, **m["random_forest"]),
        "gradient_boosting": HistGradientBoostingClassifier(random_state=seed, **m["gradient_boosting"]),
        "mlp": TorchMLPClassifier(hidden=tuple(mlp["hidden"]), dropout=mlp["dropout"],
                                  weight_decay=mlp["weight_decay"], lr=mlp["lr"], batch_size=mlp["batch_size"],
                                  max_epochs=mlp["max_epochs"], patience=mlp["patience"],
                                  val_fraction=mlp["val_fraction"], n_seeds=mlp["n_seeds"], random_seed=seed),
    }
