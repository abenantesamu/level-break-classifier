"""End-to-end check of the touch-dataset builder on a tiny synthetic database (random-walk bars)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config
from src.features import LABEL, build_touch_dataset, design_matrix
from src.storage import open_db, upsert
from src.utils import NY


def _make_db(path, n_days: int = 8, seed: int = 1):
    rng = np.random.default_rng(seed)
    con = open_db(path)
    days = pd.bdate_range("2025-03-03", periods=n_days)
    bar_rows, pre_rows, price = [], [], 5000.0
    for d in days:
        idx = pd.date_range(pd.Timestamp(d.date().isoformat() + " 18:00", tz=NY) - pd.Timedelta(days=1),
                            pd.Timestamp(d.date().isoformat() + " 17:00", tz=NY), freq="5min", inclusive="left")
        steps = rng.normal(0, 1.2, len(idx))
        closes = price + np.cumsum(steps)
        price = closes[-1]
        for ts, c, s in zip(idx, closes, steps):
            bar_rows.append({"symbol": "ES=F", "ts": ts.tz_convert("UTC").isoformat(), "open": c - s,
                             "high": max(c, c - s) + 0.5, "low": min(c, c - s) - 0.5, "close": c,
                             "volume": float(rng.integers(100, 2000))})
        ref = closes[len(closes) // 3]
        pre_rows.append({"date": d.date().isoformat(), "future": "ES=F", "reference_ts": "x", "price": ref,
                         "onh": ref + 6, "onl": ref - 6, "on_mid": ref, "vix": 17.0, "source": "test",
                         "prev_poc": ref - 4, "prev_vah": ref + 9, "prev_val": ref - 9, "prev_ib_high": ref + 5,
                         "prev_ib_low": ref - 5, "prev_close": ref + 1, "on_poc": ref + 1, "on_vah": ref + 4,
                         "on_val": ref - 4})
    upsert(con, "bars", bar_rows)
    upsert(con, "premarket", pre_rows)
    con.close()


def test_build_touch_dataset_runs_and_labels_are_binary(tmp_path):
    db = tmp_path / "t.db"
    _make_db(db)
    cfg = load_config()
    ds = build_touch_dataset(db, cfg, chains_dir=tmp_path)
    assert len(ds) > 0
    assert set(ds[LABEL].unique()) <= {0, 1}
    assert ds["date"].is_monotonic_increasing
    X, y = design_matrix(ds, "all")
    assert len(X) == len(y) == len(ds)
    assert not X.isna().any().any()
