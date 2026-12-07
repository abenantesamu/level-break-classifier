"""Futures session logic: volume profile, session levels, overnight range and the pre-market snapshot.

All times are New York time. The CME futures "trading day" runs 18:00 -> 17:00 NY. Regular trading hours
(RTH) are 09:30 -> 16:00. The Initial Balance (IB) is the first RTH hour.
"""
from __future__ import annotations

import math
from datetime import date, datetime, time
from typing import Any

import numpy as np
import pandas as pd

from .utils import NY

RTH_OPEN, RTH_CLOSE, IB_END = time(9, 30), time(16, 0), time(10, 30)
GLOBEX_OPEN, GLOBEX_CLOSE = time(18, 0), time(17, 0)


def volume_profile(bars: pd.DataFrame, bin_width: float, value_area_pct: float = 0.70) -> tuple[float, float, float]:
    """Return (POC, VAH, VAL) from OHLCV bars. Each bar's volume is spread uniformly over its high-low range."""
    bars = bars[bars["Volume"] > 0]
    if bars.empty:
        return np.nan, np.nan, np.nan
    base = math.floor(bars["Low"].min() / bin_width) * bin_width
    n = int(round((math.ceil(bars["High"].max() / bin_width) * bin_width - base) / bin_width)) + 1
    vol = np.zeros(n)
    for low, high, v in zip(bars["Low"], bars["High"], bars["Volume"]):
        i0 = int(math.floor((low - base) / bin_width + 1e-9))
        i1 = int(math.floor((high - base) / bin_width + 1e-9))
        vol[i0:i1 + 1] += v / (i1 - i0 + 1)
    poc = int(np.argmax(vol))
    lo = hi = poc
    acc, total = vol[poc], vol.sum()
    while acc < value_area_pct * total and (lo > 0 or hi < n - 1):  # grow the area towards the heavier side
        up = vol[hi + 1] if hi < n - 1 else -1
        down = vol[lo - 1] if lo > 0 else -1
        if up >= down:
            hi += 1
            acc += up
        else:
            lo -= 1
            acc += down
    return base + (poc + 0.5) * bin_width, base + (hi + 1) * bin_width, base + lo * bin_width


def day_start(prev_day: date) -> pd.Timestamp:
    """Start of the futures trading day that ends on the session after `prev_day` (18:00 NY of `prev_day`)."""
    return pd.Timestamp(datetime.combine(prev_day, GLOBEX_OPEN, NY))


def session_levels(df: pd.DataFrame, day: date, prev_day: date, bin_width: float,
                   value_area_pct: float = 0.70) -> dict[str, Any] | None:
    """RTH OHLC, Initial Balance, overnight range and full-day volume profile for one trading day.

    `df` is indexed by tz-aware timestamps with Open/High/Low/Close/Volume columns (5-minute bars).
    """
    times = df.index.time
    rth = df[(df.index.date == day) & (times >= RTH_OPEN) & (times < RTH_CLOSE)]
    if len(rth) < 30:  # incomplete session / half day
        return None
    start = day_start(prev_day)
    open_ts = pd.Timestamp(datetime.combine(day, RTH_OPEN, NY))
    end_ts = pd.Timestamp(datetime.combine(day, GLOBEX_CLOSE, NY))
    overnight = df[(df.index >= start) & (df.index < open_ts)]
    full_day = df[(df.index >= start) & (df.index < end_ts)]
    ib = rth[rth.index.time < IB_END]
    poc, vah, val = volume_profile(full_day, bin_width, value_area_pct)
    onh = overnight["High"].max() if len(overnight) else np.nan
    onl = overnight["Low"].min() if len(overnight) else np.nan
    return {"date": str(day), "rth_open": rth["Open"].iloc[0], "rth_high": rth["High"].max(),
            "rth_low": rth["Low"].min(), "rth_close": rth["Close"].iloc[-1],
            "ib_high": ib["High"].max(), "ib_low": ib["Low"].min(),
            "onh": onh, "onl": onl, "on_mid": (onh + onl) / 2, "poc": poc, "vah": vah, "val": val}


def premarket_snapshot(df: pd.DataFrame, day: date, prev_day: date, macro_intraday: dict[str, pd.Series],
                       prev_levels: tuple | None, bin_width: float, snapshot_time: time = time(8, 50),
                       value_area_pct: float = 0.70) -> dict[str, Any] | None:
    """Everything knowable at `snapshot_time` NY on `day` (identical in live and backfill modes).

    `prev_levels` = (poc, vah, val, ib_high, ib_low, rth_close) of the previous session.
    Macro series are forward-looked *backwards only*: the last value with timestamp <= last closed bar.
    """
    limit = pd.Timestamp(datetime.combine(day, snapshot_time, NY))
    last_bar = limit - pd.Timedelta(minutes=5)  # last 5-minute bar that is fully closed at `limit`
    overnight = df[(df.index >= day_start(prev_day)) & (df.index <= last_bar)]
    if len(overnight) < 20:
        return None
    onh, onl = overnight["High"].max(), overnight["Low"].min()
    row: dict[str, Any] = {"date": str(day), "reference_ts": limit.isoformat(), "price": overnight["Close"].iloc[-1],
                           "onh": onh, "onl": onl, "on_mid": (onh + onl) / 2}
    row["on_poc"], row["on_vah"], row["on_val"] = volume_profile(overnight, bin_width, value_area_pct)
    names = ["prev_poc", "prev_vah", "prev_val", "prev_ib_high", "prev_ib_low", "prev_close"]
    for name, value in zip(names, prev_levels or [np.nan] * 6):
        row[name] = value
    for name, series in macro_intraday.items():
        past = series[series.index <= last_bar]
        row[name] = past.iloc[-1] if len(past) else np.nan
    return row
