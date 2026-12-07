"""Touch dataset construction.

One row = the *first touch* of a known price level during the regular session (RTH). Everything in a row
is computed from information available strictly BEFORE the touch bar. The label looks at the next
`horizon_bars` bars and says whether the level broke or held.

Levels come from the pre-market snapshot (08:50 NY): previous-session volume profile, overnight range,
overnight volume profile and, when available, the option-implied walls / zero-gamma level.

The "phys_*" columns are hand-made features borrowed from fluid dynamics (flow speed, compression,
density jumps, shock formation ...). They are heuristics, not laws of markets: the point of the
project is to test honestly whether they add anything over simple baselines.
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .options import gamma_profile, load_chain
from .utils import NY

LEVELS = ["prev_poc", "prev_vah", "prev_val", "prev_ib_high", "prev_ib_low", "prev_close",
          "onh", "onl", "on_mid", "on_poc", "on_vah", "on_val",
          "call_wall_fut", "put_wall_fut", "zero_gamma_fut"]

# ---------------------------------------------------------------------------
# Feature groups (used for ablations: "does the extra stuff help at all?")
# ---------------------------------------------------------------------------
BASE_FEATURES = ["side", "minutes_from_open", "dist_open_pct", "confluences", "inside_prev_va",
                 "on_poc_vs_prev_poc_pct", "vix", "vix_change_pct", "gamma_regime", "dist_zero_gamma_pct"]
PHYSICS_SIMPLE = ["phys_velocity", "phys_acceleration", "phys_compression", "phys_flow_density",
                  "phys_level_density", "phys_shock_index"]
PHYSICS_ADVANCED = ["phys_mach", "phys_sound_speed", "phys_convective_acc", "phys_density_jump",
                    "phys_rh_shock_speed", "phys_gamma_viscosity", "phys_pressure_gradient",
                    "phys_pressure_force", "phys_inv_shock_time", "phys_shock_thickness",
                    "es_vix_corr", "gamma_available"]
FEATURE_SETS: dict[str, list[str]] = {
    "base": BASE_FEATURES,
    "physics_simple": BASE_FEATURES + PHYSICS_SIMPLE,
    "all": BASE_FEATURES + PHYSICS_SIMPLE + PHYSICS_ADVANCED,
}
LABEL = "broke"
VIX_DEFAULT = 18.0  # fixed fallback when VIX is missing (a fixed constant cannot leak information)


# ---------------------------------------------------------------------------
# Volume-profile helpers (previous day's profile = "density of the medium")
# ---------------------------------------------------------------------------
def density_profile(bars: pd.DataFrame, bin_width: float) -> dict[int, float]:
    """Volume per price bin, normalised so the point of control = 1."""
    bins: dict[int, float] = {}
    for low, high, vol in zip(bars["low"], bars["high"], bars["volume"]):
        first, last = int(np.floor(low / bin_width)), int(np.floor(high / bin_width))
        for b in range(first, last + 1):
            bins[b] = bins.get(b, 0.0) + vol / (last - first + 1)
    peak = max(bins.values()) if bins else 0.0
    return {b: v / peak for b, v in bins.items()} if peak > 0 else {}


def density_at(profile: dict[int, float], price: float, bin_width: float) -> float:
    return profile.get(int(np.floor(price / bin_width)), 0.0)


def mean_density(profile: dict[int, float], a: float, b: float, bin_width: float) -> float:
    lo, hi = sorted((a, b))
    bins = range(int(np.floor(lo / bin_width)), int(np.floor(hi / bin_width)) + 1)
    return float(np.mean([profile.get(i, 0.0) for i in bins])) if len(bins) else 0.0


def riemann_features(profile: dict[int, float], level: float, side: int, bin_width: float,
                     velocity: float, band_pct: float) -> dict[str, float]:
    """Density behind vs. beyond the level (a 1-D Riemann problem) and the Rankine-Hugoniot shock speed."""
    band = level * band_pct / 100
    behind = mean_density(profile, level - side * band, level - side * bin_width, bin_width)
    beyond = mean_density(profile, level + side * bin_width, level + side * band, bin_width)
    jump = behind - beyond
    speed = float(np.clip(behind * velocity / jump, -10, 10)) if abs(jump) > 0.05 else 0.0
    return {"phys_density_jump": jump, "phys_rh_shock_speed": speed}


# ---------------------------------------------------------------------------
# Dealer-gamma features
# ---------------------------------------------------------------------------
def gamma_features(profile, level: float, start: float, side: int, band_pct: float) -> dict[str, float]:
    """Dealer 'pressure' at the level, its gradient, and the inverse Burgers shock-formation time on the path."""
    empty = {"phys_gamma_viscosity": 0.0, "phys_pressure_gradient": 0.0,
             "phys_inv_shock_time": 0.0, "gamma_available": 0}
    if profile is None:
        return empty
    prices, g = profile
    if not (prices[0] <= level <= prices[-1]):
        return empty
    slope = np.gradient(g, prices) * level * 0.01  # change in normalised gamma per 1% move
    viscosity = float(np.interp(level, prices, g))
    gradient = float(np.interp(level, prices, slope)) * side
    # Burgers: u = dealer push in the direction of travel = -g*side, so du/ds = -dg/dx.
    # A shock forms where du/ds is most negative, i.e. 1/t* = max(0, max dg/dx) along the path.
    end = level + side * level * band_pct / 100
    path = (prices >= min(start, end)) & (prices <= max(start, end))
    inv_t = float(max(0.0, slope[path].max())) if path.any() else 0.0
    return {"phys_gamma_viscosity": viscosity, "phys_pressure_gradient": gradient,
            "phys_inv_shock_time": inv_t, "gamma_available": 1}


def derived_features(row: dict[str, Any]) -> dict[str, Any]:
    """Combinations of the other features: pressure force per unit mass and viscous shock thickness."""
    row["phys_pressure_force"] = -row["phys_pressure_gradient"] / (row["phys_level_density"] + 0.05)
    viscosity = max(row["phys_gamma_viscosity"], 0.0) + 0.05
    row["phys_shock_thickness"] = viscosity / (abs(row["phys_velocity"]) + 0.1)
    return row


def es_vix_correlation(before: pd.DataFrame, vix: pd.Series) -> float:
    """Correlation between futures returns and VIX changes over the last 12 bars before the touch."""
    last = before.tail(13).set_index("ts")["close"]
    joined = pd.concat([last.pct_change(), vix.reindex(last.index).diff()], axis=1).dropna()
    if len(joined) < 6 or joined.iloc[:, 0].std() == 0 or joined.iloc[:, 1].std() == 0:
        return 0.0
    return float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))


# ---------------------------------------------------------------------------
# Features at the touch bar (only bars strictly before index k are used)
# ---------------------------------------------------------------------------
def touch_features(rth: pd.DataFrame, k: int, level: float, side: int, day_open: float) -> dict[str, float]:
    before = rth.iloc[:k]
    ranges = before["high"] - before["low"]
    mean_range, mean_vol = ranges.mean(), before["volume"].mean()
    last3 = before.tail(3)
    closes = before["close"]
    past = closes.iloc[max(0, k - 7)]
    mid = closes.iloc[max(0, k - 4)]

    # shock index: the recent bar with the largest range relative to its volume (price jumping on no volume)
    recent = before.tail(6)
    shock = ((recent["high"] - recent["low"]) / mean_range) / (recent["volume"] / mean_vol).clip(lower=0.1)
    # local "speed of sound": points moved per bar at normal volume (price impact)
    impact = (before["close"] - before["open"]).abs() / (before["volume"] / mean_vol).clip(lower=0.1)
    sound = float(impact.median()) if mean_vol > 0 else 0.0
    speed_pts = (closes.iloc[-1] - past) / max(min(6, k - 1), 1) * side  # points per bar towards the level
    # convective acceleration u * du/dx: speed change per point travelled, times speed
    v_now, v_before = (closes.iloc[-1] - mid) / 3, (mid - past) / 3
    travelled = (closes.iloc[-1] - past) / 2
    convective = (v_now * (v_now - v_before) / travelled / mean_range * side
                  if mean_range > 0 and abs(travelled) > 0.25 * mean_range else 0.0)
    ok = mean_range > 0
    return {
        "phys_mach": speed_pts / sound if sound > 0 else 0.0,
        "phys_sound_speed": sound / mean_range if ok else 0.0,
        "phys_convective_acc": float(convective),
        "minutes_from_open": k * 5,
        "dist_open_pct": abs(level - day_open) / day_open * 100,
        "phys_velocity": (closes.iloc[-1] - past) / mean_range * side if ok else 0.0,
        "phys_acceleration": (((closes.iloc[-1] - mid) - (mid - past)) / mean_range * side) if ok else 0.0,
        "phys_compression": (last3["high"] - last3["low"]).mean() / mean_range if ok else 1.0,
        "phys_flow_density": last3["volume"].mean() / mean_vol if mean_vol > 0 else 1.0,
        "phys_shock_index": float(shock.max()) if ok and mean_vol > 0 else 1.0,
    }


def label_touch(rth: pd.DataFrame, k: int, level: float, side: int, threshold_pct: float,
                horizon: int) -> tuple[int | None, float | None]:
    """1 = break (a close >= threshold beyond the level), 0 = hold (a close >= threshold back), None = neither.

    Also returns the maximum extension beyond the level in index points (only meaningful for breaks).
    """
    threshold = level * threshold_pct / 100
    after = rth.iloc[k:k + horizon]
    for close in after["close"]:
        beyond = (close - level) * side
        if beyond >= threshold:
            extreme = after["high"].max() - level if side > 0 else level - after["low"].min()
            return 1, float(extreme)
        if beyond <= -threshold:
            return 0, 0.0
    return None, None


# ---------------------------------------------------------------------------
# Dataset builder
# ---------------------------------------------------------------------------
def _load_tables(db_path: str | Path, future: str):
    con = sqlite3.connect(db_path)
    premarket = pd.read_sql("SELECT * FROM premarket WHERE future = ? ORDER BY date", con, params=(future,))
    try:
        gamma = pd.read_sql("SELECT * FROM gamma_premarket WHERE ticker = 'SPX'", con)
    except Exception:
        gamma = pd.DataFrame()
    bars = pd.read_sql("SELECT * FROM bars WHERE symbol IN (?, '^VIX')", con, params=(future,))
    con.close()
    bars["ts"] = pd.to_datetime(bars["ts"], utc=True).dt.tz_convert(NY)
    bars["date"] = bars["ts"].dt.date.astype(str)
    return premarket, gamma, bars


def _previous_day_bars(fut_bars: pd.DataFrame, dates: list[str], i: int) -> pd.DataFrame:
    """Full CME day (18:00 -> 17:00 NY) that ended before the session of dates[i]."""
    if i < 2:
        return fut_bars.iloc[0:0]
    start = pd.Timestamp(f"{dates[i - 2]} 18:00", tz=NY)
    end = pd.Timestamp(f"{dates[i - 1]} 17:00", tz=NY)
    return fut_bars[(fut_bars["ts"] >= start) & (fut_bars["ts"] < end)]


def build_touch_dataset(db_path: str | Path, cfg: dict[str, Any], chains_dir: str | Path | None = None,
                        dividend_yield: float = 0.0) -> pd.DataFrame:
    """Build the touch dataset from the SQLite database written by the collector."""
    fcfg = cfg["features"]
    future = fcfg["future"]
    bin_width = cfg["collection"]["futures"].get(future, 1.0)
    chains_dir = Path(chains_dir or cfg["paths"]["option_chains"])
    premarket, gamma, bars = _load_tables(db_path, future)
    gamma = gamma.set_index("date") if len(gamma) else gamma
    vix = bars[bars["symbol"] == "^VIX"].set_index("ts")["close"]
    fut_bars = bars[bars["symbol"] == future]
    dates = list(premarket["date"])
    rows: list[dict[str, Any]] = []

    for i, (_, day) in enumerate(premarket.iterrows()):
        rth = fut_bars[fut_bars["date"] == day["date"]]
        t = rth["ts"].dt.time
        rth = rth[(t >= pd.Timestamp("09:30").time()) & (t < pd.Timestamp("16:00").time())].reset_index(drop=True)
        if len(rth) < 40:
            continue
        g = gamma.loc[day["date"]] if len(gamma) and day["date"] in gamma.index else None
        levels = {n: day.get(n) for n in LEVELS if n in day}
        if g is not None:
            for n in ("call_wall_fut", "put_wall_fut", "zero_gamma_fut"):
                levels[n] = g[n]
        levels = {n: float(v) for n, v in levels.items() if v is not None and pd.notna(v)}

        day_open = rth["open"].iloc[0]
        prev_profile = density_profile(_previous_day_bars(fut_bars, dates, i), bin_width)
        vix_pm = day.get("vix")
        regime = (1 if g["regime"] == "positive" else -1) if g is not None else 0
        dealer_profile = None
        if g is not None:
            chain_file = chains_dir / f"SPX_{day['date']}_pm.csv.gz"
            if chain_file.exists():
                dealer_profile = gamma_profile(load_chain(chain_file), {**g.to_dict(), "date": day["date"]},
                                               dividend_yield)

        for name, level in levels.items():
            side = 1 if level > day_open else -1  # +1: level above the open (approached from below)
            touched = rth["high"] >= level if side > 0 else rth["low"] <= level
            idx = np.flatnonzero(touched.to_numpy())
            if len(idx) == 0 or idx[0] < fcfg["min_bars_before_touch"]:
                continue
            k = int(idx[0])
            outcome, extension = label_touch(rth, k, level, side, fcfg["break_threshold_pct"], fcfg["horizon_bars"])
            if outcome is None:
                continue
            row: dict[str, Any] = {"date": day["date"], "level": name, "level_price": level, "side": side,
                                   **touch_features(rth, k, level, side, day_open),
                                   "phys_level_density": density_at(prev_profile, level, bin_width)}
            row.update(riemann_features(prev_profile, level, side, bin_width, row["phys_velocity"],
                                        fcfg["riemann_band_pct"]))
            row.update(gamma_features(dealer_profile, level, rth["close"].iloc[k - 1], side,
                                      fcfg["riemann_band_pct"]))
            derived_features(row)
            row["es_vix_corr"] = es_vix_correlation(rth.iloc[:k], vix)
            others = [v for n, v in levels.items() if n != name]
            row["confluences"] = sum(abs(v - level) / level * 100 <= fcfg["confluence_pct"] for v in others)
            row["inside_prev_va"] = int(pd.notna(day.get("prev_val")) and day["prev_val"] <= level <= day["prev_vah"])
            row["on_poc_vs_prev_poc_pct"] = (
                (day["on_poc"] - day["prev_poc"]) / day["prev_poc"] * 100
                if pd.notna(day.get("on_poc")) and pd.notna(day.get("prev_poc")) else 0.0)
            row["vix"] = vix_pm if pd.notna(vix_pm) else np.nan
            vix_before = vix[vix.index < rth["ts"].iloc[k]]
            row["vix_change_pct"] = ((vix_before.iloc[-1] - vix_pm) / vix_pm * 100
                                     if len(vix_before) and pd.notna(vix_pm) and vix_pm else 0.0)
            row["gamma_regime"] = regime
            row["dist_zero_gamma_pct"] = ((level - levels["zero_gamma_fut"]) / level * 100
                                          if "zero_gamma_fut" in levels else 0.0)
            row[LABEL] = outcome
            row["extension_pts"] = extension
            rows.append(row)

    dataset = pd.DataFrame(rows)
    if len(dataset):
        logging.info("Dataset: %d touches over %d days | break rate %.0f%%", len(dataset),
                     dataset["date"].nunique(), 100 * dataset[LABEL].mean())
    return dataset


# ---------------------------------------------------------------------------
# Design matrix
# ---------------------------------------------------------------------------
def design_matrix(dataset: pd.DataFrame, feature_set: str = "all",
                  level_types: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Numeric features + one-hot level type. No scaling here: scalers are fit inside each CV fold.

    `level_types` fixes the one-hot columns so every fold sees the same layout. NaNs are only filled
    with constants (0, or a fixed VIX default); medians are never computed on the full sample.
    """
    cols = [c for c in FEATURE_SETS[feature_set] if c in dataset]
    X = dataset[cols].copy()
    if "vix" in X:
        X["vix"] = X["vix"].fillna(VIX_DEFAULT)  # constant on purpose: a full-sample median would leak
    X = X.fillna(0.0)
    types = level_types or sorted(dataset["level"].unique())
    dummies = pd.get_dummies(dataset["level"]).reindex(columns=types, fill_value=0).astype(float)
    dummies.columns = [f"type_{c}" for c in dummies.columns]
    return pd.concat([X, dummies], axis=1), dataset[LABEL].astype(int)
