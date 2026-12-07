"""Option-chain handling: Black-Scholes greeks, CBOE download and dealer-gamma levels.

Dealer positioning is an *estimate*. Like most public GEX tools it assumes dealers are long calls and
short puts. Nobody outside the market makers knows their real book, so treat these numbers as a proxy.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .utils import NY, retry

CBOE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/{}.json"  # unofficial public endpoint
CBOE_SYMBOLS = {"SPX": "_SPX", "NDX": "_NDX"}  # index options need a leading underscore
LEGACY_COLUMNS = {  # column names used by the first (Italian) version of the collector
    "scadenza": "expiry", "ore_scadenza": "expiry_hour", "radice": "root", "tipo": "type",
    "openInterest": "open_interest", "impliedVolatility": "implied_vol", "lastPrice": "last_price",
}
CONTRACT_MULTIPLIER = 100


# ---------------------------------------------------------------------------
# Black-Scholes greeks (numpy only)
# ---------------------------------------------------------------------------
def _erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz-Stegun 7.1.26 approximation, max error ~1.5e-7."""
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return sign * y


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + _erf(x / np.sqrt(2)))


def norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def bs_greeks(spot, strike, t_years, sigma, rate: float, div_yield: float, is_call):
    """Return (delta, gamma, vanna) for European options under Black-Scholes with a dividend yield."""
    sqrt_t = np.sqrt(t_years)
    d1 = (np.log(spot / strike) + (rate - div_yield + 0.5 * sigma ** 2) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = np.exp(-div_yield * t_years)
    delta = np.where(is_call, disc * norm_cdf(d1), disc * (norm_cdf(d1) - 1))
    gamma = disc * norm_pdf(d1) / (spot * sigma * sqrt_t)
    vanna = -disc * norm_pdf(d1) * d2 / sigma
    return delta, gamma, vanna


# ---------------------------------------------------------------------------
# Chain download / loading
# ---------------------------------------------------------------------------
def download_chain(ticker: str, now: datetime, max_dte: int = 60) -> tuple[pd.DataFrame, float | None]:
    """Download the full (15-min delayed) option chain from CBOE's public JSON endpoint.

    Returns the chain and the underlying price reported by CBOE. This endpoint is unofficial: check CBOE's
    terms of use before relying on it, and expect it to change without notice.
    """
    import requests

    def fetch() -> dict[str, Any]:
        resp = requests.get(CBOE_URL.format(CBOE_SYMBOLS.get(ticker, ticker)),
                            headers={"User-Agent": "Mozilla/5.0"}, timeout=90)
        resp.raise_for_status()
        return resp.json()["data"]

    data = retry(fetch)
    opts = pd.DataFrame(data["options"])
    parts = opts["option"].str.extract(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")
    opts = opts.assign(
        root=parts[0], type=parts[2],
        expiry=pd.to_datetime(parts[1], format="%y%m%d", errors="coerce").dt.strftime("%Y-%m-%d"),
        strike=pd.to_numeric(parts[3], errors="coerce") / 1000,
    ).dropna(subset=["expiry", "strike"])
    # monthly SPX contracts are AM-settled (open of expiry day); weeklies (SPXW) and ETFs settle at the close
    opts["expiry_hour"] = np.where(opts["root"] == "SPX", 9.5, 16.0)
    expiry_ts = pd.to_datetime(opts["expiry"]).dt.tz_localize(NY) + pd.to_timedelta(opts["expiry_hour"], unit="h")
    dte = (expiry_ts - pd.Timestamp(now)).dt.total_seconds() / 86400
    opts = opts[(dte > 0) & (dte <= max_dte)]
    chain = opts.rename(columns={"open_interest": "open_interest", "iv": "implied_vol", "last_trade_price": "last_price"})
    chain = chain[["root", "expiry", "expiry_hour", "strike", "type", "open_interest", "implied_vol",
                   "volume", "bid", "ask", "last_price"]].reset_index(drop=True)
    spot = data.get("current_price") or data.get("close")
    return chain, (float(spot) if spot else None)


def load_chain(path: str | Path) -> pd.DataFrame:
    """Read a stored chain CSV, translating legacy column names if needed."""
    return pd.read_csv(path).rename(columns=LEGACY_COLUMNS)


def with_previous_evening_iv(chain: pd.DataFrame, previous: pd.DataFrame) -> pd.DataFrame:
    """Before the open, option quotes are stale or zeroed, so implied vols are unreliable.

    Pre-market snapshots therefore use the *new* open interest but the implied vol saved the previous
    evening, right after the options market closed.
    """
    keys = ["expiry", "strike", "type"] + (["root"] if "root" in previous and "root" in chain else [])
    prev = (previous[keys + ["implied_vol"]].rename(columns={"implied_vol": "iv_prev"})
            .drop_duplicates(subset=keys))
    merged = chain.merge(prev, on=keys, how="left")
    found = merged["iv_prev"].notna()
    merged.loc[found, "implied_vol"] = merged.loc[found, "iv_prev"]
    logging.info("Applied previous-evening IV to %d of %d contracts", int(found.sum()), len(merged))
    return merged.drop(columns="iv_prev")


# ---------------------------------------------------------------------------
# Gamma levels and dealer-gamma profile
# ---------------------------------------------------------------------------
def _contract_arrays(chain: pd.DataFrame, now: datetime):
    c = chain.copy()
    c["open_interest"] = pd.to_numeric(c["open_interest"], errors="coerce").fillna(0)
    c["implied_vol"] = pd.to_numeric(c["implied_vol"], errors="coerce")
    c = c[(c["open_interest"] > 0) & c["implied_vol"].between(0.03, 3.0)]
    hour = c["expiry_hour"].fillna(16.0) if "expiry_hour" in c else 16.0
    expiry_ts = pd.to_datetime(c["expiry"]).dt.tz_localize(NY) + pd.to_timedelta(hour, unit="h")
    t_years = ((expiry_ts - pd.Timestamp(now)).dt.total_seconds() / (365 * 86400)).clip(lower=1 / (365 * 24))
    return (c, t_years.to_numpy(float), c["strike"].to_numpy(float), c["implied_vol"].to_numpy(float),
            c["open_interest"].to_numpy(float), (c["type"] == "C").to_numpy())


def compute_gamma_levels(spot: float, chain: pd.DataFrame, rate: float, div_yield: float, now: datetime) -> dict[str, Any]:
    """Aggregate dealer exposure (GEX / DEX / vanna), walls and the zero-gamma level.

    GEX is in dollars of delta per 1% move in the underlying; vanna in dollars of delta per +1 vol point.
    """
    c, t, strikes, iv, oi, is_call = _contract_arrays(chain, now)
    sign = np.where(is_call, 1.0, -1.0)
    delta, gamma, vanna = bs_greeks(spot, strikes, t, iv, rate, div_yield, is_call)
    gex = sign * gamma * oi * CONTRACT_MULTIPLIER * spot ** 2 * 0.01
    dex = sign * delta * oi * CONTRACT_MULTIPLIER * spot
    vex = sign * vanna * oi * CONTRACT_MULTIPLIER * spot * 0.01

    # Gamma walls: NET GEX per strike. Most positive strike = call wall, most negative = put wall,
    # so the same strike can never be both.
    net = pd.Series(gex).groupby(strikes).sum()
    call_wall = net.idxmax() if (net > 0).any() else np.nan
    put_wall = net.idxmin() if (net < 0).any() else np.nan

    # Classic open-interest walls: most call OI above spot, most put OI below spot
    oi_call = pd.Series(oi[is_call]).groupby(strikes[is_call]).sum()
    oi_put = pd.Series(oi[~is_call]).groupby(strikes[~is_call]).sum()
    oi_call, oi_put = oi_call[oi_call.index >= spot], oi_put[oi_put.index <= spot]
    call_wall_oi = oi_call.idxmax() if len(oi_call) else np.nan
    put_wall_oi = oi_put.idxmax() if len(oi_put) else np.nan

    # Zero gamma: recompute total GEX on a grid of hypothetical spot prices, take the crossing nearest to spot
    grid = np.linspace(spot * 0.85, spot * 1.15, 301)
    totals = np.array([np.sum(sign * bs_greeks(s, strikes, t, iv, rate, div_yield, is_call)[1]
                              * oi * CONTRACT_MULTIPLIER * s ** 2 * 0.01) for s in grid])
    crossings = np.where(np.diff(np.sign(totals)) != 0)[0]
    zero_gamma = np.nan
    if len(crossings):
        candidates = [grid[i] - totals[i] * (grid[i + 1] - grid[i]) / (totals[i + 1] - totals[i]) for i in crossings]
        zero_gamma = min(candidates, key=lambda x: abs(x - spot))

    total_gex = float(gex.sum())
    if not np.isnan(zero_gamma):
        regime = "positive" if spot > zero_gamma else "negative"
    else:
        regime = "positive" if total_gex > 0 else "negative"
    return {"total_gex": total_gex, "total_dex": float(dex.sum()), "total_vanna": float(vex.sum()),
            "call_wall": call_wall, "put_wall": put_wall, "zero_gamma": zero_gamma, "regime": regime,
            "n_contracts": int(len(c)), "call_wall_oi": call_wall_oi, "put_wall_oi": put_wall_oi}


def levels_to_futures(levels: dict[str, Any], ratio: float) -> dict[str, float]:
    """Convert option-underlying levels into futures-equivalent prices using the futures/underlying ratio."""
    return {f"{k}_fut": levels[k] * ratio for k in ("call_wall", "put_wall", "zero_gamma", "call_wall_oi", "put_wall_oi")}


def gamma_profile(chain: pd.DataFrame, row: dict[str, Any], div_yield: float = 0.0):
    """Dealer GEX as a function of price (+-3% around spot), in futures points, normalised to [-1, 1].

    `row` needs: downloaded_at, spot, rate, ratio. Returns (prices, normalised_gex) or None.
    """
    c, t, strikes, iv, oi, is_call = _contract_arrays(chain, pd.Timestamp(row["downloaded_at"]).to_pydatetime())
    if len(c) == 0:
        return None
    sign = np.where(is_call, 1.0, -1.0)
    spot, rate = float(row["spot"]), float(row["rate"])
    grid = np.linspace(spot * 0.97, spot * 1.03, 241)
    gex = np.array([np.sum(sign * bs_greeks(x, strikes, t, iv, rate, div_yield, is_call)[1] * oi * CONTRACT_MULTIPLIER * x ** 2)
                    for x in grid])
    peak = np.abs(gex).max()
    if not peak:
        return None
    return grid * float(row["ratio"]), gex / peak
