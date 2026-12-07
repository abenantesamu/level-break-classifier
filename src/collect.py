"""Data collector: option-implied levels, futures session levels, 5-minute bars and macro series.

Meant to run unattended (cron) on a small machine, writing to a local SQLite database.

Commands:
    python -m src.collect evening_gamma [--auto]   dealer-gamma levels right after the option close
    python -m src.collect premarket [--auto]       08:50 NY snapshot + pre-market gamma (cron fires it once, 09:05-09:25 NY)
    python -m src.collect nightly                  volume profile / overnight / macro / 5-minute bars after the CME close
    python -m src.collect backfill                 rebuild ~60 days of session levels and snapshots (no gamma: free
                                                   sources have no historical option chains)
    python -m src.collect recompute                recompute stored gamma levels from the raw chains with current rules
    python -m src.collect export                   dump the database to CSV
    python -m src.collect pull                     copy the remote database here (needs REMOTE_* in .env)
    python -m src.collect install_cron             print (or --apply) the crontab entries

All levels are stored as ABSOLUTE prices. Distances in % are computed later, in the feature step.
Data sources are free and delayed (Yahoo Finance for futures / macro, CBOE public JSON for options);
good enough for research, not for production.
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from datetime import datetime, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import load_config, remote_settings
from .options import compute_gamma_levels, download_chain, levels_to_futures, load_chain, with_previous_evening_iv
from .sessions import RTH_CLOSE, RTH_OPEN, premarket_snapshot, session_levels
from .storage import SCHEMA, export_csv, open_db, upsert
from .utils import NY, retry

YAHOO_INDEX = {"SPX": "^GSPC", "NDX": "^NDX"}  # used for the spot price of index options
PREMARKET_WINDOW = (time(9, 5), time(9, 25))   # NY time, the cron fires every 5 minutes and the job runs once
EVENING_WINDOW = (time(16, 15), time(16, 40))


# ---------------------------------------------------------------------------
# Yahoo helpers
# ---------------------------------------------------------------------------
def _history(ticker: str, **kwargs) -> pd.DataFrame:
    import yfinance as yf

    return retry(lambda: yf.Ticker(ticker).history(**kwargs))


def last_price(ticker: str, intraday: bool = False) -> tuple[float, Any]:
    """Last close and its session date. `intraday=True` includes pre-market quotes."""
    if intraday:
        close = _history(ticker, period="5d", interval="5m", prepost=True)["Close"].dropna()
    else:
        close = _history(ticker, period="5d")["Close"].dropna()
    idx = close.index.tz_convert(NY) if close.index.tz is not None else close.index
    return float(close.iloc[-1]), idx.date[-1]


def _ny_index(df: pd.DataFrame) -> pd.DataFrame:
    df.index = df.index.tz_convert(NY)
    return df


def _rth_days(df: pd.DataFrame) -> list:
    return sorted({d for d, t in zip(df.index.date, df.index.time) if RTH_OPEN <= t < RTH_CLOSE})


def store_bars(con, symbol: str, df: pd.DataFrame) -> None:
    """Archive 5-minute bars. Yahoo only keeps ~60 days, so we keep our own history."""
    if "Open" not in df:  # a plain series (e.g. VIX close)
        df = pd.DataFrame({"Open": df, "High": df, "Low": df, "Close": df, "Volume": 0.0})
    rows = [{"symbol": symbol, "ts": ts.isoformat(), "open": o, "high": h, "low": lo, "close": c, "volume": v}
            for ts, o, h, lo, c, v in zip(df.index, df["Open"], df["High"], df["Low"], df["Close"], df["Volume"])]
    upsert(con, "bars", rows)
    logging.info("Bars %s: archived %d five-minute bars", symbol, len(rows))


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------
def update_macro(con, cfg, period: str = "1mo") -> float:
    """Store daily VIX / Treasury yields. Returns the latest 13-week rate (decimal) for Black-Scholes."""
    series = {}
    for name, ticker in cfg["collection"]["macro_tickers"].items():
        try:
            close = _history(ticker, period=period)["Close"].dropna()
            idx = close.index.tz_convert(NY) if close.index.tz is not None else close.index
            series[name] = close.groupby(idx.date).last()
        except Exception:
            logging.exception("Could not download %s", ticker)
    if not series:
        return 0.04
    table = pd.DataFrame(series)
    rows = [{"date": str(d), **{n: table.at[d, n] if n in table else np.nan for n in cfg["collection"]["macro_tickers"]}}
            for d in table.index]
    upsert(con, "macro", rows)
    logging.info("Macro: stored %d days (last %s)", len(rows), rows[-1]["date"])
    if "rate_13w" in table and table["rate_13w"].notna().any():
        return float(table["rate_13w"].dropna().iloc[-1]) / 100
    return 0.04


def latest_rate(con) -> float:
    row = con.execute("SELECT rate_13w FROM macro WHERE rate_13w IS NOT NULL ORDER BY date DESC LIMIT 1").fetchone()
    return row[0] / 100 if row else 0.04


def update_session_levels(con, cfg, last_days: int) -> None:
    col = cfg["collection"]
    now = datetime.now(NY)
    for future, bin_width in col["futures"].items():
        try:
            df = _ny_index(_history(future, period="60d", interval="5m"))
            days = _rth_days(df)
            rows = []
            for i in range(max(1, len(days) - last_days), len(days)):
                if days[i] == now.date() and now.time() < time(17, 5):
                    continue  # today's CME day is not closed yet
                row = session_levels(df, days[i], days[i - 1], bin_width, col["value_area_pct"])
                if row:
                    rows.append({**row, "future": future})
            upsert(con, "session_levels", rows)
            logging.info("Session levels %s: stored %d sessions", future, len(rows))
            store_bars(con, future, df)
        except Exception:
            logging.exception("Session levels failed for %s", future)


def update_premarket(con, cfg, live: bool) -> None:
    col = cfg["collection"]
    snapshot_time = time.fromisoformat(col["premarket_snapshot_ny"])
    period = "5d" if live else "60d"
    macro: dict[str, pd.Series] = {}
    for name, ticker in col["macro_tickers"].items():
        try:
            s = _history(ticker, period=period, interval="5m")["Close"].dropna()
            s.index = s.index.tz_convert(NY)
            macro[name] = s
            if name == "vix":
                store_bars(con, ticker, s)
        except Exception:
            logging.exception("Could not download intraday %s", ticker)
    today = datetime.now(NY).date()
    for future, bin_width in col["futures"].items():
        try:
            df = _ny_index(_history(future, period=period, interval="5m"))
            days = _rth_days(df)
            if live:
                prev = [d for d in days if d < today]
                pairs = [(today, prev[-1])] if prev else []
            else:
                pairs = list(zip(days[1:], days[:-1]))
            live_days = {r[0] for r in con.execute("SELECT date FROM premarket WHERE future = ? AND source = 'live'", (future,))}
            rows = []
            for day, prev_day in pairs:
                prev_levels = con.execute(
                    "SELECT poc, vah, val, ib_high, ib_low, rth_close FROM session_levels "
                    "WHERE future = ? AND date < ? ORDER BY date DESC LIMIT 1", (future, str(day))).fetchone()
                row = premarket_snapshot(df, day, prev_day, macro, prev_levels, bin_width, snapshot_time,
                                         col["value_area_pct"])
                if row:
                    row["future"] = future
                    row["source"] = "live" if (live or row["date"] in live_days) else "backfill"
                    rows.append(row)
            upsert(con, "premarket", rows)
            logging.info("Pre-market %s: stored %d snapshots", future, len(rows))
        except Exception:
            logging.exception("Pre-market snapshot failed for %s", future)


def update_gamma(con, cfg, rate: float, premarket: bool = False) -> None:
    col = cfg["collection"]
    chains_dir = Path(cfg["paths"]["option_chains"])
    chains_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(NY)
    table = "gamma_premarket" if premarket else "gamma"
    for ticker, future in col["option_underlyings"].items():
        try:
            chain, spot_cboe = download_chain(ticker, now, col["max_dte_days"])
            fut_price, _ = last_price(future, intraday=premarket)
            if premarket:
                # the index does not quote before the open: derive spot from the future and last evening's ratio
                session_date = now.date()
                prev = con.execute("SELECT ratio FROM gamma WHERE ticker = ? AND ratio IS NOT NULL "
                                   "ORDER BY date DESC LIMIT 1", (ticker,)).fetchone()
                spot = fut_price / prev[0] if prev else (spot_cboe or last_price(YAHOO_INDEX.get(ticker, ticker), True)[0])
                evening = sorted(f for f in chains_dir.glob(f"{ticker}_*.csv.gz")
                                 if not f.name.endswith("_pm.csv.gz") and f.name[len(ticker) + 1:len(ticker) + 11] < str(session_date))
                if evening:
                    chain = with_previous_evening_iv(chain, load_chain(evening[-1]))
                else:
                    logging.warning("No evening chain for %s: falling back to this morning's IV", ticker)
            else:
                spot_yahoo, session_date = last_price(YAHOO_INDEX.get(ticker, ticker))
                spot = spot_cboe or spot_yahoo
            suffix = "_pm" if premarket else ""
            chain.to_csv(chains_dir / f"{ticker}_{session_date}{suffix}.csv.gz", index=False, compression="gzip")
            levels = compute_gamma_levels(spot, chain, rate, col["dividend_yield"].get(ticker, 0.0), now)
            recent = [r[0] for r in con.execute(
                f"SELECT n_contracts FROM {table} WHERE ticker = ? AND date < ? ORDER BY date DESC LIMIT 5",
                (ticker, str(session_date))).fetchall()]
            if recent and levels["n_contracts"] < 0.5 * float(np.median(recent)):
                logging.warning("Gamma %s discarded: %d valid contracts vs usual ~%d (stale quotes or zeroed OI?)",
                                ticker, levels["n_contracts"], int(np.median(recent)))
                continue
            ratio = fut_price / spot
            row = {"date": str(session_date), "ticker": ticker, "downloaded_at": now.isoformat(timespec="minutes"),
                   "spot": spot, "future_price": fut_price, "ratio": ratio, "rate": rate,
                   **levels, **levels_to_futures(levels, ratio)}
            upsert(con, table, [row])
            logging.info("Gamma%s %s %s: regime %s, zero gamma %.2f, call wall %s, put wall %s",
                         " pre-market" if premarket else "", ticker, session_date, row["regime"], row["zero_gamma"],
                         row["call_wall"], row["put_wall"])
        except Exception:
            logging.exception("Gamma computation failed for %s", ticker)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def cmd_nightly(cfg) -> None:
    con = open_db(cfg["paths"]["db"])
    update_macro(con, cfg)
    update_session_levels(con, cfg, last_days=10)  # also repairs any days a previous run missed
    con.close()


def cmd_evening_gamma(cfg, auto: bool) -> None:
    now = datetime.now(NY)
    con = open_db(cfg["paths"]["db"])
    if auto:
        if now.weekday() >= 5 or not (EVENING_WINDOW[0] <= now.time() < EVENING_WINDOW[1]):
            return
        if con.execute("SELECT 1 FROM gamma WHERE date = ? AND downloaded_at >= ?",
                       (str(now.date()), f"{now.date()}T16:1")).fetchone():
            return
    update_gamma(con, cfg, latest_rate(con))
    con.close()


def cmd_premarket(cfg, auto: bool) -> None:
    now = datetime.now(NY)
    con = open_db(cfg["paths"]["db"])
    if auto:
        if now.weekday() >= 5 or not (PREMARKET_WINDOW[0] <= now.time() < PREMARKET_WINDOW[1]):
            return
        if con.execute("SELECT 1 FROM gamma_premarket WHERE date = ?", (str(now.date()),)).fetchone():
            return
    update_premarket(con, cfg, live=True)
    update_gamma(con, cfg, latest_rate(con), premarket=True)
    con.close()


def cmd_backfill(cfg) -> None:
    con = open_db(cfg["paths"]["db"])
    update_macro(con, cfg, period="1y")
    update_session_levels(con, cfg, last_days=60)
    update_premarket(con, cfg, live=False)
    con.close()


def cmd_recompute(cfg) -> None:
    """Recompute stored gamma levels from the raw chains (use after changing the methodology)."""
    con = open_db(cfg["paths"]["db"])
    chains_dir = Path(cfg["paths"]["option_chains"])
    for table, suffix in (("gamma", ""), ("gamma_premarket", "_pm")):
        for date, ticker, at, spot, ratio, rate in con.execute(
                f"SELECT date, ticker, downloaded_at, spot, ratio, rate FROM {table}").fetchall():
            f = chains_dir / f"{ticker}_{date}{suffix}.csv.gz"
            if not f.exists():
                logging.warning("Recompute %s %s: %s not found", table, date, f.name)
                continue
            levels = compute_gamma_levels(spot, load_chain(f), rate, cfg["collection"]["dividend_yield"].get(ticker, 0.0),
                                          datetime.fromisoformat(at))
            values = {**levels, **levels_to_futures(levels, ratio)}
            from .storage import _to_sqlite
            con.execute(f"UPDATE {table} SET {', '.join(f'{k} = ?' for k in values)} WHERE date = ? AND ticker = ?",
                        [_to_sqlite(v) for v in values.values()] + [date, ticker])
    con.commit()
    con.close()


def cmd_pull(cfg) -> None:
    """rsync the remote data folder to the local one. Host / key / path come from .env, never from the code."""
    s = remote_settings()
    if not (s["host"] and s["data_dir"]):
        sys.exit("Set REMOTE_HOST and REMOTE_DATA_DIR in .env first (see .env.example).")
    local = Path(cfg["paths"]["data_dir"])
    local.mkdir(parents=True, exist_ok=True)
    ssh = f"ssh -i {Path(s['ssh_key']).expanduser()}" if s["ssh_key"] else "ssh"
    subprocess.run(["rsync", "-az", "--progress", "-e", ssh, f"{s['host']}:{s['data_dir']}/", f"{local}/"], check=True)
    export_csv(cfg["paths"]["db"])


def cron_lines(cfg) -> list[str]:
    """Crontab entries. Server time is assumed to be Europe/Rome or similar: the jobs fire on a wide window
    and gate themselves on New York time (`--auto`), so daylight-saving mismatches between the US and
    Europe do not matter."""
    root = Path(__file__).resolve().parents[1]
    py = f"cd {root} && {sys.executable} -m src.collect"
    log = Path(cfg["paths"]["data_dir"]) / "cron.log"
    return [f"*/5 13-16 * * 1-5 {py} premarket --auto >> {log} 2>&1  # lbc",
            f"*/5 21-23 * * 1-5 {py} evening_gamma --auto >> {log} 2>&1  # lbc",
            f"30 23 * * 1-5 {py} nightly >> {log} 2>&1  # lbc"]


def cmd_install_cron(cfg, apply: bool) -> None:
    lines = cron_lines(cfg)
    if not apply:
        print("\n".join(lines))
        print("\n(dry run) add --apply to install them into your crontab")
        return
    current = subprocess.run(["crontab", "-l"], capture_output=True, text=True).stdout
    kept = [r for r in current.splitlines() if "# lbc" not in r]
    subprocess.run(["crontab", "-"], input="\n".join(kept + lines) + "\n", text=True, check=True)
    logging.info("Installed %d cron entries", len(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("premarket", "evening_gamma"):
        sub.add_parser(name).add_argument("--auto", action="store_true", help="used by cron: only run inside the NY window")
    for name in ("nightly", "backfill", "recompute", "export", "pull"):
        sub.add_parser(name)
    sub.add_parser("install_cron").add_argument("--apply", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    Path(cfg["paths"]["data_dir"]).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(Path(cfg["paths"]["data_dir"]) / "collector.log"),
                                  logging.StreamHandler(sys.stdout)])
    {"nightly": lambda: cmd_nightly(cfg), "backfill": lambda: cmd_backfill(cfg),
     "recompute": lambda: cmd_recompute(cfg), "export": lambda: export_csv(cfg["paths"]["db"]),
     "pull": lambda: cmd_pull(cfg),
     "premarket": lambda: cmd_premarket(cfg, getattr(args, "auto", False)),
     "evening_gamma": lambda: cmd_evening_gamma(cfg, getattr(args, "auto", False)),
     "install_cron": lambda: cmd_install_cron(cfg, getattr(args, "apply", False))}[args.command]()


if __name__ == "__main__":
    main()
