"""SQLite storage layer for the collected market data."""
from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any, Iterable

import numpy as np

_GAMMA_SCHEMA = """(date TEXT, ticker TEXT, downloaded_at TEXT, spot REAL, future_price REAL, ratio REAL,
    rate REAL, total_gex REAL, total_dex REAL, total_vanna REAL,
    call_wall REAL, put_wall REAL, zero_gamma REAL,
    call_wall_fut REAL, put_wall_fut REAL, zero_gamma_fut REAL,
    regime TEXT, n_contracts INTEGER,
    call_wall_oi REAL, put_wall_oi REAL, call_wall_oi_fut REAL, put_wall_oi_fut REAL,
    PRIMARY KEY (date, ticker))"""

SCHEMA: dict[str, str] = {
    "gamma": _GAMMA_SCHEMA,
    "gamma_premarket": _GAMMA_SCHEMA,
    "premarket": """(date TEXT, future TEXT, reference_ts TEXT, price REAL, onh REAL, onl REAL, on_mid REAL,
        vix REAL, rate_13w REAL, rate_5y REAL, rate_10y REAL, rate_30y REAL, source TEXT,
        prev_poc REAL, prev_vah REAL, prev_val REAL, prev_ib_high REAL, prev_ib_low REAL, prev_close REAL,
        on_poc REAL, on_vah REAL, on_val REAL, PRIMARY KEY (date, future))""",
    "session_levels": """(date TEXT, future TEXT, rth_open REAL, rth_high REAL, rth_low REAL, rth_close REAL,
        ib_high REAL, ib_low REAL, onh REAL, onl REAL, on_mid REAL, poc REAL, vah REAL, val REAL,
        PRIMARY KEY (date, future))""",
    "bars": """(symbol TEXT, ts TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL,
        PRIMARY KEY (symbol, ts))""",
    "macro": """(date TEXT PRIMARY KEY, vix REAL, rate_13w REAL, rate_5y REAL, rate_10y REAL, rate_30y REAL)""",
}
ORDER_BY = {"bars": "symbol, ts"}


def _to_sqlite(value: Any) -> Any:
    """Convert numpy scalars / NaN into types SQLite accepts."""
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    return value


def open_db(path: str | Path) -> sqlite3.Connection:
    """Open (and create if needed) the database with all tables."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    for name, definition in SCHEMA.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {name} {definition}")
    con.commit()
    return con


def upsert(con: sqlite3.Connection, table: str, rows: Iterable[dict[str, Any]], ignore_existing: bool = False) -> None:
    """INSERT OR REPLACE rows (idempotent: re-running a job never creates duplicates)."""
    rows = list(rows)
    if not rows:
        return
    cols = list(rows[0].keys())
    mode = "IGNORE" if ignore_existing else "REPLACE"
    sql = f"INSERT OR {mode} INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})"
    con.executemany(sql, [tuple(_to_sqlite(r[c]) for c in cols) for r in rows])
    con.commit()


def export_csv(db_path: str | Path, out_dir: str | Path | None = None) -> None:
    """Dump every table to CSV (handy for notebooks / spreadsheets)."""
    import pandas as pd

    db_path = Path(db_path)
    out_dir = Path(out_dir) if out_dir else db_path.parent / "export"
    out_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    for table in SCHEMA:
        df = pd.read_sql(f"SELECT * FROM {table} ORDER BY {ORDER_BY.get(table, 'date')}", con)
        df.to_csv(out_dir / f"{table}.csv", index=False)
        print(f"{table}: {len(df)} rows -> {out_dir / (table + '.csv')}")
    con.close()
