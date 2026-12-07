"""Generate a small SYNTHETIC touch dataset so the pipeline runs without any private market data.

The numbers are random draws with a deliberately weak link to the label (a few features carry a small
signal, the rest are noise). They do NOT describe the real market and results on this file should not
be read as evidence of anything: it only exists to exercise the code end to end.

    python scripts/make_sample_data.py --days 160 --seed 7
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LEVELS = ["prev_poc", "prev_vah", "prev_val", "prev_ib_high", "prev_ib_low", "prev_close",
          "onh", "onl", "on_mid", "on_poc", "on_vah", "on_val", "call_wall_fut", "put_wall_fut", "zero_gamma_fut"]


def make(days: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=days).strftime("%Y-%m-%d")
    rows = []
    for d in dates:
        vix = float(np.clip(rng.lognormal(np.log(17), 0.25), 10, 60))
        regime = int(rng.choice([-1, 1], p=[0.35, 0.65]))
        for lvl in rng.choice(LEVELS, size=rng.integers(2, 6), replace=False):
            side = int(rng.choice([-1, 1]))
            has_gamma = int(lvl.endswith("_fut") or rng.random() < 0.8)
            r = {"date": d, "level": lvl, "level_price": 5000 + rng.normal(0, 60), "side": side,
                 "minutes_from_open": int(rng.integers(15, 300)), "dist_open_pct": abs(rng.normal(0.3, 0.25)),
                 "confluences": int(rng.poisson(0.6)), "inside_prev_va": int(rng.random() < 0.5),
                 "on_poc_vs_prev_poc_pct": rng.normal(0, 0.3), "vix": vix, "vix_change_pct": rng.normal(0, 3),
                 "gamma_regime": regime if has_gamma else 0, "dist_zero_gamma_pct": rng.normal(0, 0.6),
                 "phys_velocity": rng.normal(0.3, 1.2), "phys_acceleration": rng.normal(0, 1.0),
                 "phys_compression": abs(rng.normal(1, 0.35)), "phys_flow_density": abs(rng.normal(1.1, 0.5)),
                 "phys_level_density": rng.beta(1.2, 2.5), "phys_shock_index": abs(rng.normal(1.5, 0.8)),
                 "phys_mach": rng.normal(0.3, 0.9), "phys_sound_speed": abs(rng.normal(0.3, 0.1)),
                 "phys_convective_acc": rng.normal(0, 0.5), "phys_density_jump": rng.normal(0, 0.3),
                 "phys_rh_shock_speed": rng.normal(0, 1.5), "phys_gamma_viscosity": rng.normal(0, 0.4) * has_gamma,
                 "phys_pressure_gradient": rng.normal(0, 0.3) * has_gamma, "phys_pressure_force": rng.normal(0, 1.0),
                 "phys_inv_shock_time": abs(rng.normal(0, 0.2)) * has_gamma,
                 "phys_shock_thickness": abs(rng.normal(1, 0.6)),
                 "es_vix_corr": rng.normal(-0.2, 0.4), "gamma_available": has_gamma}
            # weak signal: faster approach + negative gamma + low density beyond -> a bit more likely to break
            z = (-0.1 + 0.70 * r["phys_velocity"] - 0.55 * r["gamma_regime"] + 1.2 * r["phys_density_jump"]
                 - 0.5 * (r["phys_compression"] - 1) + rng.normal(0, 1.0))
            r["broke"] = int(rng.random() < 1 / (1 + np.exp(-z)))
            r["extension_pts"] = float(abs(rng.normal(9, 4))) if r["broke"] else 0.0
            rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=160)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/sample/touches_sample.csv")
    a = ap.parse_args()
    df = make(a.days, a.seed).round(5)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} synthetic touches over {df['date'].nunique()} days, break rate {df['broke'].mean():.0%} -> {a.out}")
