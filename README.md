# level-break-classifier

Walk-forward classification of **intraday level breaks on ES futures**, using dealer-positioning (GEX / zero-gamma / walls), session volume levels and macro context. A small PyTorch MLP is benchmarked against honest baselines under a validation scheme designed to avoid look-ahead leakage.

> I'm a student who trades intraday and wanted to see whether the stuff I look at on the screen (gamma levels, value areas, overnight range) carries *any* measurable information, and to learn how to test that properly. This is a research / learning project. It is **not** a trading system, it does not predict price, and nothing here is financial advice.

## Overview

The pipeline has three parts:

1. **Collector** (`src/collect.py`): runs unattended on a small server and stores, in SQLite, dealer-gamma levels computed from public option chains, ES/NQ session levels (POC/VAH/VAL, overnight H/L, initial balance), 5-minute bars, VIX and US Treasury yields.
2. **Feature builder** (`src/features.py`): turns each *first touch of a known level* during the cash session into one row of features and a binary label.
3. **Walk-forward training and evaluation** (`src/train_walkforward.py`, `src/evaluate.py`): trains a neural net and three baselines, scores them strictly out-of-sample and reports discrimination, calibration and a crude risk/return proxy.

## Problem formulation

Every morning (08:50 New York) a set of reference levels is known: previous-session POC / VAH / VAL / IB / close, the overnight high / low / mid / volume profile, and, when option data is available, the call wall, put wall and zero-gamma level translated into futures points.

**One observation = the first time price touches one of those levels during RTH** (09:30-16:00 NY), at least 3 bars after the open.

**Label** (`broke`), looking forward from the touch bar:

- `1` (break): a 5-minute close at least **0.10 %** beyond the level within the next **12 bars (60 min)**
- `0` (hold): a 5-minute close at least 0.10 % back on the original side first
- no label (and the row is dropped) if neither happens

So the task is a **binary classification of level break vs. hold, with a probability output**. It is a proxy for "does price expand through this level or get rejected", which is related to regime (trending / expanding vs. mean-reverting) but is *not* a volatility-regime model, and I don't want to oversell it as one. The probability can be used as a risk / context estimate (how likely is it that this level fails if tested?), not as an entry signal.

**Features** (all computed from bars strictly before the touch bar, or from the 08:50 snapshot):

| group | examples |
|---|---|
| base | side, minutes from open, distance from the open, confluence of nearby levels, inside previous value area, VIX, VIX change, gamma regime, distance to zero gamma |
| `phys_*` (hand-made) | approach velocity / acceleration, range compression, volume flow density, volume density at the level from yesterday's profile, density jump behind vs. beyond the level, a "price impact" term, dealer-gamma gradient at the level |

The `phys_*` features are inspired by fluid dynamics (I was studying shock waves at the time). They are **heuristics, not laws**; the whole point of the ablation (`--feature-set base | physics_simple | all`) is to check whether they add anything over the plain features. On the real data they did not clearly do so, and the sample is small enough that I can't claim either way.

## Anti-leakage validation pipeline

The part I care most about. Everything below is enforced in code and covered by `tests/test_leakage.py`.

- **Walk-forward, expanding window, split by trading day.** A session is never half train / half test. Test blocks (default 5 days) always come strictly after their training window, with an optional embargo (`walk_forward.embargo_days`).
- **No random `train_test_split` / shuffled K-fold anywhere.**
- **Scaling inside the fold.** `StandardScaler` / `RobustScaler` are fit on the training rows of each fold only (for the MLP, on the training part of the training window, so the early-stopping slice is also untouched). No median / mean imputation over the full sample: the only imputation is a fixed constant.
- **Early stopping on a time-ordered tail** of the training window (last 20 %), never a random hold-out.
- **Calibration without peeking.** Platt scaling is fitted on the *most recent* slice of the training window (model trained on the older part), then applied to the test block.
- **Features only use the past.** Level snapshot at 08:50; rolling quantities use bars before the touch bar; the label window starts at the touch bar. The pre-market option IV is the *previous evening's* IV (pre-open quotes are stale), and the chain is stored raw so it can be recomputed.
- **Uncertainty on the metric.** AUC gets a 95 % interval from a bootstrap that resamples whole **days** (touches within one day are correlated, so resampling rows would be too optimistic).

```
 days:   |----------- train (expanding) ------------|-- test block --|
                                                     |----------- train ------------|-- test --|  ...
 inside each fold:  fit scaler(train) -> fit model(train) -> [calibrate on last slice of train] -> predict(test)
```

## Models: neural net vs. baselines

| model | notes |
|---|---|
| `prior` | always predicts the training base rate (the floor) |
| `logistic` | StandardScaler + L2 logistic regression |
| `random_forest` | 300 trees, depth <= 6, `min_samples_leaf=5` |
| `gradient_boosting` | sklearn `HistGradientBoosting`, depth 3, lr 0.05 |
| `mlp` | PyTorch, 2 hidden layers (32-16), **BatchNorm + ReLU + Dropout(0.3)**, **L2 via AdamW weight decay**, **early stopping** (patience 20), average of 3 seeds |
| `*_cal` | the same models with Platt-calibrated probabilities |

On a few hundred tabular rows a small MLP is not expected to beat a regularised linear model or a forest, and in my runs it mostly doesn't. It's in here because the interesting question is *how it behaves under the same honest protocol*, not because I expect it to win. Hyper-parameters live in `config.yaml` and were **not** tuned on the test folds.

## Evaluation metrics

All metrics are computed on out-of-sample predictions only:

- **ROC-AUC** with 95 % day-block bootstrap interval, **F1**, **accuracy vs. the majority-class accuracy**
- **Brier score** (0.25 = always saying 50 %), **log loss**, **expected calibration error**, reliability diagram
- **Confusion matrix** (`reports/confusion_mlp.png`)
- **Risk / return proxy**: act only when `P(break) >= 0.6` or `<= 0.4`, +1 if right, -1 if wrong (even odds, **no costs, no slippage, no sizing**), then annualised Sharpe-like ratio, max drawdown, cumulative payoff. This is *not* a backtest. It only converts "how often is the model right when it's confident" into familiar numbers, and it flatters weak signals (see below).

### What the sample run looks like

`python scripts/make_sample_data.py && python -m src.train_walkforward` on the **synthetic** file (160 days, 552 touches, 444 out-of-sample, a weak signal planted by construction):

| model | AUC (95 % CI) | Brier | ECE | accuracy (majority) |
|---|---|---|---|---|
| prior | 0.500 | 0.251 | 0.03 | 0.529 (0.529) |
| logistic | 0.593 (0.54-0.64) | 0.272 | 0.14 | 0.590 |
| random forest | 0.598 (0.54-0.65) | 0.242 | 0.04 | 0.559 |
| gradient boosting | 0.584 (0.53-0.63) | 0.269 | 0.13 | 0.570 |
| MLP | 0.546 (0.48-0.60) | 0.251 | 0.03 | 0.532 |

Full table in [`docs/sample_metrics.md`](docs/sample_metrics.md); plots in `docs/img/`. Two things worth noticing, and they are the reason this repo exists:

- Models that rank a bit better (logistic, boosting) are **worse calibrated** (Brier above 0.25, ECE 0.13-0.14) than the dumb prior. Good AUC with bad probabilities is a real thing; calibration fixes part of it at the cost of some AUC.
- The proxy Sharpe of 4+ for a model with AUC 0.59 is absurd, and that's the point: an even-odds, zero-cost payoff makes small edges look huge. Don't trust numbers like this without costs and a real execution model.

## Limitations (please read)

- **Small sample.** A few hundred touches over a few months. Out-of-sample AUC on my real data moved between roughly 0.4 and 0.7 from one retraining to the next, which is what noise looks like. I treat the result as "not distinguishable from weak or no edge" rather than a finding.
- **Overlapping, correlated observations.** Several levels can be touched the same day by the same move. Day-block bootstrapping helps, it doesn't remove the problem.
- **Data quality.** Free, delayed sources (CBOE public endpoint, Yahoo Finance). Open interest is end-of-day; dealer positioning is *assumed* (dealers long calls / short puts), not observed. Walls and zero-gamma are model outputs, not facts.
- **Label design.** The 0.10 % / 60 min definition is a choice. Results will change with it.
- **Multiple testing.** I tried feature groups and a few model variants; every extra look makes a good-looking number less trustworthy.
- **No transaction costs, no execution model.** The proxy P&L is illustrative only.
- The synthetic sample cannot say anything about markets.

## Project structure

```
.
├── config.yaml              # all parameters (paths, levels, label, walk-forward, models)
├── .env.example             # optional: remote host for `collect pull` (never commit .env)
├── requirements.txt
├── src/
│   ├── collect.py           # unattended collector + CLI (cron helpers, export, pull)
│   ├── options.py           # Black-Scholes greeks (numpy), CBOE chain download, GEX/DEX/vanna, walls, zero gamma
│   ├── sessions.py          # volume profile, session levels, overnight range, 08:50 snapshot
│   ├── storage.py           # SQLite schema + idempotent upserts
│   ├── features.py          # touch dataset + feature groups + design matrix
│   ├── model.py             # PyTorch MLP (Dropout/BatchNorm/L2/early stopping) + sklearn baselines
│   ├── train_walkforward.py # expanding-window walk-forward, per-fold scaling, calibration
│   ├── evaluate.py          # metrics, bootstrap CI, plots, markdown report
│   ├── config.py, utils.py
├── scripts/make_sample_data.py   # synthetic dataset generator
├── data/sample/touches_sample.csv # synthetic, tracked; everything else in data/ is gitignored
├── tests/                   # leakage tests + dataset builder test (pytest)
├── notebooks/               # walkthrough notebook
└── docs/                    # sample metrics, figures, LinkedIn text
```

## Quickstart

```bash
git clone <this repo> && cd level-break-classifier
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # add requirements-dev.txt for pytest

python scripts/make_sample_data.py         # synthetic data (or point --data at your own touch CSV)
python -m src.train_walkforward            # walk-forward run, writes reports/
pytest -q                                  # leakage + pipeline tests
```

Collecting your own data (optional, runs on any always-on machine):

```bash
python -m src.collect backfill             # ~60 days of session levels / snapshots (no gamma history)
python -m src.collect install_cron         # prints crontab lines; add --apply to install
# later, on the analysis machine:
cp .env.example .env && $EDITOR .env       # REMOTE_HOST, REMOTE_SSH_KEY, REMOTE_DATA_DIR
python -m src.collect pull
```

Then build the touch CSV with `src.features.build_touch_dataset(...)` (see `notebooks/01_walkthrough.ipynb`) and pass it to `--data`.

## Roadmap

Block-bootstrap / permutation tests for the AUC against a shuffled-label null, purged walk-forward with an explicit label horizon, costs in the proxy P&L, a longer history, and a regression head for expected extension beyond the level.

## License

MIT. See `LICENSE`.
