# LinkedIn texts

## "Projects" section

**Title:** Walk-forward classification of intraday level breaks on ES futures (dealer positioning + session levels)

**Description (paste-ready):**
Research project on whether widely used intraday reference levels (previous-session value area, overnight range, option-implied gamma walls / zero-gamma) carry measurable information about whether price breaks through them or gets rejected.

- Built an unattended data pipeline (Python, SQLite) for dealer GEX/DEX/vanna from public option chains, ES/NQ volume-profile and session levels, 5-minute bars, VIX and US Treasury yields.
- Framed the task as binary classification (break vs. hold within 60 min of the first touch of a level), with probability output as a risk/context estimate.
- Validation designed to avoid leakage: expanding-window walk-forward split by trading day, scalers fit per fold on training data only, early stopping on a time-ordered tail, Platt calibration on the latest training slice, day-block bootstrap for confidence intervals.
- Benchmarked a regularised PyTorch MLP (Dropout, BatchNorm, L2, early stopping) against logistic regression, random forest and gradient boosting; evaluated ROC-AUC, Brier score, calibration, confusion matrix and a cost-free risk/return proxy.
- Main takeaway: on a few hundred observations the results are noisy and I can't claim a robust edge; the project is mostly about getting the methodology right.

Stack: Python, pandas, NumPy, scikit-learn, PyTorch, SQLite, pytest.
Link: github.com/abenantesamu/level-break-classifier

## Post draft

I've been trading intraday for a while and kept asking myself a boring but important question: do the levels I look at every morning (previous value area, overnight high/low, gamma walls from the options market) actually tell me anything about what price does when it gets there?

So I built a small research pipeline to test it, and I tried to do it the careful way:

- the model only sees what was known before the touch
- walk-forward validation, split by trading day, no shuffling
- scalers and calibration fitted inside each fold, never on the test data
- a neural net compared against plain logistic regression, random forest and boosting
- AUC with bootstrap intervals, plus Brier score and calibration, because a model can rank well and still give bad probabilities

What I learned so far: with a few hundred observations everything is noisy, the neural net doesn't beat the simple baselines, and a "profitable-looking" payoff proxy is very easy to get by accident if you ignore costs. I'm treating this as a methodology exercise, not a trading edge.

Code, tests and a synthetic sample dataset are on GitHub (link in comments). I'd really appreciate feedback from anyone who works on validation or risk: what would you check next?

#quant #datascience #machinelearning #trading #python
