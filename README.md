# VAR(1) Sector Rotation Model — Daily PnL Benchmarking Pipeline

A vector autoregression (VAR) forecasting model for daily US sector ETF
returns, evaluated with the PnL-markout benchmarking pipeline of Cucuringu,
*A Pipeline for Benchmarking Forecasts in Financial Time Series Data*.

The model exploits day-ahead lead–lag effects between the 9 SPDR sector ETFs
(XLF, XLB, XLK, XLV, XLI, XLU, XLY, XLP, XLE), hedged against the market
using SPY.

## Headline result (out-of-sample, Jan 2004 – Dec 2020, 4,271 days)

| Target                        | Ann. Sharpe | PPT (bps) | Hit ratio |
|-------------------------------|-------------|-----------|-----------|
| Market-excess (hedged, MR)    | **1.76**    | 3.55      | 52.1%     |
| Raw returns (unhedged, RR)    | 0.60        | 2.11      | 50.2%     |

Sharpe significance p ≈ 1e-12 (skew/kurtosis-corrected test, Bailey &
López de Prado). Hedging against SPY roughly triples the Sharpe, consistent
with the market-excess-return argument in the pipeline document.

## Model

- **Data:** daily close-to-close returns (pvCLCL), 2000–2020, converted to
  log-returns; market-excess returns computed as sector minus SPY (beta = 1).
- **Estimation:** VAR(1) fit by OLS on a **4-year (1008-day) sliding
  window**, winsorized at 1% per instrument within each window, **refit
  every day** (walk-forward; the training window ends strictly before the
  prediction day, so all results are out-of-sample).
- **Signal:** the model's one-day-ahead forecast of each sector's excess
  return. Positions are sign(signal) with equal $1 bets.
- **Evaluation:** daily PnL = Σ sign(sᵢ)·fretᵢ (eq. 6); annualized Sharpe =
  mean/std·√252 (eq. 7); PPT, hit ratio, long ratio, and quantile portfolios
  (top 100/75/50/25% by |signal|) per the pipeline document.

## Files

- `var_pipeline.py` — self-contained script: loads the data, runs the
  sliding-window VAR(1), and prints the full evaluation (Sharpe table by
  target × quantile portfolio, significance tests, per-year Sharpe).
- `make_var_features.py` — runs the same model but writes its forecasts and
  realized returns as daily `features_YYYYMMDD.pkl` files, the input format
  of the AlphaMark benchmarking harness
  (https://github.com/mcucurin/alphamark), which reproduces the same
  headline numbers independently.
- `nirvar_pipeline.py` — NIRVAR extension (Martin, Reinert & Cucuringu,
  arXiv:2407.13314): network-restricted VAR(1) on the full 694-stock
  universe, same window/hedge/evaluation. Sharpe 3.00 vs 1.76 baseline.
- `make_nirvar_features.py` — writes both models' signals as AlphaMark
  daily input files for side-by-side benchmarking. Requires
  nirvar_signals.pkl produced by nirvar_pipeline.py.

## How to run

Requires Python 3.10+ with `numpy`, `pandas`, `scipy`.

1. Edit the `DATA` constant at the top of each script to point to your copy
   of `pvCLCL_20000103_20201231.csv` (matrix format: rows = tickers,
   columns = days). **The data file is not included in this repository.**
2. Run:

   ```bash
   python3 var_pipeline.py        # prints the full results table
   python3 make_var_features.py   # writes AlphaMark input files
  
