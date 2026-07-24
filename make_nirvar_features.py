"""
Generate AlphaMark daily feature PKLs containing BOTH models' signals:

  pret_VAR1_4y   -- baseline VAR(1) on the 9 sector ETFs (nonzero only for them)
  pret_NIRVAR_4y -- NIRVAR on the full 694-stock universe (nonzero for all)

Each daily file has 695 rows (694 tradables + SPY market-proxy row with zero
signals). Run nirvar_pipeline.py first (it saves nirvar_signals.pkl), then:

    python3 make_nirvar_features.py
    python3 main.py
"""

import os
import numpy as np
import pandas as pd

DATA = "/Users/anasantana/Downloads/Matrix_Format_SubsetUniverse/pvCLCL_20000103_20201231.csv"
SECTORS = ["XLF", "XLB", "XLK", "XLV", "XLI", "XLU", "XLY", "XLP", "XLE"]
MKT = "SPY"
LOOKBACK = 4 * 252
WINSOR = 0.01
HERE = os.path.dirname(os.path.abspath(__file__))
NIRVAR_SIG = os.path.join(HERE, "..", "nirvar_signals.pkl")
OUT_DIR = os.path.join(HERE, "input", "DAILY_FEATURES_PKL")

# load data
raw = pd.read_csv(DATA, index_col=0)
raw.columns = pd.to_datetime([c[1:] for c in raw.columns], format="%Y%m%d")
univ = raw.T.astype(float)
rets = np.log1p(univ).fillna(0.0)
tickers = [c for c in rets.columns if c != MKT]
xrets = rets[tickers].sub(rets[MKT], axis=0)

# baseline sector VAR(1) signals
def winsorize_window(W, q=WINSOR):
    lo = np.quantile(W, q, axis=0)
    hi = np.quantile(W, 1 - q, axis=0)
    return np.clip(W, lo, hi)

Xs = xrets[SECTORS].values
T = len(Xs)
var_signals = np.full((T, len(SECTORS)), np.nan)
for t in range(LOOKBACK, T):
    W = winsorize_window(Xs[t - LOOKBACK:t])
    Y, Z = W[1:], W[:-1]
    Zd = np.column_stack([np.ones(len(Z)), Z])
    B, *_ = np.linalg.lstsq(Zd, Y, rcond=None)
    var_signals[t] = np.array([1.0, *W[-1]]) @ B
sig_var = pd.DataFrame(var_signals, index=rets.index, columns=SECTORS).dropna()

# NIRVAR signals
sig_nirvar = pd.read_pickle(NIRVAR_SIG)                  # days x 694 tickers
days = sig_nirvar.index.intersection(sig_var.index)

# write daily feature PKLs
os.makedirs(OUT_DIR, exist_ok=True)
all_tickers = tickers + [MKT]
sector_pos = {tk: i for i, tk in enumerate(SECTORS)}
for day in days:
    d = day.strftime("%Y%m%d")
    var_col = np.zeros(len(all_tickers))
    for tk in SECTORS:
        var_col[tickers.index(tk)] = sig_var.loc[day, tk]
    df = pd.DataFrame({
        "ticker":         all_tickers,
        "pret_VAR1_4y":   var_col,                                    # 9 ETFs only
        "pret_NIRVAR_4y": list(sig_nirvar.loc[day].values) + [0.0],   # all stocks
        "fret_CLCL_RR":   list(rets.loc[day, tickers].values) + [rets.loc[day, MKT]],
        "fret_CLCL_MR":   list(xrets.loc[day].values) + [0.0],
        "betsize_equal":  1.0,
    })
    df.to_pickle(os.path.join(OUT_DIR, f"features_{d}.pkl"))

print(f"wrote {len(days)} daily files ({len(all_tickers)} tickers, 2 signals) to {OUT_DIR}")
