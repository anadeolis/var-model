"""
Generate AlphaMark daily feature PKLs from the VAR(1) sliding-window model.

Runs the same model as ../var_pipeline.py (VAR(1) on market-excess CLCL
log-returns of the 9 sector ETFs, 4-year sliding lookback, refit daily) and
writes one file per out-of-sample day to input/DAILY_FEATURES_PKL/, in the
format main.py expects:

    ticker | pret_VAR1_4y | fret_CLCL_RR | fret_CLCL_MR | betsize_equal

SPY is included as the market-proxy row (spy_ticker in main.py) with a zero
signal, so it is never traded but provides the benchmark return.

Usage:  python3 make_var_features.py     (then: python3 main.py)
"""

import os
import numpy as np
import pandas as pd

DATA = "/Users/anasantana/Downloads/Matrix_Format_SubsetUniverse/pvCLCL_20000103_20201231.csv"
SECTORS = ["XLF", "XLB", "XLK", "XLV", "XLI", "XLU", "XLY", "XLP", "XLE"]
MKT = "SPY"
LOOKBACK = 4 * 252
WINSOR = 0.01
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "input", "DAILY_FEATURES_PKL")

# load data
raw = pd.read_csv(DATA, index_col=0)
raw.columns = pd.to_datetime([c[1:] for c in raw.columns], format="%Y%m%d")
univ = raw.loc[SECTORS + [MKT]].T.astype(float)
rets = np.log1p(univ)                                    # log-returns
xrets = rets[SECTORS].sub(rets[MKT], axis=0)             # market-excess, beta=1

dates = rets.index
T, n = xrets.shape
X = xrets.values

# sliding-window VAR(1)
def winsorize_window(W, q=WINSOR):
    lo = np.quantile(W, q, axis=0)
    hi = np.quantile(W, 1 - q, axis=0)
    return np.clip(W, lo, hi)

signals = np.full((T, n), np.nan)
for t in range(LOOKBACK, T):
    W = winsorize_window(X[t - LOOKBACK:t])              # strictly before day t
    Y, Z = W[1:], W[:-1]
    Zd = np.column_stack([np.ones(len(Z)), Z])
    B, *_ = np.linalg.lstsq(Zd, Y, rcond=None)
    signals[t] = np.array([1.0, *W[-1]]) @ B

sig = pd.DataFrame(signals, index=dates, columns=SECTORS).dropna()

# write daily feature PKLs
os.makedirs(OUT_DIR, exist_ok=True)
for day in sig.index:
    d = day.strftime("%Y%m%d")
    df = pd.DataFrame({
        "ticker":        SECTORS + [MKT],
        "pret_VAR1_4y":  list(sig.loc[day].values) + [0.0],       # SPY untraded
        "fret_CLCL_RR":  list(rets.loc[day, SECTORS].values) + [rets.loc[day, MKT]],
        "fret_CLCL_MR":  list(xrets.loc[day].values) + [0.0],
        "betsize_equal": 1.0,                                      # $1 bets (PPT)
    })
    df.to_pickle(os.path.join(OUT_DIR, f"features_{d}.pkl"))

print(f"wrote {len(sig)} daily feature files to {OUT_DIR}")
print(f"span: {sig.index[0].date()} .. {sig.index[-1].date()}")
