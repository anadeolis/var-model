"""
NIRVAR alpha + PnL-markout evaluation (daily), following the same benchmarking
pipeline as var_pipeline.py, with the model replaced by NIRVAR:

  "NIRVAR: Network Informed Restricted Vector Autoregression"
  (Martin, Reinert, Cucuringu — https://arxiv.org/pdf/2407.13314,
   code: https://github.com/bmartin9/NIRVAR)

Algorithm per refit date (mirrors models/FinancialReturns/NIRVAR/backtest.py):
  1. Take the 4-year (1008-day) sliding window of market-excess CLCL log-returns
     for the FULL universe (694 names; SPY held out as the beta=1 hedge).
  2. Pearson correlation matrix of the window.
  3. Spectral embedding: top-d eigenvectors scaled by sqrt(eigenvalues), with d
     chosen by the Marchenko-Pastur cutoff (1 + sqrt(N/T))^2.
  4. GMM clustering with k = d components (kmeans++ init, fixed seed).
  5. Restricted VAR(1), no intercept: each stock is regressed ONLY on stocks in
     its own cluster (block-diagonal Phi). Since all members of a cluster share
     the same predictor set, this is one multi-output OLS per cluster --
     numerically identical to the repo's per-stock ols_parameters(), just fast.
  6. Signal for day t = Phi @ (day t-1 returns).

Refit cadence: every REFIT_EVERY trading days (predictions are still daily,
using the latest fitted model). Set REFIT_EVERY = 1 to refit daily like the
paper (slower).

Evaluation: identical to var_pipeline.py (PDF eq. 6/7, quantile portfolios,
skew/kurtosis-corrected Sharpe test).
"""

import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans

DATA = "/Users/anasantana/Downloads/Matrix_Format_SubsetUniverse/pvCLCL_20000103_20201231.csv"
MKT = "SPY"
LOOKBACK = 4 * 252          # 4-year sliding window (paper uses 1004)
WINSOR = 0.01               # 1% two-sided winsorization within window
REFIT_EVERY = 5             # refit embedding/clusters/OLS weekly; predict daily
SEED = 4436                 # same seed family as the repo's config

# load data
raw = pd.read_csv(DATA, index_col=0)
raw.columns = pd.to_datetime([c[1:] for c in raw.columns], format="%Y%m%d")
univ = raw.T.astype(float)                               # days x 695 tickers
rets = np.log1p(univ).fillna(0.0)                        # 15 isolated NaNs -> flat day
tickers = [c for c in rets.columns if c != MKT]          # 694 tradables
xrets = rets[tickers].sub(rets[MKT], axis=0)             # market-excess, beta=1

dates = rets.index
T, n = xrets.shape
X = xrets.values
print(f"universe: {n} instruments, market = {MKT} | days = {T}")

#  model steps
def winsorize_window(W, q=WINSOR):
    lo = np.quantile(W, q, axis=0)
    hi = np.quantile(W, 1 - q, axis=0)
    return np.clip(W, lo, hi)

def nirvar_fit(W, seed):
    """One NIRVAR estimation on window W (T_w x n). Returns (labels, blocks)
    where blocks[c] = (member_indices, Phi_c) for each cluster c."""
    T_w, N = W.shape
    C = np.corrcoef(W.T)                                 # Pearson correlations
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 1.0)
    evals, evecs = np.linalg.eigh(C)                     # ascending
    cutoff = (1 + np.sqrt(N / T_w)) ** 2                 # Marchenko-Pastur
    d = max(int((evals > cutoff).sum()), 2)
    lam, V = evals[-d:], evecs[:, -d:]
    emb = V * np.sqrt(lam)                               # spectral embedding (n x d)
    try:
        labels = GaussianMixture(n_components=d, random_state=seed,
                                 init_params="k-means++").fit_predict(emb)
    except Exception:
        labels = KMeans(n_clusters=d, random_state=seed, n_init="auto").fit_predict(emb)
    blocks = []
    Z, Y = W[:-1], W[1:]                                 # yesterday -> today pairs
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        Phi_c, *_ = np.linalg.lstsq(Z[:, idx], Y[:, idx], rcond=None)
        blocks.append((idx, Phi_c))                      # no intercept (as in repo)
    return labels, blocks, d

def nirvar_predict(blocks, x_last):
    """Signal = block-diagonal Phi applied to the latest day's returns."""
    s = np.zeros(len(x_last))
    for idx, Phi_c in blocks:
        s[idx] = x_last[idx] @ Phi_c
    return s

# sliding-window backtest
t0 = time.perf_counter()
signals = np.full((T, n), np.nan)
blocks, d_used = None, []
for t in range(LOOKBACK, T):
    W = winsorize_window(X[t - LOOKBACK:t])              # data strictly before day t
    if blocks is None or (t - LOOKBACK) % REFIT_EVERY == 0:
        _, blocks, d = nirvar_fit(W, SEED)
        d_used.append(d)
    signals[t] = nirvar_predict(blocks, W[-1])
    if (t - LOOKBACK) % 500 == 0:
        el = time.perf_counter() - t0
        print(f"  day {t - LOOKBACK}/{T - LOOKBACK}  (d={d}, {el:.0f}s elapsed)")

sig = pd.DataFrame(signals, index=dates, columns=tickers).dropna()
fret_RR = rets[tickers].loc[sig.index]
fret_MR = xrets.loc[sig.index]
print(f"OOS: {sig.index[0].date()} .. {sig.index[-1].date()} ({len(sig)} days), "
      f"embedding dim d: min {min(d_used)} / median {int(np.median(d_used))} / max {max(d_used)}")

#  metrics
def sharpe_test(v):
    v = np.asarray(v)
    sr = v.mean() / v.std(ddof=1)
    Ti = len(v)
    g3 = stats.skew(v)
    g4 = stats.kurtosis(v, fisher=False)
    p1 = stats.norm.cdf(sr / np.sqrt((1 - g3 * sr + (g4 - 1) * sr**2 / 4) / (Ti - 1)))
    return sr, min(p1, 1 - p1) * 2

def evaluate(sig, fret, top_frac=1.0):
    s, f = sig.values, np.nan_to_num(fret.values, nan=0.0)
    if top_frac < 1.0:
        k = max(1, int(np.ceil(top_frac * s.shape[1])))   # ceil, as in AlphaMark
        thresh = np.sort(np.abs(s), axis=1)[:, -k][:, None]
        s = np.where(np.abs(s) >= thresh, s, 0.0)
    pos = np.sign(s)
    pnl = (pos * f).sum(axis=1)
    ntrades = (pos != 0).sum(axis=1)
    ann_sr = pnl.mean() / pnl.std(ddof=1) * np.sqrt(252)
    _, pval = sharpe_test(pnl)
    ppt_bps = pnl.sum() / ntrades.sum() * 1e4
    traded = pos != 0
    hit = (np.sign(f)[traded] == pos[traded]).mean()
    long_ratio = (pos[traded] > 0).mean()
    return dict(pnl=pd.Series(pnl, index=sig.index), ann_sr=ann_sr, pval=pval,
                ppt_bps=ppt_bps, ann_ret_bps=ppt_bps * 252, hit=hit, long=long_ratio)

rows = []
for tgt_name, fret in [("fret_CLCL_MR", fret_MR), ("fret_CLCL_RR", fret_RR)]:
    for frac, qr in [(1.0, "qr_1 (100%)"), (0.75, "qr_2 (75%)"),
                     (0.50, "qr_3 (50%)"), (0.25, "qr_4 (25%)")]:
        r = evaluate(sig, fret, frac)
        rows.append([tgt_name, qr, r["ann_sr"], r["pval"], r["ppt_bps"],
                     r["ann_ret_bps"] / 100, r["hit"], r["long"]])
res = pd.DataFrame(rows, columns=["target", "qrank", "ann_Sharpe", "SR_pval",
                                  "PPT_bps", "ann_ret_%", "hitRatio", "longRatio"])
print()
print(res.to_string(index=False,
      formatters={"ann_Sharpe": "{:.2f}".format, "SR_pval": "{:.4f}".format,
                  "PPT_bps": "{:.2f}".format, "ann_ret_%": "{:.2f}".format,
                  "hitRatio": "{:.3f}".format, "longRatio": "{:.3f}".format}))

best = evaluate(sig, fret_MR, 1.0)
print()
print(f"HEADLINE  NIRVAR 4y sliding window, {n} stocks, hedged (fret_CLCL_MR, qr_1):")
print(f"  annualized Sharpe = {best['ann_sr']:.2f}   (p-value {best['pval']:.2e})")
print(f"  PPT = {best['ppt_bps']:.2f} bps/trade   hit ratio = {best['hit']:.3f}")

per_year = best["pnl"].groupby(best["pnl"].index.year).apply(
    lambda v: v.mean() / v.std(ddof=1) * np.sqrt(252))
print("\nper-year Sharpe (hedged, full portfolio):")
print(per_year.round(2).to_string())

# save signals so AlphaMark features can be generated without re-running
import os
OUT = os.path.dirname(os.path.abspath(__file__))
sig.to_pickle(os.path.join(OUT, "nirvar_signals.pkl"))
best["pnl"].cumsum().to_csv(os.path.join(OUT, "cumpnl_NIRVAR_MR.csv"))
print(f"\nsaved signals -> {os.path.join(OUT, 'nirvar_signals.pkl')}")
print(f"total runtime: {time.perf_counter() - t0:.0f}s")
