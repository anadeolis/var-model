"""
VAR alpha + PnL-markout evaluation pipeline (daily), following

Model : VAR(1) on market-excess close-to-close log-returns of the 9 sector ETFs
        {XLF,XLB,XLK,XLV,XLI,XLU,XLY,XLP,XLE}, hedged with SPY (beta=1).
Scheme: sliding window, lookback = 4 years (1008 trading days), refit daily,
        predict next-day return, signal s_i(t) = predicted return.
Eval  : PnL_t = sum_i sign(s_i(t)) * fret_i(t)   (PPT convention, $1 bets)
        SR = mean(PnL)/std(PnL) * sqrt(252), Sharpe significance test
        (skew/kurtosis-corrected, Bailey & Lopez de Prado style as in the PDF),
        PPT, hit ratio, long ratio, quantile portfolios, cumsum PnL.
"""

import numpy as np
import pandas as pd
from scipy import stats

DATA = "/Users/anasantana/Downloads/Matrix_Format_SubsetUniverse/pvCLCL_20000103_20201231.csv"
SECTORS = ["XLF", "XLB", "XLK", "XLV", "XLI", "XLU", "XLY", "XLP", "XLE"]
MKT = "SPY"
LOOKBACK = 4 * 252          # 4-year sliding window
WINSOR = 0.01               # 1% two-sided winsorization of past returns

# load data
raw = pd.read_csv(DATA, index_col=0)
raw.columns = pd.to_datetime([c[1:] for c in raw.columns], format="%Y%m%d")
univ = raw.loc[SECTORS + [MKT]].T.astype(float)          # days x instruments
rets = np.log1p(univ)                                    # log-returns (PDF sec. 4)

# market-excess returns, beta = 1
xrets = rets[SECTORS].sub(rets[MKT], axis=0)

dates = rets.index
T, n = xrets.shape
X = xrets.values

# sliding-window VAR(1) forecasts
def winsorize_window(W, q=WINSOR):
    """Winsorize across time, per instrument """
    lo = np.quantile(W, q, axis=0)
    hi = np.quantile(W, 1 - q, axis=0)
    return np.clip(W, lo, hi)

signals = np.full((T, n), np.nan)
for t in range(LOOKBACK, T):
    W = winsorize_window(X[t - LOOKBACK:t])              # data strictly before day t
    Y, Z = W[1:], W[:-1]
    Zd = np.column_stack([np.ones(len(Z)), Z])           # VAR(1): Y = c + A z + e
    B, *_ = np.linalg.lstsq(Zd, Y, rcond=None)
    signals[t] = np.array([1.0, *W[-1]]) @ B             # forecast for day t

sig = pd.DataFrame(signals, index=dates, columns=SECTORS).dropna()

# targets (fret): realized returns on day t, raw (RR) and market-excess (MR)
fret_RR = rets[SECTORS].loc[sig.index]
fret_MR = xrets.loc[sig.index]

# metrics
def sharpe_test(v):
    """Two-tailed p-value for SR != 0 with skew/kurtosis correction."""
    v = np.asarray(v)
    sr = v.mean() / v.std(ddof=1)
    Ti = len(v)
    g3 = stats.skew(v)
    g4 = stats.kurtosis(v, fisher=False)                
    p1 = stats.norm.cdf(sr / np.sqrt((1 - g3 * sr + (g4 - 1) * sr**2 / 4) / (Ti - 1)))
    return sr, min(p1, 1 - p1) * 2

def evaluate(sig, fret, top_frac=1.0):
    """PnL markout for the top-|s| fraction of names each day (quantile portfolio)."""
    s, f = sig.values, fret.values
    if top_frac < 1.0:
        k = max(1, int(round(top_frac * s.shape[1])))
        thresh = np.sort(np.abs(s), axis=1)[:, -k][:, None]
        s = np.where(np.abs(s) >= thresh, s, 0.0)
    pos = np.sign(s)
    pnl = (pos * f).sum(axis=1)                          # PnL_t, $1 bets  (eq. 6)
    ntrades = (pos != 0).sum(axis=1)
    ann_sr = pnl.mean() / pnl.std(ddof=1) * np.sqrt(252) # eq. 7
    _, pval = sharpe_test(pnl)
    ppt_bps = pnl.sum() / ntrades.sum() * 1e4            # eq. 13, in bps
    traded = pos != 0
    hit = (np.sign(f)[traded] == pos[traded]).mean()
    long_ratio = (pos[traded] > 0).mean()
    return dict(pnl=pd.Series(pnl, index=sig.index), ann_sr=ann_sr, pval=pval,
                ppt_bps=ppt_bps, ann_ret_bps=ppt_bps * 252, hit=hit, long=long_ratio)

print(f"universe          : {n} sector ETFs, market = {MKT} (beta=1 hedge)")
print(f"data span         : {dates[0].date()} .. {dates[-1].date()}  ({T} days)")
print(f"lookback          : {LOOKBACK} days (4y), refit daily, walk-forward")
print(f"out-of-sample     : {sig.index[0].date()} .. {sig.index[-1].date()}  ({len(sig)} days)")
print()

rows = []
for tgt_name, fret in [("fret_CLCL_MR", fret_MR), ("fret_CLCL_RR", fret_RR)]:
    for frac, qr in [(1.0, "qr_1 (100%)"), (0.75, "qr_2 (75%)"),
                     (0.50, "qr_3 (50%)"), (0.25, "qr_4 (25%)")]:
        r = evaluate(sig, fret, frac)
        rows.append([tgt_name, qr, r["ann_sr"], r["pval"], r["ppt_bps"],
                     r["ann_ret_bps"] / 100, r["hit"], r["long"]])
res = pd.DataFrame(rows, columns=["target", "qrank", "ann_Sharpe", "SR_pval",
                                  "PPT_bps", "ann_ret_%", "hitRatio", "longRatio"])
print(res.to_string(index=False,
      formatters={"ann_Sharpe": "{:.2f}".format, "SR_pval": "{:.4f}".format,
                  "PPT_bps": "{:.2f}".format, "ann_ret_%": "{:.2f}".format,
                  "hitRatio": "{:.3f}".format, "longRatio": "{:.3f}".format}))

# headline strategy: full portfolio vs market-excess target
best = evaluate(sig, fret_MR, 1.0)
print()
print(f"HEADLINE  VAR(1) 4y sliding window, hedged (fret_CLCL_MR, qr_1):")
print(f"  annualized Sharpe = {best['ann_sr']:.2f}   (p-value {best['pval']:.2e})")
print(f"  PPT = {best['ppt_bps']:.2f} bps/trade   hit ratio = {best['hit']:.3f}")

per_year = best["pnl"].groupby(best["pnl"].index.year).apply(
    lambda v: v.mean() / v.std(ddof=1) * np.sqrt(252))
print("\nper-year Sharpe (hedged, full portfolio):")
print(per_year.round(2).to_string())
