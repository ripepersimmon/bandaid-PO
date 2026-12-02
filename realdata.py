"""Slide-15 H1 test + GerberShrink GMV backtest on the public proxy panels from fetch_data.py.

Setup follows slide 16: 252-day window, monthly rebalance, 10 bps cost, c = 0.3, long-only GMV.
GerberShrink(X): Sigma = a_t Sigma_X + (1 - a_t) Sigma_LW, a_t = percentile of rho_t in its own
history (a = .5 for the first 6 rebalances), rho_t = median pairwise Pearson corr in the window.
Run:  uv run --with numpy,scipy,scikit-learn,cvxpy,pandas python -I realdata.py <data_dir> <market>
"""
import sys
import pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
from scipy import stats
import mgs_highcorr as m

WIN, TC, C = 252, 10e-4, 0.3
X_EST = ["GS", "MGS", "MGS-band"]


def bad_data(R):
    """Names with impossible returns (< -90% or > +200%) or a bad-tick pair (two consecutive |r| > 40% that cancel)."""
    nxt = R.shift(-1)
    pair = (R.abs() > .4) & (nxt.abs() > .4) & (((1 + R) * (1 + nxt) - 1).abs() < .1)
    return (R.min() < -.9) | (R.max() > 2.0) | pair.any()


def load(path, lenient=False, max_abs=None, start=None, drop_bad=False, drop=(), max_zero=None):
    """Fixed universe: names priced over the whole sample (<2% missing); holidays -> 0 return.
    Names with a stale-price run of >= 20 zero-return days (trading halts) are dropped.
    lenient: a name only needs a price somewhere in the first and last 20 rows (multi-exchange
    calendars, long histories). max_abs: drop names with any |daily return| above it (also removes real
    events). drop_bad: drop names flagged by bad_data. drop: names to drop by hand. max_zero: drop names with a
    WIN-day window in which at least this share of returns is zero (.5 makes the MAD of every window positive)."""
    px = pd.read_csv(path, index_col=0, parse_dates=True).dropna(how="all").loc[start:]
    k, edge = (20, lambda a: a.notna().any()) if lenient else (5, lambda a: a.notna().all())
    ok = edge(px.iloc[:k]) & edge(px.iloc[-k:]) & (px.isna().mean() < (.03 if lenient else .02))
    R = px.loc[:, ok].ffill().pct_change().iloc[1:].fillna(0.0)
    z = R == 0
    stale = z.apply(lambda s: s.groupby((~s).cumsum()).sum().max()) >= 20
    R = R.loc[:, ~stale].drop(columns=[c for c in drop if c in R])
    if drop_bad:
        R = R.loc[:, ~bad_data(R)]
    if max_zero is not None:
        R = R.loc[:, (R == 0).rolling(WIN).mean().max() < max_zero]
    return R if max_abs is None else R.loc[:, R.abs().max() <= max_abs]


def estimate(R):
    """Per month-end: kappas, rho_t, alpha_t and GMV weights for every strategy."""
    idx, N = R.index, R.shape[1]
    ends = [idx.get_loc(d) for d in R.groupby(idx.to_period("M")).tail(1).index]
    ends = [e for e in ends if WIN - 1 <= e < len(R) - 1]
    iu = np.triu_indices(N, 1)
    rows, W, hist = [], {}, []
    nrep = dict.fromkeys(X_EST, 0)
    for k, e in enumerate(ends):
        X = R.values[e - WIN + 1:e + 1]
        S, rep = m.covs(X, C)
        for x in X_EST:
            nrep[x] += rep[x]
        rho = np.median(np.corrcoef(X.T)[iu])
        hist.append(rho)
        a = .5 if k < 6 else np.mean(np.array(hist) <= rho)
        rows.append([idx[e], rho, a, m.kappa(S["LW"])] + [m.kappa(S[x]) for x in X_EST])
        sig = {"LW": S["LW"], **{x: S[x] for x in X_EST},
               **{f"GSh[{x}]": a * S[x] + (1 - a) * S["LW"] for x in X_EST}}
        W[idx[e]] = {"EW": np.full(N, 1 / N), **{s: m.gmv(v) for s, v in sig.items()}}
    win = pd.DataFrame(rows, columns=["date", "rho", "alpha", "kLW"] + [f"k{x}" for x in X_EST]).set_index("date")
    return win, W, nrep


def backtest(R, W):
    """Daily drifting weights; cost = TC x one-way turnover at each rebalance (initial build excluded)."""
    dates, Rv = list(W), R.values
    res = {}
    for s in W[dates[0]]:
        ret, tos, w_drift = [], [], None
        for i, d in enumerate(dates):
            w = np.clip(W[d][s], 0, None)
            w = w / w.sum()
            to = 0.0 if w_drift is None else np.abs(w - w_drift).sum()
            tos.append(to)
            stop = R.index.get_loc(dates[i + 1]) + 1 if i + 1 < len(dates) else len(R)
            for t in range(R.index.get_loc(d) + 1, stop):
                rp = w @ Rv[t]
                ret.append(rp - (TC * to if t == R.index.get_loc(d) + 1 else 0.0))
                w = w * (1 + Rv[t]) / (1 + rp)
            w_drift = w
        r = np.array(ret)
        nav = np.cumprod(1 + r)
        res[s] = {"AnnRet%": 100 * 252 * r.mean(), "AnnVol%": 100 * np.sqrt(252) * r.std(ddof=1),
                  "Sharpe": np.sqrt(252) * r.mean() / r.std(ddof=1),
                  "MDD%": 100 * (nav / np.maximum.accumulate(nav) - 1).min(), "Turnover": np.mean(tos[1:])}
    return pd.DataFrame(res).T


if __name__ == "__main__":
    data, mkt = pathlib.Path(sys.argv[1]), sys.argv[2]           # e.g. SP500, or SP500_n100 (random subset)
    base, _, n = mkt.partition("_n")
    R = load(data / f"{base}_close.csv")
    if n:
        R = R.sample(n=int(n), axis=1, random_state=0)
    print(f"{mkt}: N={R.shape[1]}, days={len(R)}, {R.index[0].date()}..{R.index[-1].date()}, "
          f"max|r|={np.abs(R.values).max():.2f}")
    win, W, nrep = estimate(R)
    print(f"windows={len(win)}, PSD repairs={nrep}, rho_t {win.rho.min():.2f}-{win.rho.max():.2f}")
    print("H1: corr(kLW - kX, rho_t)")
    for x in X_EST:
        gap = win.kLW - win[f"k{x}"]
        p, s = stats.pearsonr(gap, win.rho), stats.spearmanr(gap, win.rho)
        print(f"  {x:8s} Pearson {p[0]:+.4f} (p={p[1]:.1e})  Spearman {s[0]:+.4f} (p={s[1]:.1e})  "
              f"mean kX/kLW={np.mean(win[f'k{x}'] / win.kLW):.2f}")
    bt = backtest(R, W)
    print(bt.round(3).to_string())
    out = HERE / "out"
    win.to_csv(out / f"real_{mkt}_windows.csv")
    bt.to_csv(out / f"real_{mkt}_backtest.csv")
