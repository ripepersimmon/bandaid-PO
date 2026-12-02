"""Out-of-sample risk of minimum-variance portfolios by co-movement estimator and correlation regime.

build   : at each month-end, estimate every correlation-type matrix on the trailing 252 days, form the
          portfolios, and record next-month realized variance plus regime variables (one panel per universe).
sim     : the same panel for a simulated one-factor market with volatility bursts (or a smooth cycle).
neff    : volatility bursts with a constant correlation matrix; checks the random-matrix formula q_eff.
kish    : day concentration of Pearson and of the MGS weights in real windows.
summary : loss differentials 100 log(RV_bench/RV_X) by correlation regime, per panel and pooled.
mech    : regime tables and regressions on correlation percentile, n_eff and the realized correlation change.
events  : event study around pre-specified market shocks (EVENTS), d binned by months from shock to window end.
burst   : MGS vs Ledoit-Wolf by ex-ante window type (aged burst / ongoing burst / none) and switching rules vs 50/50.
analyze : the long per-panel version of summary.   figure : out/Figure_1.pdf ... Figure_3.pdf.   check : self-checks.

Reproduce (PY = uv run --with numpy,scipy,scikit-learn,cvxpy,pandas,matplotlib python -I):
  PY fetch_data.py data MA10 SEC9 CTRY20 ESTX50L KOSPI200L SP500L      (needs yfinance etc., see its header)
  uv run --with pandas,requests python -I fetch_ff.py data             (Fama-French portfolios, section 5.7)
  bash run_wave.sh 8 < panels.txt ; bash run_wave.sh 8 < sims.txt ; bash adv_report.sh ; PY adv.py figure x
"""
import os
import sys
import shutil
import pathlib
import subprocess
import tempfile
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import ndtr
from sklearn.covariance import LedoitWolf
import mgs_highcorr as m
from realdata import load

WIN, C = 252, 0.3
OUT = HERE / "out"


# ------------------------------------------------------------------ estimators
def cov2corr(S):
    d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


def lw_cc(X):
    """Ledoit-Wolf (2004, 'Honey') shrinkage toward the constant-correlation target. Returns (cov, delta)."""
    T, N = X.shape
    x = X - X.mean(0)
    S = x.T @ x / T
    var = np.diag(S)
    sd = np.sqrt(var)
    rbar = (cov2corr(S).sum() - N) / (N * (N - 1))
    F = rbar * np.outer(sd, sd)
    np.fill_diagonal(F, var)
    phi_mat = (x**2).T @ (x**2) / T - S**2
    theta = (x**3).T @ x / T - var[:, None] * S
    np.fill_diagonal(theta, 0.0)
    rho = np.trace(phi_mat) + rbar * (np.outer(1 / sd, sd) * theta).sum()
    gamma = ((S - F) ** 2).sum()
    delta = float(np.clip((phi_mat.sum() - rho) / gamma / T, 0, 1)) if gamma > 0 else 1.0
    return delta * F + (1 - delta) * S, delta


def kendall_corr(X):
    """sin(pi/2 tau): rank-based and consistent for the correlation of any elliptical copula."""
    i, j = np.triu_indices(len(X), 1)
    S = np.sign(X[i] - X[j]).astype(np.float32)
    K = np.sin(np.pi / 2 * (S.T @ S).astype(float) / len(i))
    np.fill_diagonal(K, 1.0)
    return K


_MAP = []
def _map():
    if not _MAP:
        g = np.r_[np.arange(0, .99, .01), np.arange(.99, .9991, .001)]
        _MAP.extend([np.r_[g, 1.0], np.r_[[m.pop_mgs(r) for r in g], 1.0]])
    return _MAP


def mgs_map(R):
    """MGS population map m(rho) (Gaussian copula) applied entrywise; odd in rho."""
    g, h = _map()
    return np.sign(R) * np.interp(np.abs(R), g, h)


def mgs_map_inv(M):
    g, h = _map()
    return np.sign(M) * np.interp(np.abs(M), h, g)


def corr_set(X, c=C):
    """Correlation-type matrices (unit diagonal, PSD-repaired). Returns (dict, sample std, info).

    HC Pearson | LWi linear shrinkage toward I | LWcc linear shrinkage toward constant correlation |
    GS3/GS5 Gerber c=.3/.5 | GS3m Gerber c=.3 with MAD thresholds | MGS | MGSb MGS + percentile band | Q quadrant on ranks (MGS gamma=0) |
    Ktau sin(pi/2 Kendall) | mP = m(Pearson): MGS map without the rank statistic |
    iMGS = m^-1(MGS): rank statistic without the map | HCdv Pearson on de-volatilized returns:
    each day divided by a one-day-ahead EWMA (lambda=.94) forecast of market-wide volatility, which
    equalizes day weights | HCw Pearson after clipping each asset's returns at 3 robust standard
    deviations (bounded cell weights).
    """
    sd = X.std(0, ddof=1)
    Rh = np.corrcoef(X.T)
    lw = LedoitWolf(assume_centered=True).fit((X - X.mean(0)) / sd)
    cc, dcc = lw_cc(X)
    mgs = m.mgs_corr(X)
    Z = (X - X.mean(0)) / sd
    Zr = (X - np.median(X, 0)) / (1.4826 * np.median(np.abs(X - np.median(X, 0)), 0))
    v = (Z**2).mean(1)                                           # market-wide squared move per day
    f = np.empty(len(v))
    f[0] = v.mean()
    for t in range(1, len(v)):
        f[t] = .94 * f[t - 1] + .06 * v[t - 1]
    out = {"HC": Rh, "LWi": cov2corr(lw.covariance_), "LWcc": cov2corr(cc),
           "GS3": m.gerber_corr(X, .3), "GS5": m.gerber_corr(X, .5), "GS3m": m.gerber_corr(X, .3, robust=True),
           "MGS": mgs, "MGSb": m.mgs_corr(X, band=ndtr(c) - .5), "Q": m.mgs_corr(X, gamma=0),
           "Ktau": kendall_corr(X), "mP": mgs_map(Rh), "iMGS": mgs_map_inv(mgs),
           "HCdv": np.corrcoef((Z / np.sqrt(f)[:, None]).T), "HCw": np.corrcoef(np.clip(Zr, -3, 3).T)}
    info = {"dLWi": lw.shrinkage_, "dLWcc": dcc, "neff": v.sum() ** 2 / (v**2).sum(),
            "neff_dv": (v / f).sum() ** 2 / ((v / f) ** 2).sum(),
            "top5": np.sort(v)[-len(v) // 20:].sum() / v.sum(), "age": len(v) - 1 - int(v.argmax())}
    iu = np.triu_indices(len(sd), 1)
    for k in out:
        lam = np.linalg.eigvalsh(out[k])
        info["lmin_" + k], info["lmax_" + k], info["cavg_" + k] = lam[0], lam[-1], out[k][iu].mean()
        out[k] = m.psd_repair(out[k])[0]
    return out, sd, info


def gmv_unc(S):
    x = np.linalg.solve(S, np.ones(len(S)))
    return x / x.sum()


def portfolios(Cs, sd, S_lw):
    """{(ptype, est): (weights, covariance used)}. gmv: long-only GMV of D C D. ugmv: unconstrained.
    cmv: long-only minimum variance in risk space (correlation only); weights y/sd are unnormalized,
    so w'r = y'(r/sd)."""
    P = {}
    for name, Cm in Cs.items():
        S = np.outer(sd, sd) * Cm
        P["gmv", name] = (m.gmv(S), S)
        P["ugmv", name] = (gmv_unc(S), S)
        P["cmv", name] = (m.gmv(Cm) / sd, S)
    P["gmv", "LWraw"] = (m.gmv(S_lw), S_lw)
    P["ugmv", "LWraw"] = (gmv_unc(S_lw), S_lw)
    return P


# ----------------------------------------------------------------------- build
def pit_returns(path, spells, drop=()):
    """Point-in-time panel (fetch_data.py SP500PIT): daily returns, NaN where a name has no price, with gaps of up to
    5 days inside a price history filled as zero returns; membership mask on the same grid (member on start_date <=
    day < end_date); number of members per day, priced or not. Returns (R, M, nmem)."""
    px = pd.read_csv(path, index_col=0, parse_dates=True).dropna(how="all")
    px = px.ffill(limit=5).where(px.bfill().notna()).drop(columns=[c for c in drop if c in px])
    R = px.pct_change(fill_method=None).iloc[1:]
    se = pd.read_csv(spells, parse_dates=["start_date", "end_date"])
    M = pd.DataFrame(False, R.index, sorted(set(se.ticker) | set(R.columns)))
    for s in se.itertuples():
        M.loc[(M.index >= s.start_date) & ~(M.index >= s.end_date), s.ticker] = True
    return R, M[R.columns], M.sum(axis=1)


def pit_pick(R, M, nmem, n, seed):
    """Universe re-drawn each month (as Jagannathan and Ma, 2003): at window end e, n names at random among the
    members on day e that are priced on every day of the window and of the holding month, with no run of 20 zero
    returns, at most 15% zero returns (Yahoo pads some pre-listing histories with flat prices: AMCR 2019, SW 2024;
    real members peak at 12%, in 2000) and no realdata.bad_data flag there. Requiring the holding month is a mild
    look-ahead: a member that stops trading during it is left out, as Yahoo has no delisting returns.
    -> pick(e, e1) for build()."""
    from realdata import bad_data
    rng = np.random.default_rng(seed)
    Rv, Mv = R.values, M.values
    def pick(e, e1):
        Y = Rv[e - WIN + 1:e1 + 1]
        run, top = np.zeros(Y.shape[1]), np.zeros(Y.shape[1])
        for z in Y == 0:
            run = (run + 1) * z
            top = np.maximum(top, run)
        ok = Mv[e] & ~np.isnan(Y).any(0) & (top < 20) & ((Y == 0).mean(0) <= .15) & ~bad_data(pd.DataFrame(Y)).values
        return np.sort(rng.choice(np.flatnonzero(ok), n, replace=False)), {"n_elig": int(ok.sum()), "n_mem": int(nmem.iloc[e])}
    return pick


def build(R, tag, c=C, pick=None):
    """pick(e, e1) -> (column indices, extra regime fields): a universe that changes each month (pit_pick);
    turnover is then not recorded."""
    idx, Rv = R.index, R.values
    ends = [idx.get_loc(d) for d in R.groupby(idx.to_period("M")).tail(1).index]
    ends = [e for e in ends if e >= WIN - 1]
    rows, reg, prev, daily = [], [], {}, []
    for e, e1 in zip(ends[:-1], ends[1:]):
        cols, extra = (slice(None), {}) if pick is None else pick(e, e1)
        X, nxt = Rv[e - WIN + 1:e + 1, cols], Rv[e + 1:e1 + 1, cols]
        N = X.shape[1]
        iu = np.triu_indices(N, 1)
        Cs, sd, info = corr_set(X, c)
        P = portfolios(Cs, sd, LedoitWolf().fit(X).covariance_)
        P["gmv", "EW"] = (np.full(N, 1 / N), np.cov(X.T))
        for (pt, name), (w, S) in P.items():
            wn = w / np.abs(w).sum()
            rp = nxt @ w
            rows.append((idx[e], pt, name, np.mean(rp**2), w @ S @ w, int((wn > 1e-4).sum()),
                         1 / (wn**2).sum(), np.abs(wn - prev[pt, name]).sum() if (pt, name) in prev and pick is None else np.nan))
            prev[pt, name] = wn
        daily.append(pd.DataFrame({name: nxt @ w for (pt, name), (w, _) in P.items() if pt == "gmv"},
                                  index=idx[e + 1:e1 + 1]))
        info.update(date=idx[e], N=N, rho_win=np.median(Cs["HC"][iu]), rho_avg=Cs["HC"][iu].mean(),
                    rho63=np.nanmean(np.corrcoef(X[-63:].T)[iu]),
                    rho_next=np.nanmean(np.corrcoef(nxt.T)[iu]) if len(nxt) >= 10 else np.nan,
                    kurt=np.median(stats.kurtosis(X, axis=0)),
                    ew_rv_win=np.mean(X.mean(1) ** 2), ew_rv_next=np.mean(nxt.mean(1) ** 2), **extra)
        reg.append(info)
        print(idx[e].date(), flush=True)
    pd.DataFrame(rows, columns=["date", "ptype", "est", "rv", "pred", "nhold", "neff_w", "to"]).to_csv(
        OUT / f"adv_{tag}_panel.csv", index=False)
    pd.DataFrame(reg).set_index("date").to_csv(OUT / f"adv_{tag}_regime.csv")
    pd.concat(daily).to_csv(OUT / f"adv_{tag}_daily.csv")
    print(f"done {tag}: N={N}, months={len(reg)}")


def build_blend(R, tag):
    """Covariance blends of MGS and LW: GMV of D (a C_MGS + (1-a) C_LW) D with a = 0.5 (CB50),
    a = clip(0.5 - delta/2, 0, 1) (CBd) and that a in burst windows only, 0.5 otherwise (CBdb); delta and window
    type from window_types (main spec). MGS and LWcc are rebuilt exactly as in build() as a check. The weight
    blends W50, Wd, Wdb hold a*w_MGS + (1-a)*w_LW with the same a. -> adv_{tag}_blend_daily.csv (holding-period
    daily returns) and adv_{tag}_blend_to.csv (monthly one-way turnover, as in build())."""
    idx, Rv = R.index, R.values
    ends = [idx.get_loc(d) for d in R.groupby(idx.to_period("M")).tail(1).index]
    ends = [e for e in ends if e >= WIN - 1]
    wt = window_types(_market_bd(tag, .94, 1.65, "trailing"), idx[ends])
    daily, turn, prev = [], [], {}
    for e, e1 in zip(ends[:-1], ends[1:]):
        if idx[e] not in wt.index:
            continue
        X, nxt = Rv[e - WIN + 1:e + 1], Rv[e + 1:e1 + 1]
        sd = X.std(0, ddof=1)
        Cm, Cl = m.psd_repair(m.mgs_corr(X))[0], m.psd_repair(cov2corr(lw_cc(X)[0]))[0]
        a = float(np.clip(.5 - wt.delta[idx[e]] / 2, 0, 1))
        ab = a if wt.type[idx[e]] != "none" else .5
        W = {k: m.gmv(np.outer(sd, sd) * (x * Cm + (1 - x) * Cl))
             for k, x in (("MGS", 1.0), ("LWcc", 0.0), ("CB50", .5), ("CBd", a), ("CBdb", ab))}
        W["HC"] = m.gmv(np.outer(sd, sd) * m.psd_repair(np.corrcoef(X.T))[0])
        W.update({k: x * W["MGS"] + (1 - x) * W["LWcc"] for k, x in (("W50", .5), ("Wd", a), ("Wdb", ab))})
        daily.append(pd.DataFrame({k: nxt @ w for k, w in W.items()}, index=idx[e + 1:e1 + 1]))
        turn.append({"date": idx[e], **{k: np.abs(w - prev[k]).sum() if k in prev else np.nan for k, w in W.items()}})
        prev = W
    pd.concat(daily).to_csv(OUT / f"adv_{tag}_blend_daily.csv")
    pd.DataFrame(turn).set_index("date").to_csv(OUT / f"adv_{tag}_blend_to.csv")
    print(f"done blend {tag}: months={len(daily)}")


def build_gsblend(R, tag):
    """Turnover of the rules that combine the long-only GMV portfolios of GS3 and a base estimator (LW or the sample
    covariance), and GerberShrink (Park and Kong 2026). Switches hold one portfolio at a time: GS3 after an aged-burst
    window (window_types, main spec), or when the GerberShrink correlation level is in the top third of its values to
    date. Blends hold a*w_GS3 + (1-a)*w_LW: a = .5, a = clip(.5 - delta/2), 'aged -> 1, else .5'.
    GerberShrink as published: rho_sp = median pairwise Spearman correlation of the window, alpha = its expanding
    percentile (share of rho_sp so far <= today's; .5 for the panel's first 6 months), GMV on the matrix blend
    alpha*Sigma_GS3 + (1-alpha)*Sigma_LW (shared sample volatilities, so the correlation matrices are blended).
    GS3, LWcc and HC are rebuilt exactly as in build() and checked against adv_{tag}_daily.csv; the rules' daily
    returns follow from those columns. -> adv_{tag}_gsblend_to.csv (monthly turnover, as in build(), and rho_sp) and
    adv_{tag}_gsblend_daily.csv (daily return of GerberShrink)."""
    idx, Rv = R.index, R.values
    ends = [idx.get_loc(d) for d in R.groupby(idx.to_period("M")).tail(1).index]
    ends = [e for e in ends if e >= WIN - 1]
    wt = window_types(_market_bd(tag, .94, 1.65, "trailing"), idx[ends])
    ref = pd.read_csv(OUT / f"adv_{tag}_daily.csv", index_col=0, parse_dates=True)
    turn, prev, err, rs, gsh = [], {}, 0.0, [], []
    iu = np.triu_indices(R.shape[1], 1)
    for e, e1 in zip(ends[:-1], ends[1:]):
        X, nxt = Rv[e - WIN + 1:e + 1], Rv[e + 1:e1 + 1]
        sd = X.std(0, ddof=1)
        CG, CL = m.psd_repair(m.gerber_corr(X, C))[0], m.psd_repair(cov2corr(lw_cc(X)[0]))[0]
        W = {"GS3": m.gmv(np.outer(sd, sd) * CG), "LWcc": m.gmv(np.outer(sd, sd) * CL),
             "HC": m.gmv(np.outer(sd, sd) * m.psd_repair(np.corrcoef(X.T))[0])}
        err = max(err, *(np.abs(nxt @ W[k] - ref[k].reindex(idx[e + 1:e1 + 1]).values).max() for k in W))
        S = np.corrcoef(stats.rankdata(X, axis=0).T)                   # Spearman correlation matrix of the window
        if not rs:
            assert np.allclose(S, stats.spearmanr(X).statistic), "Spearman matrix"
        rs.append(np.median(S[iu]))
        xs = np.mean(np.array(rs) <= rs[-1])                          # expanding percentile, ex ante
        al = .5 if len(rs) <= 6 else xs
        dl, ty = (wt.delta[idx[e]], wt.type[idx[e]]) if idx[e] in wt.index else (0.0, "none")
        A = {"50/50": .5, "delta blend": float(np.clip(.5 - dl / 2, 0, 1)), "aged->GS, else 50/50": 1.0 if ty == "aged" else .5,
             "aged->GS, else LW": 1.0 if ty == "aged" else 0.0,        # the plain switch: one estimator at a time
             "high rho->GS, else LW": float(xs > 2 / 3)}
        W.update({k: x * W["GS3"] + (1 - x) * W["LWcc"] for k, x in A.items()})
        W["aged->GS, else HC"] = W["GS3"] if ty == "aged" else W["HC"]   # the same switch from the sample covariance
        W["GerberShrink"] = m.gmv(np.outer(sd, sd) * (al * CG + (1 - al) * CL))
        gsh.append(pd.Series(nxt @ W["GerberShrink"], idx[e + 1:e1 + 1]))
        turn.append({"date": idx[e], "rho_sp": rs[-1],
                     **{k: np.abs(w - prev[k]).sum() if k in prev else np.nan for k, w in W.items()}})
        prev = W
    assert err < 1e-10, f"rebuilt GS3/LWcc returns differ from adv_{tag}_daily.csv by {err:.1e}"
    pd.DataFrame(turn).set_index("date").to_csv(OUT / f"adv_{tag}_gsblend_to.csv")
    pd.concat(gsh).rename("GerberShrink").to_csv(OUT / f"adv_{tag}_gsblend_daily.csv")
    print(f"done gsblend {tag}: months={len(turn)}, max |rebuilt - stored| = {err:.1e}")


def ewma_cov(X, lam):
    """Exponentially weighted covariance over the window, weights proportional to lam^(age in days), sum 1."""
    w = lam ** np.arange(len(X))[::-1]
    w /= w.sum()
    x = X - w @ X
    return (w[:, None] * x).T @ x


def qis(Z):
    """Quadratic-inverse shrinkage (Ledoit and Wolf 2022) of the covariance of demeaned T x N data, N < T - 1:
    sample eigenvectors, eigenvalues from the smoothed Stein shrinker, trace kept. Follows the authors' QIS.py."""
    n, N = len(Z) - 1, Z.shape[1]
    c = N / n
    assert c < 1, "qis: needs N < T - 1"
    lam, U = np.linalg.eigh(Z.T @ Z / n)
    x = 1 / lam
    h = c**.7 / N**.35                                           # their smoothing parameter for c < 1
    D = x[None, :] - x[:, None]                                  # 1/lambda_j - 1/lambda_i
    den = D**2 + (h * x[None, :]) ** 2
    th, Hth = (x[None, :] * D / den).mean(1), (h * x[None, :] ** 2 / den).mean(1)
    d = 1 / (x * ((1 - c) ** 2 + 2 * c * (1 - c) * th + c**2 * (th**2 + Hth**2)))
    return (U * (d * lam.sum() / d.sum())) @ U.T


RSCRIPT = os.environ.get("NLSHRINK_RSCRIPT", "Rscript")   # an Rscript whose R has the CRAN package nlshrink
_NLS_R = ("suppressMessages(library(nlshrink)); a <- commandArgs(TRUE); d <- as.integer(a[2:3]); "
          "X <- matrix(readBin(a[1], 'double', prod(d)), d[1], d[2], byrow = TRUE); "
          "invisible(capture.output(S <- nlshrink_cov(X))); writeBin(as.vector(S), a[4])")


def nls_quest(Z):
    """Nonlinear shrinkage (Ledoit and Wolf 2012, 2015) of the covariance of T x N data: population eigenvalues by
    numerically inverting the QuEST function, the estimator DCC-NL uses for its correlation target (Engle, Ledoit and
    Wolf 2019). Computed by nlshrink_cov of the CRAN package nlshrink (it centers and divides by T - 1) via Rscript."""
    with tempfile.TemporaryDirectory() as d:
        f, g = os.path.join(d, "x.bin"), os.path.join(d, "s.bin")
        np.ascontiguousarray(Z, "<f8").tofile(f)
        subprocess.run([RSCRIPT, "-e", _NLS_R, f, *map(str, Z.shape), g], check=True, capture_output=True)
        S = np.fromfile(g, "<f8").reshape(Z.shape[1], Z.shape[1])
    return (S + S.T) / 2


def _rec(x, a, b, x0):
    """y_1 = x0, y_t = (1 - a - b) x0 + a x_{t-1} + b y_{t-1} down the rows; the extra last row is y_{T+1}."""
    u = np.empty((len(x) + 1,) + x.shape[1:])
    u[0], u[1:] = x0, (1 - a - b) * x0 + a * x
    return lfilter([1.0], [1.0, -b], u, axis=0)


def _fit2(nll):
    """argmin of nll(a, b) over a, b >= 0, a + b <= .999, searched in persistence p = a + b and share k = a / p:
    a grid, then a bounded Nelder-Mead search from its best point. The grid is log-spaced in k because on 252 days
    the optimum often has a near .01, and reaches k = 1 and small p because some are pure ARCH (b = 0). A gradient
    search from a coarse start steps to p = 0, where the gradient is zero, and stops there (a quarter of the DCC
    fits did)."""
    f = lambda z: nll(z[0] * z[1], z[0] * (1 - z[1]))
    z0 = min(((p, k) for p in (.1, .2, .3, .6, .8, .9, .95, .98, .995) for k in np.geomspace(.005, 1, 8)), key=f)
    for _ in range(2):                                           # the restart moves a simplex that settled on an edge
        z0 = minimize(f, z0, method="Nelder-Mead", bounds=((0, .999), (0, 1)), options={"xatol": 1e-4, "fatol": 1e-4}).x
    return z0[0] * z0[1], z0[0] * (1 - z0[1])


def garch(r):
    """Variance-targeted GARCH(1,1) by Gaussian QML on a demeaned series. Returns (a, b, h_1 .. h_{T+1}); h_1 is the target."""
    r2 = r**2

    def nll(a, b):
        h = _rec(r2, a, b, r2.mean())[:-1]
        return np.sum(np.log(h) + r2 / h)
    a, b = _fit2(nll)
    return a, b, _rec(r2, a, b, r2.mean())


def dcc(S, Cbar):
    """DCC(1,1) with correlation targeting on de-volatilized returns S: Q_t = (1-a-b) Cbar + a s_{t-1}s_{t-1}' + b Q_{t-1},
    Q_1 = Cbar, with (a, b) from the composite likelihood of contiguous pairs (Pakel et al. 2021), as in DCC-NL
    (Engle, Ledoit and Wolf 2019). Returns (a, b, R_{T+1})."""
    T, N = S.shape
    s1, s2 = S[:, :-1], S[:, 1:]
    x, x0 = np.hstack([S**2, s1 * s2]), np.r_[np.diag(Cbar), np.diag(Cbar, 1)]   # the elements of ss' the pairs use

    def nll(a, b):
        q = _rec(x, a, b, x0)[:-1]
        rho = q[:, N:] / np.sqrt(q[:, :N - 1] * q[:, 1:N])
        return np.sum(np.log1p(-rho**2) + (s1**2 + s2**2 - 2 * rho * s1 * s2) / (1 - rho**2))
    a, b = _fit2(nll)
    w = b ** np.arange(T)[::-1]                                  # Q_{T+1} in closed form: weight b^(T-t) on day t
    Q = ((1 - a - b) * w.sum() + b**T) * Cbar + a * (S * w[:, None]).T @ S
    return a, b, cov2corr(Q)


def _avg(p, H=21):
    """Mean of p^k, k = 0..H-1: the weight on (one-step forecast - target) in the forecast averaged over H days."""
    return (1 - p**H) / (H * (1 - p))


def dcc_nl(X):
    """DCC-NL on a window X (T x N returns): GARCH(1,1) de-volatilization, QuEST nonlinear-shrinkage correlation target
    (nls_quest, as in Engle, Ledoit and Wolf 2019; until 2026-12-02 it was QIS), composite likelihood.
    Returns (correlation forecast averaged over the next 21 days, GARCH a, GARCH b, variance paths h (N, T+1)).
    Shared by build_comp and wrds_run.turnover."""
    x = X - X.mean(0)
    ga, gb, h = map(np.array, zip(*map(garch, x.T)))             # per asset: a, b and the variance path (N, T+1)
    S = x / np.sqrt(h[:, :-1].T)
    Cbar = cov2corr(nls_quest(S - S.mean(0)))
    qa, qb, Rf = dcc(S, Cbar)
    return Cbar + _avg(qa + qb) * (Rf - Cbar), ga, gb, h


def build_comp(R, tag, pick=None):
    """Competitors that also down-weight burst days (outside review, point 2), long-only GMV as in build():
    LWdv  Ledoit-Wolf (constant correlation) on the de-volatilized returns of HCdv, as D C D;
    EW97, EW99  EWMA correlation (lambda .97, the RiskMetrics monthly decay, and .99) as D C D;
    EWcov  the EWMA covariance itself (lambda .97, its own variances);
    NL  nonlinear (quadratic-inverse) shrinkage of the correlation matrix, as D C D;
    DCC  DCC-NL on the same 252-day window: GARCH(1,1) de-volatilization, QuEST correlation target, composite
         likelihood; the correlation forecast averaged over the next 21 days, as D C D with the sample volatilities;
    DCCcov  the same correlation with the GARCH variance forecasts averaged over the next 21 days (its own variances).
    LWcc is rebuilt and checked against adv_{tag}_daily.csv. -> adv_{tag}_comp_daily.csv, and adv_{tag}_comp_sig.csv
    with the mean off-diagonal correlation of the DCC forecast and of LWcc per window end (before PSD repair).
    pick(e, e1) -> (columns, extra): a universe that changes each month, as in build()."""
    idx, Rv = R.index, R.values
    ends = [idx.get_loc(d) for d in R.groupby(idx.to_period("M")).tail(1).index]
    ends = [e for e in ends if e >= WIN - 1]
    ref = pd.read_csv(OUT / f"adv_{tag}_daily.csv", index_col=0, parse_dates=True)
    daily, sig, err = [], [], 0.0
    for e, e1 in zip(ends[:-1], ends[1:]):
        cols = pick(e, e1)[0] if pick else slice(None)
        X, nxt = Rv[e - WIN + 1:e + 1, cols], Rv[e + 1:e1 + 1, cols]
        sd = X.std(0, ddof=1)
        Z = (X - X.mean(0)) / sd
        v = (Z**2).mean(1)                                       # the market-wide forecast of corr_set's HCdv
        f = np.empty(len(v))
        f[0] = v.mean()
        for t in range(1, len(v)):
            f[t] = .94 * f[t - 1] + .06 * v[t - 1]
        Cdcc, ga, gb, h = dcc_nl(X)
        Cs = {"LWcc": cov2corr(lw_cc(X)[0]), "LWdv": cov2corr(lw_cc(Z / np.sqrt(f)[:, None])[0]),
              "EW97": cov2corr(ewma_cov(X, .97)), "EW99": cov2corr(ewma_cov(X, .99)),
              "NL": cov2corr(qis(Z)), "DCC": Cdcc}
        W = {k: m.gmv(np.outer(sd, sd) * m.psd_repair(c)[0]) for k, c in Cs.items()}
        W["EWcov"] = m.gmv(ewma_cov(X, .97))
        sg = np.sqrt(h[:, 0] + _avg(ga + gb) * (h[:, -1] - h[:, 0]))
        W["DCCcov"] = m.gmv(np.outer(sg, sg) * m.psd_repair(Cs["DCC"])[0])
        err = max(err, np.abs(nxt @ W["LWcc"] - ref.LWcc.reindex(idx[e + 1:e1 + 1]).values).max())
        daily.append(pd.DataFrame({k: nxt @ w for k, w in W.items() if k != "LWcc"}, index=idx[e + 1:e1 + 1]))
        iu = np.triu_indices(len(sd), 1)
        sig.append({"date": idx[e], "cavg_DCC": Cs["DCC"][iu].mean(), "cavg_LWcc": Cs["LWcc"][iu].mean()})
    assert err < 1e-10, f"rebuilt LWcc returns differ from adv_{tag}_daily.csv by {err:.1e}"
    pd.concat(daily).to_csv(OUT / f"adv_{tag}_comp_daily.csv")
    pd.DataFrame(sig).set_index("date").to_csv(OUT / f"adv_{tag}_comp_sig.csv")
    print(f"done comp {tag}: months={len(daily)}, max |rebuilt - stored| = {err:.1e}")


# ------------------------------------------------------------------ simulation
def _sim_market(N, months, M, E, dist, slow, rho0, seed, dur):
    """Returns of sim()'s market and its true state path: (beta, sig, sf, burst state, m_t, e_t, R)."""
    rng = np.random.default_rng(seed)
    beta, sig = m.one_factor(N, rng)
    sf = m.sigma_f_for(rho0, beta, sig)
    T = WIN + 21 * months
    st = np.zeros(T, bool)
    if slow:
        mt, et = .7 * np.exp(1.07 * (1 + np.sin(2 * np.pi * np.arange(T) / (252 * 8)))), np.ones(T)
    else:
        for t in range(1, T):
            st[t] = rng.random() < (1 - 1 / dur if st[t - 1] else 1 / (12 * dur))
        mt, et = np.where(st, M**2, 1.0), np.where(st, E**2, 1.0)
    eps = rng.standard_normal((T, N)) if dist == "gauss" else rng.standard_t(4, (T, N)) / np.sqrt(2)
    R = np.outer(np.sqrt(mt) * sf * rng.standard_normal(T), beta) + np.sqrt(et)[:, None] * eps * sig
    return beta, sig, sf, st, mt, et, R


def sim(tag, N=50, months=600, M=4.0, E=1.0, dist="gauss", slow=False, rho0=0.2, seed=0, dur=25):
    """One-factor market, r_it = beta_i sqrt(m_t) eta_t + s_i sqrt(e_t) eps_it, written as a panel like build().

    Bursty market (default): two-state Markov chain, calm (m = e = 1) or burst (m = M^2, e = E^2). A burst
    lasts dur days on average and 1 day in 13 is a burst day: P(burst -> calm) = 1/dur and
    P(calm -> burst) = 1/(12 dur) per day (1/25 and 1/300 by default). slow=True instead moves m_t on a smooth
    8-year cycle (same range of window correlations, no bursts). The calm market volatility gives a median
    pairwise correlation of rho0. The loss of a portfolio is its true average variance over the next 21 days.
    Two noise-free references are added: PoolTrue (GMV of the true window-average covariance, what Pearson
    estimates) and TypTrue (true vols with sin of the window-average arcsin correlation, what a sign statistic
    estimates after the sine transform).
    """
    beta, sig, sf, st, mt, et, R = _sim_market(N, months, M, E, dist, slow, rho0, seed, dur)
    B, D2 = sf**2 * np.outer(beta, beta), sig**2
    cov = lambda a, b: a * B + np.diag(b * D2)                   # covariance for factor / idiosyncratic multipliers
    asin = [np.arcsin(np.clip(cov2corr(cov(*x)), -1, 1)) for x in ((1.0, 1.0), (M**2, E**2))]   # calm, burst
    iu = np.triu_indices(N, 1)
    dates = pd.date_range("2000-01-31", periods=months, freq="ME")
    rows, reg = [], []
    for k in range(months):
        e = WIN - 1 + 21 * k
        win, nx = slice(e - WIN + 1, e + 1), slice(e + 1, e + 22)
        S_next = cov(mt[nx].mean(), et[nx].mean())
        Cs, sd, info = corr_set(R[win])
        W = {name: m.gmv(np.outer(sd, sd) * Cm) for name, Cm in Cs.items()}
        S_pool = cov(mt[win].mean(), et[win].mean())
        if not slow:
            d, pb = np.sqrt(np.diag(S_pool)), st[win].mean()
            W["TypTrue"] = m.gmv(np.outer(d, d) * m.psd_repair(np.sin((1 - pb) * asin[0] + pb * asin[1]))[0])
        W.update(PoolTrue=m.gmv(S_pool), Oracle=m.gmv(S_next))
        rows += [(dates[k], "gmv", name, w @ S_next @ w) for name, w in W.items()]
        info.update(date=dates[k], N=N, rho_win=np.median(Cs["HC"][iu]), rho_avg=Cs["HC"][iu].mean(),
                    rho_next=cov2corr(S_next)[iu].mean(), burst_win=st[win].mean(), burst_next=st[nx].mean(),
                    kurt=np.median(stats.kurtosis(R[win], axis=0)))
        reg.append(info)
        if k % 50 == 0:
            print(k, flush=True)
    pd.DataFrame(rows, columns=["date", "ptype", "est", "rv"]).to_csv(OUT / f"adv_{tag}_panel.csv", index=False)
    pd.DataFrame(reg).set_index("date").to_csv(OUT / f"adv_{tag}_regime.csv")
    print(f"done {tag}: N={N}, months={months}")


def q_eff(q, w, p):
    """Effective aspect ratio of a time-weighted Gaussian sample covariance (weights w with probabilities p,
    mean weight 1): the unconstrained GMV built from it has out-of-sample variance 1/(1 - q_eff) times the
    optimum as N, T -> infinity with N/T = q. Solves E[1/(1 + q w m)] = 1 - q for m, then q_eff = E[theta^2]/q
    with theta = q w m/(1 + q w m). Equal weights give q_eff = q; in general q <= q_eff <= min(1, N/n_eff(Kish))."""
    w, p = np.asarray(w, float), np.asarray(p, float)
    from scipy.optimize import brentq
    mm = brentq(lambda x: (p / (1 + q * w * x)).sum() - (1 - q), 0, 1e9)
    th = q * w * mm / (1 + q * w * mm)
    return (p * th**2).sum() / q


def exp_neff(N=50, T=252, reps=100, pi=.1, Ms=(1, 2, 3, 4, 6), rho0=.3, seed=0):
    """Volatility bursts with a constant correlation matrix: r_t = sigma_t xi_t, sigma_t = M on a block of pi*T days.

    The measured correlation does not move with M, only the concentration of the window in a few days does.
    Reports GMV excess risk (true variance / optimum - 1, in %) by estimator, long-only and unconstrained,
    and the random-matrix prediction 1/(1 - q_eff) - 1 for the unconstrained sample-covariance portfolio."""
    rng = np.random.default_rng(seed)
    beta, sig = m.one_factor(N, rng)
    sf = m.sigma_f_for(rho0, beta, sig)
    Sig = sf**2 * np.outer(beta, beta) + np.diag(sig**2)
    L = np.linalg.cholesky(Sig)
    v_lo, v_un = (lambda w: w @ Sig @ w)(m.gmv(Sig)), (lambda w: w @ Sig @ w)(gmv_unc(Sig))
    names = ["HC", "LWcc", "HCdv", "HCw", "Ktau", "iMGS", "MGS", "MGSb", "GS3", "mP"]
    nb = int(round(pi * T))
    print(f"\n[exp_neff] N={N}, T={T}, burst share={pi}, reps={reps}, constant median correlation {rho0}")
    print(f"{'M':>3s} {'neff/T':>7s} {'RMT':>7s} | " + " ".join(f"{n:>7s}" for n in names) + "   (long-only above, unconstrained below)")
    rows = []
    for M in Ms:
        a = 1 / (1 - pi + pi * M**2)
        pred = 100 * (1 / (1 - q_eff(N / T, [a, a * M**2], [1 - pi, pi])) - 1)
        lo, un = {n: [] for n in names}, {n: [] for n in names}
        for _ in range(reps):
            sg = np.ones(T)
            b0 = rng.integers(0, T - nb + 1)
            sg[b0:b0 + nb] = M
            Cs, sd, _ = corr_set(sg[:, None] * (rng.standard_normal((T, N)) @ L.T))
            for n in names:
                S = np.outer(sd, sd) * Cs[n]
                w, u = m.gmv(S), gmv_unc(S)
                lo[n].append(w @ Sig @ w / v_lo - 1)
                un[n].append(u @ Sig @ u / v_un - 1)
        ne = (1 - pi + pi * M**2) ** 2 / (1 - pi + pi * M**4)
        print(f"{M:3.0f} {ne:7.3f} {'':7s} | " + " ".join(f"{100*np.mean(lo[n]):7.2f}" for n in names))
        print(f"{'':3s} {'':7s} {pred:7.1f} | " + " ".join(f"{100*np.mean(un[n]):7.1f}" for n in names))
        rows.append([M, ne, pred] + [100 * np.mean(lo[n]) for n in names] + [100 * np.mean(un[n]) for n in names])
    np.savetxt(OUT / "exp_neff.csv", np.array(rows), delimiter=",", comments="",
               header="M,neff_over_T,rmt_pred," + ",".join("lo_" + n for n in names) + "," + ",".join("un_" + n for n in names))


# --------------------------------------------------------------------- analyze
def nw(y, x=None, L=3):
    """OLS of y on [1, x] (on 1 alone if x is None) with Newey-West t-statistics."""
    Z = np.ones((len(y), 1)) if x is None else np.c_[np.ones(len(x)), x]
    b = np.linalg.lstsq(Z, y, rcond=None)[0]
    Zu = Z * (y - Z @ b)[:, None]
    S = Zu.T @ Zu
    for l in range(1, L + 1):
        G = Zu[l:].T @ Zu[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    Zi = np.linalg.inv(Z.T @ Z)
    return b, b / np.sqrt(np.diag(Zi @ S @ Zi))


def analyze(tag, pt="gmv", benches=("HC", "LWcc", "GS3"),
            ests=("LWi", "LWcc", "LWraw", "GS3", "GS5", "MGS", "MGSb", "Q", "Ktau", "mP", "iMGS")):
    p = pd.read_csv(OUT / f"adv_{tag}_panel.csv", parse_dates=["date"])
    g = pd.read_csv(OUT / f"adv_{tag}_regime.csv", parse_dates=["date"], index_col="date")
    rv = p[p.ptype == pt].pivot(index="date", columns="est", values="rv")
    ests = [e for e in ests if e in rv]
    print(f"\n=== {tag} | {pt} | months={len(rv)} | rho_win {g.rho_win.min():.2f}-{g.rho_win.max():.2f} "
          f"| corr(rho_win, neff)={stats.spearmanr(g.rho_win, g.neff)[0]:+.2f} "
          f"corr(rho_win, kurt)={stats.spearmanr(g.rho_win, g["kurt"])[0]:+.2f}")
    print("annualized vol %: " + "  ".join(f"{e} {100*np.sqrt(252*rv[e].mean()):.2f}" for e in rv))
    terc = pd.qcut(g.rho_win, 3, labels=["lo", "mid", "hi"])
    pct = g.rho_win.rank().values / len(g)
    ok = g.rho_next.notna().values
    pct_next = g.rho_next[ok].rank().values / ok.sum()
    for b in benches:
        print(f"-- d = log(RV_{b} / RV_X) in %; positive = X has lower risk.  slope = d per unit of rho percentile")
        print(f"{'X':6s} {'mean':>7s} {'t':>6s} | {'lo':>7s} {'mid':>7s} {'hi':>7s} | {'slope(ex-ante)':>15s} {'t':>6s} | {'slope(ex-post)':>15s} {'t':>6s}")
        for e in ests:
            if e == b:
                continue
            d = 100 * np.log(rv[b] / rv[e])
            mu, tm = d.mean(), d.mean() / (d.std() / np.sqrt(len(d)))
            (_, s1), (_, t1) = nw(d.values, pct)
            (_, s2), (_, t2) = nw(d.values[ok], pct_next)
            tm_ = d.groupby(terc, observed=True).mean()
            print(f"{e:6s} {mu:7.2f} {tm:6.2f} | {tm_['lo']:7.2f} {tm_['mid']:7.2f} {tm_['hi']:7.2f} | {s1:15.2f} {t1:6.2f} | {s2:15.2f} {t2:6.2f}")


SPAN = slice(None)                                              # date range used by summary / mech


def _load(tag, pt):
    p = pd.read_csv(OUT / f"adv_{tag}_panel.csv", parse_dates=["date"])
    g = pd.read_csv(OUT / f"adv_{tag}_regime.csv", parse_dates=["date"], index_col="date")
    rv = p[p.ptype == pt].pivot(index="date", columns="est", values="rv")
    rv.index, g.index = rv.index.to_period("M"), g.index.to_period("M")     # panels align by calendar month
    return rv.loc[SPAN], g.loc[SPAN]


def summary(tags, pt="gmv", bench="HC", ests=("MGS", "MGSb", "GS3", "iMGS", "Ktau", "mP", "LWcc"), z="rho_win"):
    """One line per panel: mean d, top-tercile d and slope of d = 100 log(RV_bench/RV_X) on the percentile of z.
    Last line pools the panels that share dates by averaging d and z-percentiles across them."""
    print(f"\n### {pt}: d = 100*log(RV_{bench}/RV_X); regime = percentile of {z}; cells: mean (t) | hi-tercile (t) | slope (NW t)")
    print(f"{'panel':14s} {'N/A':>4s} " + " ".join(f"{e:>36s}" for e in ests))
    pool = {e: [] for e in ests}
    for tag in tags:
        rv, g = _load(tag, pt)
        zz = g[z].rank() / len(g)
        hi = (zz > 2 / 3).values
        cells = []
        for e in ests:
            d = 100 * np.log(rv[bench] / rv[e])
            pool[e].append(d)
            t = lambda x: x.mean() / (x.std() / np.sqrt(len(x)))
            (_, b), (_, tb) = nw(d.values, zz.values)
            cells.append(f"{d.mean():6.2f}({t(d):5.1f}) |{d[hi].mean():6.2f}({t(d[hi]):5.1f}) |{b:6.2f}({tb:5.1f})")
        print(f"{tag:14s} {len(g):4d} " + " ".join(f"{c:>36s}" for c in cells))
    if len(tags) > 1:
        zz = pd.concat([_load(t_, pt)[1][z].rank(pct=True) for t_ in tags], axis=1, sort=True).mean(axis=1)
        cells = []
        for e in ests:
            d = pd.concat(pool[e], axis=1, sort=True).mean(axis=1).dropna()
            x = zz.reindex(d.index).rank(pct=True)
            hi = (x > 2 / 3).values
            t = lambda v: v.mean() / (v.std() / np.sqrt(len(v)))
            (_, b), (_, tb) = nw(d.values, x.values)
            cells.append(f"{d.mean():6.2f}({t(d):5.1f}) |{d[hi].mean():6.2f}({t(d[hi]):5.1f}) |{b:6.2f}({tb:5.1f})")
        print(f"{'POOLED(avg)':14s} {len(d):4d} " + " ".join(f"{c:>36s}" for c in cells))


def mech(tags, pt="gmv", bench="HC", ests=("MGS", "iMGS", "Ktau", "HCdv", "HCw", "mP", "GS3")):
    """Mechanism tables, pooled over panels (d and regime variables are averaged across panels by date).

    (a) by rho_win tercile: how concentrated the window is in a few days (Kish n_eff/T, share of the top 5%
        of days) and the average correlation each estimator believes (mean off-diagonal entry),
        against the average pairwise correlation realized in the next month;
    (b) regressions of d = 100 log(RV_bench/RV_X) on percentiles of rho_win, n_eff and on the realized
        change in correlation.
    """
    G, D = [], {e: [] for e in ests}
    for tag in tags:
        rv, g = _load(tag, pt)
        g = g.assign(neffT=g.neff / WIN, neffT_dv=g.neff_dv / WIN, dnext=g.rho_next - g.rho_avg).rename(
            columns=lambda k: k.replace("cavg_", "c_"))
        G.append(g)
        for e in ests:
            D[e].append(100 * np.log(rv[bench] / rv[e]))
    g = pd.concat(G).groupby(level=0).mean()
    terc = pd.qcut(g.rho_win, 3, labels=["lo", "mid", "hi"])
    cols = ["rho_win", "neffT", "neffT_dv", "top5", "c_HC", "c_HCdv", "c_HCw", "c_Ktau", "c_iMGS", "c_mP", "c_MGS", "c_GS3", "rho_next"]
    print(f"\n### mechanism ({len(tags)} panels, {len(g)} months): means by rho_win tercile")
    print(g.groupby(terc, observed=True)[cols].mean().round(3).to_string())
    print(f"Spearman(rho_win, neff) = {stats.spearmanr(g.rho_win, g.neff)[0]:+.2f}   "
          f"slope of rho_next on rho_avg = {nw(g.rho_next.dropna().values, g.rho_avg[g.rho_next.notna()].values)[0][1]:.2f}")
    pr, pn = g.rho_win.rank(pct=True).values, g.neff.rank(pct=True).values
    ok = g.dnext.notna().values
    print(f"-- {pt}: d = 100 log(RV_{bench}/RV_X) regressed on [rho_win pct] | [rho_win pct, n_eff pct] | [rho_win pct, realized change in avg corr]; NW t in ()")
    for e in ests:
        d = pd.concat(D[e], axis=1, sort=True).mean(axis=1).reindex(g.index).values
        b1, t1 = nw(d, pr)
        b2, t2 = nw(d, np.c_[pr, pn])
        b3, t3 = nw(d[ok], np.c_[pr[ok], g.dnext.values[ok]])
        print(f"{e:5s} rho {b1[1]:6.2f}({t1[1]:5.1f}) | rho {b2[1]:6.2f}({t2[1]:5.1f}) neff {b2[2]:6.2f}({t2[2]:5.1f}) | "
              f"rho {b3[1]:6.2f}({t3[1]:5.1f}) dcorr {b3[2]:7.1f}({t3[2]:5.1f})")


def exp_kish(path, n=50, seed=0, step=6, **kw):
    """Day concentration in real windows: Kish n_eff/T and the largest single-day share, for Pearson
    (weights = market-wide squared move) and for the MGS vote weights (worst pair in each window)."""
    R = load(path, **kw).sample(n=n, axis=1, random_state=seed)
    idx, Rv = R.index, R.values
    ends = [idx.get_loc(d) for d in R.groupby(idx.to_period("M")).tail(1).index]
    rows = []
    for e in [e for e in ends if e >= WIN - 1][::step]:
        X = Rv[e - WIN + 1:e + 1]
        v = (((X - X.mean(0)) / X.std(0, ddof=1)) ** 2).mean(1)
        A = np.abs((stats.rankdata(X, axis=0) - 1) / (WIN - 1) - .5)
        k, sh = [], []
        for i in range(n):
            w = np.sqrt((1 + A[:, [i]]) * (1 + A)) / (1 + np.abs(A[:, [i]] - A))
            k.append((w.sum(0) ** 2 / (w**2).sum(0)).min())
            sh.append((w.max(0) / w.sum(0)).max())
        rows.append((np.median(np.corrcoef(X.T)[np.triu_indices(n, 1)]), v.sum() ** 2 / (v**2).sum() / WIN,
                     v.max() / v.sum(), min(k) / WIN, max(sh)))
    t = pd.DataFrame(rows, columns=["rho_win", "pearson_neff_T", "pearson_max_day", "mgs_neff_T_min", "mgs_max_day"])
    print(f"\n[exp_kish] {path}, n={n}, {len(t)} windows; means by rho_win tercile (MGS columns: worst pair in the window)")
    print(t.groupby(pd.qcut(t.rho_win, 3, labels=["lo", "mid", "hi"]), observed=True).mean().round(4).to_string())
    print(f"overall: min MGS n_eff/T = {t.mgs_neff_T_min.min():.4f} (bound 0.9129), max MGS day share x T = "
          f"{WIN * t.mgs_max_day.max():.3f} (bound 1.837), max Pearson day share = {t.pearson_max_day.max():.3f}")


def _terciles(tags, est, bench="HC", pt="gmv"):
    """Pooled mean of d = 100 log(RV_bench/RV_est) in each rho_win tercile, with standard errors."""
    d = pd.concat([100 * np.log(_load(t, pt)[0][bench] / _load(t, pt)[0][est]) for t in tags], axis=1, sort=True).mean(axis=1)
    z = pd.concat([_load(t, pt)[1].rho_win.rank(pct=True) for t in tags], axis=1, sort=True).mean(axis=1).reindex(d.index)
    g = d.groupby(pd.qcut(z, 3, labels=["lo", "mid", "hi"]), observed=True)
    return g.mean().values, (g.std() / np.sqrt(g.count())).values


EVENTS = {"1987-10": "Black Monday", "1989-10": "mini-crash", "1997-10": "Asian crisis", "1998-08": "LTCM/Russia",
          "2001-09": "9/11", "2008-09": "Lehman", "2010-05": "flash crash", "2011-08": "US downgrade",
          "2015-08": "China devaluation", "2018-02": "Volmageddon", "2020-03": "COVID", "2024-08": "yen carry unwind",
          "2025-04": "tariff shock"}                           # fixed before looking at results
BINS = [(-3, -1), (0, 2), (3, 5), (6, 8), (9, 11), (12, 14)]


def event_bins(tags, est="MGS", bench="HC", pt="gmv"):
    """Event study. Rows: shocks whose bins the panel covers in full. Columns: bins of k = window-end month minus
    shock month (k = 0..11: the 252-day window contains the shock). Values: mean d = 100 log(RV_bench/RV_est)."""
    d = pd.concat([100 * np.log(_load(t, pt)[0][bench] / _load(t, pt)[0][est]) for t in tags], axis=1, sort=True).mean(axis=1)
    rows = {}
    for mo, name in EVENTS.items():
        e = pd.Period(mo, "M")
        if all(e + k in d.index for k in range(BINS[0][0], BINS[-1][1] + 1)):
            rows[f"{mo} {name}"] = [d.loc[[e + k for k in range(a, b + 1)]].mean() for a, b in BINS]
    return pd.DataFrame(rows, index=[f"{a}..{b}" for a, b in BINS]).T


def _xpct(s):
    """Expanding percentile: the share of observations so far that are <= the current one (ex ante)."""
    return pd.Series([(s.iloc[:i + 1] <= s.iloc[i]).mean() for i in range(len(s))], s.index)


# Long-history preview, not in the report or the paper (fetch_data.py SP500X): today's S&P 500 members that Yahoo
# prices since 1962 or since 1980, i.e. 60- and 45-year survivors. One panel per market, as in SCAN.
PREVIEW = {"SP62": ("data/SP500X_close.csv", dict(lenient=True, drop_bad=True), "SP62e"),
           "SP80": ("data/SP500X_close.csv", dict(lenient=True, drop_bad=True, start="1980-01-01", max_zero=.5), "SP80e"),
           # survivorship-free CRSP portfolios from Ken French's library (portfolios, so outside the paper's scope)
           "FF25": ("data/FF25_close.csv", {}, "FF25"), "FF100": ("data/FF100_close.csv", {}, "FF100"),
           "IND49": ("data/IND49_close.csv", {}, "IND49")}


def _market_bd(tag, lam, thr, base, _cache={}):
    """burst_days of the market a panel belongs to (S&P subsets share the 330-name market)."""
    mks = {**MARKETS, **SCAN, **PREVIEW}
    mk = "SP" if tag.startswith("SPe") else next(k for k, v in mks.items() if v[2] == tag)
    if (mk, lam, thr, base) not in _cache:
        path, kw, _ = mks[mk]
        _cache[mk, lam, thr, base] = burst_days(load(path, **kw).mean(axis=1), lam, thr, base=base)
    return _cache[mk, lam, thr, base]


def burst_state(tags, est="MGS", bench="LWcc", thr=1.65, lam=.94, base="trailing"):
    """Window type (window_types on the market's burst days) and switching rules, both ex ante. A rule holds
    a*w_est + (1-a)*w_bench; weights are fixed within the month, so the blend's daily return is exact.
    d = 100 log(RV_bench/RV_x) per holding month whose window is classified.
    Returns (est vs bench by window type, pooled over panels; rules on the months common to all panels)."""
    D, K, L = [], [], []
    for t in tags:
        r = pd.read_csv(OUT / f"adv_{t}_daily.csv", index_col=0, parse_dates=True)
        g = pd.read_csv(OUT / f"adv_{t}_regime.csv", index_col=0, parse_dates=True)
        wt = window_types(_market_bd(t, lam, thr, base), g.index)
        g.index, wt.index = g.index.to_period("M") + 1, wt.index.to_period("M") + 1     # window end -> holding month
        typ, aged = wt.type, wt.type == "aged"
        a_d = (.5 - wt.delta / 2).clip(0, 1)                     # delta = -1 -> all MGS, 0 -> 50/50, >= 1 -> all LW
        rules = {est: 1.0, "50/50": .5, "rho top third": (_xpct(g.rho_win) > 2 / 3).reindex(typ.index),
                 "rho blend": _xpct(g.rho_win).reindex(typ.index),   # weight = expanding percentile of the window correlation
                 "burst": typ != "none", "aged burst": aged, "aged burst, else 50/50": aged.map({True: 1.0, False: .5}),
                 "delta blend": a_d, "delta blend in bursts": a_d.where(typ != "none", .5)}
        m = r.index.to_period("M")
        rb = (r[bench] ** 2).groupby(m).mean()
        D.append(pd.DataFrame({k: 100 * np.log(rb / ((a * r[est] + (1 - a) * r[bench]) ** 2).groupby(m).mean())
                               for k, a in ((k, pd.Series(v, typ.index, dtype=float).reindex(m).values)
                                            for k, v in rules.items())}).dropna())
        K.append((typ + " burst").replace("none burst", "no burst").reindex(D[-1].index))
        L.append((wt.delta < 0).reindex(D[-1].index, fill_value=False))
    d, k, lo = pd.concat([x[est] for x in D], axis=1), pd.concat(K, axis=1), pd.concat(L, axis=1).values
    cells = {}
    for c, sel in [(c, k.values == c) for c in ("aged burst", "ongoing burst", "no burst")] + \
                  [("no burst, delta < 0", (k.values == "no burst") & lo)]:   # low volatility without a burst
        y = d.where(sel).mean(axis=1).dropna()                  # months with that window type in some panel
        (mu,), (t_,) = nw(y.values)
        cells[c] = (mu, t_, len(y))
    idx = D[0].index
    for x in D[1:]:
        idx = idx.intersection(x.index)
    R = sum(x.loc[idx] for x in D) / len(D)
    rules = pd.DataFrame({"vs " + bench: R.mean(), "t": [nw(R[c].values)[1][0] for c in R],
                          "vs 50/50": R.sub(R["50/50"], axis=0).mean(),
                          "t ": [nw((R[c] - R["50/50"]).values)[1][0] for c in R]})
    return pd.DataFrame(cells, index=["mean", "t", "months"]).T, rules


def corr_signal(tags, thr=1.65, lam=.94, base="trailing"):
    """Does the ex-ante window type predict the direction of correlation? Next-month change in mean
    pairwise correlation, rho_next - rho_avg, by window type; averaged across panels by month; NW t (lag 3)."""
    D = []
    for t in tags:
        g = pd.read_csv(OUT / f"adv_{t}_regime.csv", index_col=0, parse_dates=True)
        wt = window_types(_market_bd(t, lam, thr, base), g.index)    # market-level: the same for every panel
        D.append((g.rho_next - g.rho_avg).reindex(wt.index))
    d = pd.concat(D, axis=1).mean(axis=1).dropna()
    typ = wt.type.reindex(d.index)
    rows = {k: [x[0] for x in nw(d[typ == k].values)] + [(d[typ == k] < 0).mean(), int((typ == k).sum())]
            for k in ("aged", "ongoing", "none")}
    return pd.DataFrame(rows, index=["mean", "t", "share falling", "months"]).T


def burst_episodes(tags, est="MGS", bench="LWcc", gap=21, thr=1.65, lam=.94, base="trailing"):
    """Burst-level inference. Burst days less than gap trading days apart form one episode. A burst-window month is
    assigned to the episode of the latest burst day in its window. Per episode: mean d = 100 log(RV_bench/RV_est) over
    its aged and its ongoing months (d averaged across panels by month). Returns the per-episode table."""
    D = []
    for t in tags:
        r = pd.read_csv(OUT / f"adv_{t}_daily.csv", index_col=0, parse_dates=True)
        m = r.index.to_period("M")
        D.append(100 * np.log((r[bench] ** 2).groupby(m).mean() / (r[est] ** 2).groupby(m).mean()))
    d = pd.concat(D, axis=1).mean(axis=1)
    x = episode_months(tags[0], gap, thr, lam, base)
    x["d"] = d.reindex(x.index)
    x = x.dropna()
    out = x.groupby(["episode", "type"]).d.agg(["mean", "size"]).unstack("type")
    return out


def episode_months(tag, gap=21, thr=1.65, lam=.94, base="trailing"):
    """Holding month -> (window type, episode) for every burst-window month of the panel's market; the episode is
    labelled by the month of its first burst day (see burst_episodes)."""
    bd = _market_bd(tag, lam, thr, base)
    pos = np.flatnonzero(bd.burst.values)
    ep = pd.Series(np.cumsum(np.r_[1, np.diff(pos) > gap]), bd.index[pos])  # episode id of each burst day
    first = ep.groupby(ep).apply(lambda s: s.index[0].strftime("%Y-%m"))
    g = pd.read_csv(OUT / f"adv_{tag}_regime.csv", index_col=0, parse_dates=True)
    rows = []
    for tau, typ in window_types(bd, g.index).type.items():
        if typ == "none":
            continue
        e = bd.index.get_loc(tau)
        last = ep[(ep.index > bd.index[e - WIN]) & (ep.index <= tau)].iloc[-1]
        rows.append((tau.to_period("M") + 1, typ, first[last]))
    return pd.DataFrame(rows, columns=["month", "type", "episode"]).set_index("month")


MARKETS = {                                                      # one market-volatility series per market
    "SP": ("data/SP500L_close.csv", dict(lenient=True, drop_bad=True, drop=["DHR", "JCI"]), "SPe_n100s0"),
    "ESTX": ("data/ESTX50L_close.csv", dict(lenient=True, drop_bad=True, start="2001-07-01"), "ESTX50Le")}
# Market scan (fetch_data.py SCAN, today's constituents): start = the earliest of 2001-07 / 2004-01 / 2007-01 at which
# at least 15 names pass load() with max_zero=.5; never set from outcomes. AEX, PSI 20, TA-35 and OBX never reach 15
# names; PSEi has no Yahoo data.
SCAN = {k: (f"data/{k}_close.csv", dict(lenient=True, drop_bad=True, start=s, max_zero=.5), k + "e") for k, s in (
    ("N225L", "2001-07-01"), ("FTSE100L", "2001-07-01"), ("DAX40L", "2001-07-01"), ("CAC40L", "2001-07-01"),
    ("SMIL", "2007-01-01"), ("IBEX35L", "2004-01-01"), ("FTSEMIBL", "2001-07-01"), ("OMXS30L", "2001-07-01"),
    ("OMXH25L", "2004-01-01"), ("OMXC25L", "2004-01-01"), ("BEL20L", "2007-01-01"),
    ("TSX60L", "2001-07-01"), ("HSIL", "2001-07-01"), ("ASX200L", "2001-07-01"), ("NIFTY50L", "2004-01-01"),
    ("STIL", "2001-07-01"), ("CSI300L", "2004-01-01"), ("SET50L", "2001-07-01"), ("KLCIL", "2001-07-01"),
    ("NZX50L", "2004-01-01"))}


def burst_days(r, lam=.94, thr=1.65, burn=756, base="expanding"):
    """Burst days of a daily market return series r (Bloom, 2009, made one-sided). h_t is the RiskMetrics EWMA
    variance from returns through t-1; z_t standardizes log vol through t-1 (Bloom: 1.65 sd above the
    HP-detrended mean, two-sided); a burst day has z_t > thr. base: "expanding" measures log vol against its
    mean so far; "trailing" against its mean over the previous 252 days, with the sd of that deviation so far.
    hn_t = h_{t+1}, the forecast for the next day made at the close of t."""
    x = np.asarray(r, float) ** 2
    h = np.empty(len(x) + 1)
    h[0] = x[:21].mean()                                          # inside the burn-in
    for t in range(len(x)):
        h[t + 1] = lam * h[t] + (1 - lam) * x[t]
    lv = pd.Series(.5 * np.log(h[:-1]), r.index)
    dev = lv - (lv.expanding().mean() if base == "expanding" else lv.rolling(WIN).mean()).shift(1)
    z = dev / (lv.expanding().std() if base == "expanding" else dev.expanding().std()).shift(1)
    z.iloc[:burn] = np.nan
    return pd.DataFrame({"h": h[:-1], "hn": h[1:], "z": z, "burst": z > thr}, r.index)


def window_types(bd, ends, T=WIN):
    """Type of the T-day window ending at each date in ends. none: no burst day. Otherwise delta = (next-day
    variance forecast) / (window-average variance) - 1, the Forbes-Rigobon variance ratio between the holding
    period and the window: aged if delta < 0 (window more volatile than now), ongoing if delta >= 0.
    nsig = n_sigma / T, the Kish effective sample of the variance path h over the window."""
    rows = []
    for d in ends:
        e = bd.index.get_loc(d)
        w = bd.iloc[e - T + 1:e + 1]
        if e < T - 1 or w.z.isna().any():
            continue
        delta = bd.hn.iloc[e] / w.h.mean() - 1
        typ = "none" if not w.burst.any() else ("aged" if delta < 0 else "ongoing")
        rows.append((d, typ, delta, w.h.sum() ** 2 / (w.h ** 2).sum() / T, w.z.max()))
    return pd.DataFrame(rows, columns=["date", "type", "delta", "nsig", "zmax"]).set_index("date")


def burst_check(thr=1.65, lam=.94, base="expanding"):
    """Validation of the burst definition that never reads portfolio outcomes: (1) detection of the
    pre-specified shocks, (2) window types and n_sigma, (3) agreement with the old rule, (4) accuracy in the
    simulated bursty markets against the true state path."""
    for mk, (path, kw, tag) in MARKETS.items():
        R = load(path, **kw)
        bd = burst_days(R.mean(axis=1), lam, thr, base=base)                 # equal-weighted market return
        g = pd.read_csv(OUT / f"adv_{tag}_regime.csv", index_col=0, parse_dates=True)
        wt = window_types(bd, g.index)
        print(f"\n=== {mk}: N={R.shape[1]}, burst days {bd.burst[bd.z.notna()].mean():.1%} of classified days")
        ev = []
        for mo, name in EVENTS.items():
            s = bd[bd.index.to_period("M") == mo]
            if s.z.notna().any():
                ev.append((mo, name, bool(s.burst.any()), round(s.z.max(), 2)))
        print(pd.DataFrame(ev, columns=["month", "event", "burst day", "max z"]).to_string(index=False))
        print(wt.groupby("type").agg(windows=("nsig", "size"), nsig=("nsig", "mean"), delta=("delta", "mean")).round(3).to_string())
        old_b, old_a = _xpct(1 / g.neff) > 2 / 3, g.age >= 63
        old = pd.Series(np.select([old_b & old_a, old_b], ["aged", "fresh"], "none"), g.index).iloc[36:]
        print(pd.crosstab(wt.type.reindex(old.index).rename("new"), old.rename("old")).to_string())
    print("\n=== simulated bursty markets (2 seeds x 600 months each): rows true type, columns detected type")
    for lab, E, dist in (("market vol only", 1.0, "gauss"), ("market + idio", 2.0, "gauss"), ("+ fat tails", 2.0, "t4")):
        acc, cm = [], 0
        for seed in (0, 1):
            beta, sig, sf, st, mt, et, R = _sim_market(50, 600, 4.0, E, dist, False, .2, seed, 25)
            idx = pd.bdate_range("2000-01-03", periods=len(st))
            bd = burst_days(pd.Series(R.mean(axis=1), idx), lam, thr, base=base)
            ends = idx[[WIN - 1 + 21 * k for k in range(600)]]
            wt = window_types(bd, ends)
            e = idx.get_indexer(wt.index)
            true = np.where([not st[i - WIN + 1:i + 1].any() for i in e], "none", np.where(st[e + 1], "ongoing", "aged"))
            cm = cm + pd.crosstab(pd.Series(true, name="true"), wt.type.values.astype(str))
            v = mt * sf**2 * beta.mean()**2 + et * (sig**2).mean() / 50  # true variance of the market return
            ns = [v[i - WIN + 1:i + 1].sum()**2 / (v[i - WIN + 1:i + 1]**2).sum() / WIN for i in e]
            ok = bd.z.notna().values
            det, tru = bd.burst.values[ok], st[ok]
            acc.append((tru[det].mean(), det[tru].mean(), np.corrcoef(ns, wt.nsig)[0, 1]))
        p, rc, c = np.mean(acc, axis=0)
        print(f"[{lab}] burst days: precision {p:.2f}, recall {rc:.2f}; corr(true n_sigma, estimated) {c:.2f}")
        print(cm.to_string())


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    col = {"HC": "#8a8984", "LWcc": "#eda100", "MGS": "#eb6834", "Ktau": "#1baf7a", "GS3": "#2a78d6"}
    plt.rcParams.update({"font.size": 8,"axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted,
                         "ytick.color": muted, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": grid, "grid.linewidth": .6, "lines.linewidth": 2,
                         "pdf.fonttype": 42})
    # FRL: one figure per file, vector format. Figure 1 = Experiment 1, Figure 2 = correlation terciles.
    (fig1, ax1), (fig2, ax2) = (plt.subplots(1, 2, figsize=(7.5, 3.1)) for _ in range(2))  # 7.5 in = Elsevier full width
    ax = [ax1, ax2]
    e = pd.read_csv(OUT / "exp_neff.csv")
    lab = {"HC": "Sample (HC)", "LWcc": "Ledoit-Wolf", "MGS": "MGS", "Ktau": "Kendall", "GS3": "GS c=0.3"}
    a = ax[0][0]
    for k in ("HC", "LWcc", "GS3", "Ktau", "MGS"):
        a.plot(e.neff_over_T, e["lo_" + k], color=col[k], marker="o", ms=4, label=lab[k])
    a.invert_xaxis()
    a.set(xlabel=r"Pearson effective sample $n_{\rm eff}/T$  (bursts stronger $\rightarrow$)", ylabel="excess variance vs oracle (%)",
          title="(a) Volatility bursts, constant correlation: long-only GMV")
    a.legend(frameon=False)
    a = ax[0][1]
    a.plot(e.neff_over_T, e.rmt_pred, color=ink, ls="--", lw=1.2, label=r"theory $1/(1-q_{\rm eff})-1$")
    a.plot(e.neff_over_T, e.un_HC, color=col["HC"], marker="o", ms=5, ls="", label="Sample (HC), simulated")
    a.plot(e.neff_over_T, e.un_MGS, color=col["MGS"], marker="o", ms=4, label="MGS, simulated")
    a.invert_xaxis()
    a.set(xlabel=r"$n_{\rm eff}/T$", ylabel="excess variance vs oracle (%)", title="(b) Same experiment: unconstrained GMV")
    a.legend(frameon=False)
    x = np.arange(3)
    sims = [("simSlow", "smooth cycle, no bursts", "#8a8984"), ("simE1", "bursts: market vol", "#2a78d6"),
            ("simE2", "bursts: market + idiosyncratic", "#1baf7a"), ("simE2t", "bursts + fat tails", "#eb6834")]
    a = ax[1][0]
    for g, name, c in sims:
        mu, se = _terciles([g + "_s0", g + "_s1"], "MGS")
        a.errorbar(x, mu, yerr=1.96 * se, color=c, marker="o", ms=4, capsize=2, label=name)
    real = [([f"SPe_n100s{i}" for i in range(5)], "S&P 500, 100 stocks", "#eb6834"),
            ([f"SPe_n50s{i}" for i in range(10)], "S&P 500, 50 stocks", "#eda100"),
            (["ESTX50Le"], "EuroStoxx 50", "#2a78d6")]
    b = ax[1][1]
    for tags, name, c in real:
        mu, se = _terciles(tags, "MGS")
        b.errorbar(x, mu, yerr=1.96 * se, color=c, marker="o", ms=4, capsize=2, label=name)
    for a, t in ((ax[1][0], "(a) Simulated markets"), (b, "(b) Real data, 2000-2026")):
        a.axhline(0, color=muted, lw=.8)
        a.set_xticks(x, ["low", "middle", "high"])
        a.set(xlabel=r"tercile of trailing-window correlation $\rho_t$",
              ylabel=r"$100\,\log(RV_{\rm HC}/RV_{\rm MGS})$  (>0: MGS lower risk)", title=t)
        a.legend(frameon=False, fontsize=8)
    # Figure 3 = event study on the individual-stock universes (ETF and Fama-French panels are out of scope).
    fig3, a = plt.subplots(figsize=(5.5, 3.1))
    xb = np.arange(len(BINS))
    series = [([f"SPe_n100s{i}" for i in range(5)], "S&P 500, 100 stocks", "#eb6834", "o"),
              (["ESTX50Le"], "EuroStoxx 50", "#2a78d6", "s")]
    a.axvspan(.5, 4.5, color=grid, alpha=.6, lw=0)
    a.axhline(0, color=muted, lw=.8)
    for j, (tags, name, c, mk) in enumerate(series):
        E = event_bins(tags)
        a.errorbar(xb + (j - .5) * .12, E.mean(), yerr=1.96 * E.std() / np.sqrt(len(E)), color=c, marker=mk, ms=4,
                   capsize=2, label=f"{name} ({len(E)})")
    a.set_xticks(xb, [f"{lo}..{hi}" for lo, hi in BINS])
    a.set(xlabel="months from shock month to window end",
          ylabel=r"$100\,\log(RV_{\rm HC}/RV_{\rm MGS})$  (>0: MGS lower risk)")
    a.legend(frameon=False, fontsize=7, loc="lower right")
    for i, f in enumerate((fig1, fig2, fig3), 1):
        f.tight_layout()
        f.savefig(OUT / f"Figure_{i}.pdf")


def burst_mix(r0, mult, pi, c=.3):
    """Population beliefs in the one-factor burst mixture of NOTE 5.13. Calm days have correlation r0; on a share pi of
    the window's days the factor variance is mult times larger. Returns the burst-day correlation r1, the pooled
    Pearson rP (the T -> inf limit of HC and of LW) and the GS(c) limit g, whose thresholds use the pooled sd."""
    v1 = 1 + (mult - 1) * r0                                    # burst-day variance, calm = 1
    vb = 1 - pi + pi * v1                                       # pooled variance

    def parts(r, t):                                            # GS numerator and denominator on one day type
        uu, ud = m._Phi2(-t, -t, r), m._Phi2(-t, -t, -r)
        nn = m._Phi2(t, t, r) - m._Phi2(t, -t, r) - m._Phi2(-t, t, r) + uu
        return np.array([2 * (uu - ud), 1 - nn])
    num, den = (1 - pi) * parts(r0, c * np.sqrt(vb)) + pi * parts(r0 * mult / v1, c * np.sqrt(vb / v1))
    return r0 * mult / v1, r0 * (1 + pi * (mult - 1)) / vb, num / den


def mix_table(N=30, T=100_000, seed=0):
    """NOTE 5.13 table: d = 100 log(RV_LW / RV_X) of long-only GMV on population beliefs, N assets with sd 0.8..2.0.
    LW believes rP, GS believes burst_mix's g, MGS's belief is a T-day two-asset Monte Carlo of the same mixture.
    The holding period has correlation r0 (no burst: pi = 0; aged burst) or r1 (ongoing burst)."""
    s, rng = np.linspace(.8, 2., N), np.random.default_rng(seed)
    eq = lambda r: np.outer(s, s) * ((1 - r) * np.eye(N) + r)
    rv = lambda b, r: (w := m.gmv(eq(b))) @ eq(r) @ w
    d = lambda bX, bB, r: 100 * np.log(rv(bB, r) / rv(bX, r))
    rows = []
    for r0 in (.2, .3, .4):
        for mult in (2, 4, 9):
            for pi in (.05, .1, .25):
                r1, rP, g = burst_mix(r0, mult, pi)
                f = rng.standard_normal(T) * np.where(rng.random(T) < pi, np.sqrt(mult), 1.)
                q = m.mgs_corr(np.sqrt(r0) * f[:, None] + np.sqrt(1 - r0) * rng.standard_normal((T, 2)))[0, 1]
                hg, hm = m.pop_gs(r0, .3), m.pop_mgs(r0)
                rows.append(dict(r0=r0, mult=mult, pi=pi, r1=r1, rP=rP, GS=g, MGS=q,
                                 GS_none=d(hg, r0, r0), GS_aged=d(g, rP, r0), GS_ongoing=d(g, rP, r1),
                                 MGS_none=d(hm, r0, r0), MGS_aged=d(q, rP, r0), MGS_ongoing=d(q, rP, r1)))
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def self_check():
    """Small runnable checks of the pieces the tables rest on."""
    rng = np.random.default_rng(0)
    assert abs(q_eff(.2, [1.0], [1.0]) - .2) < 1e-9, "equal weights: q_eff = q"
    pi, M, N, T = .1, 4.0, 60, 300                              # random-matrix inflation vs Monte Carlo
    a = 1 / (1 - pi + pi * M**2)
    sg = np.where(np.arange(T) < pi * T, M, 1.0)[:, None]
    mc = []
    for _ in range(300):
        X = sg * rng.standard_normal((T, N))
        w = gmv_unc(X.T @ X / T)
        mc.append(N * (w @ w))
    mc = np.mean(mc)
    assert abs(mc - 1 / (1 - q_eff(N / T, [a, a * M**2], [1 - pi, pi]))) < .03, "Proposition 2(b)"
    X = rng.standard_t(3, (252, 8)) * np.where(np.arange(252) < 20, 6.0, 1.0)[:, None]
    A = np.abs((stats.rankdata(X, axis=0) - 1) / 251 - .5)       # Proposition 3 on a bursty, fat-tailed sample
    w = np.sqrt((1 + A[:, [0]]) * (1 + A)) / (1 + np.abs(A[:, [0]] - A))
    assert w.min() >= np.sqrt(2 / 3) - 1e-12 and w.max() <= 1.5 + 1e-12, "MGS weight bounds"
    assert (w.sum(0) ** 2 / (w**2).sum(0) / 252).min() >= .9129, "Kish bound"
    assert np.allclose(ewma_cov(X, 1.0), np.cov(X.T, ddof=0)), "EWMA with lambda = 1 is the sample covariance"
    S, d = lw_cc(X)                                              # constant-correlation shrinkage keeps variances
    assert 0 <= d <= 1 and np.allclose(np.diag(S), X.var(0))
    R = np.corrcoef(X.T)
    assert np.allclose(mgs_map_inv(mgs_map(R)), R, atol=1e-6), "map inverse"
    Cs, sd, info = corr_set(X)
    assert all(np.allclose(np.diag(C), 1) and np.linalg.eigvalsh(C)[0] > 0 for C in Cs.values()), "unit diagonal, PD"
    y = np.arange(50.0) + rng.standard_normal(50)                # Newey-West slope on a known line
    assert abs(nw(y, np.arange(50.0))[0][1] - 1) < .05
    assert abs(nw(2 + np.tile([1.0, -1.0], 10))[0][0] - 2) < 1e-12, "nw without x is the mean"
    Rp = pd.DataFrame(rng.standard_normal((300, 5)) / 100, pd.bdate_range("2000-01-03", periods=300), list("abcde"))
    Rp.iloc[280:, 1] = np.nan                                    # b stops trading in the holding month
    Rp.iloc[100:125, 4] = 0.0                                    # e has a stale run of 25 days
    Rp["f"] = np.where(np.arange(300) % 2, Rp.a, 0.0)            # f: half its days flat, runs of one
    Mp = pd.DataFrame(True, Rp.index, Rp.columns)
    Mp["c"] = False                                              # c is not a member
    cols, x = pit_pick(Rp, Mp, Mp.sum(axis=1), 2, 0)(260, 290)
    assert list(cols) == [0, 3] and x == {"n_elig": 2, "n_mem": 5}, "point-in-time eligibility"
    Xn = rng.standard_normal((252, 40))                          # QIS on identity covariance: trace kept, spectrum pulled in
    lq, ls = np.linalg.eigvalsh(qis(Xn - Xn.mean(0))), np.linalg.eigvalsh(np.cov(Xn.T))
    assert abs(lq.sum() - ls.sum()) < 1e-9 and lq[-1] - lq[0] < .25 * (ls[-1] - ls[0]), "QIS"
    if shutil.which(RSCRIPT):                                    # QuEST via R: spectrum pulled in, trace about kept,
        Xh = Xn * np.linspace(.5, 2, 40)                         # and the variances land on the right assets
        lnl, Sh = np.linalg.eigvalsh(nls_quest(Xn - Xn.mean(0))), nls_quest(Xh)
        assert abs(lnl.sum() / ls.sum() - 1) < .02 and lnl[-1] - lnl[0] < .25 * (ls[-1] - ls[0]), "QuEST spectrum"
        assert np.corrcoef(np.diag(Sh), Xh.var(0))[0, 1] > .95 and np.allclose(Sh, Sh.T), "QuEST orientation"
    else:
        print(f"QuEST check not run: no {RSCRIPT} (needed only to build DCC-NL, wrds_run.py comp)")
    y = _rec(Xn[:, 0], .1, .8, 2.0)
    assert y[0] == 2.0 and np.allclose(y[1:], .1 * 2.0 + .1 * Xn[:, 0] + .8 * y[:-1]), "_rec recursion"

    def sim_garch(T, w, a, b, g):
        r, h = np.empty(T), 1.0
        for t in range(T):
            r[t] = np.sqrt(h) * g.standard_normal()
            h = w + a * r[t] ** 2 + b * h
        return r

    def gl(a, b, r):                                             # GARCH likelihood and variance path by the explicit loop
        h, v = [np.mean(r**2)], 0.0
        for x in r:
            v += np.log(h[-1]) + x * x / h[-1]
            h.append((1 - a - b) * h[0] + a * x * x + b * h[-1])
        return v, h
    r = sim_garch(3000, .02, .08, .9, rng)
    ga, gb, hp = garch(r)
    assert abs(ga - .08) < .03 and abs(gb - .9) < .04 and np.allclose(hp, gl(ga, gb, r)[1]), "GARCH estimates and path"
    r = sim_garch(252, .05, .05, .9, np.random.default_rng(41))  # 252 days on which a gradient search stops at a = b = 0
    ga, gb, _ = garch(r)
    assert gl(ga, gb, r)[0] <= min(gl(p * k, p * (1 - k), r)[0] for p in (.3, .7, .9, .97, .99)
                                   for k in (.02, .05, .1, .3, 1.0)) + 1e-3, "GARCH fit on 252 days"
    Cb = cov2corr(.5 ** np.abs(np.subtract.outer(np.arange(12), np.arange(12))) + .3)   # not exchangeable

    def sim_dcc(T, a, b, g):
        Q, S = Cb.copy(), np.empty((T, 12))
        for t in range(T):
            S[t] = np.linalg.cholesky(cov2corr(Q)) @ g.standard_normal(12)
            Q = (1 - a - b) * Cb + a * np.outer(S[t], S[t]) + b * Q
        return S

    def cl(a, b, S):                                             # contiguous-pair likelihood and R_{T+1} by the matrix recursion
        Q, v = Cb.copy(), 0.0
        for s in S:
            c = np.diag(cov2corr(Q), 1)
            v += np.sum(np.log(1 - c * c) + (s[:-1] ** 2 + s[1:] ** 2 - 2 * c * s[:-1] * s[1:]) / (1 - c * c))
            Q = (1 - a - b) * Cb + a * np.outer(s, s) + b * Q
        return v, cov2corr(Q)
    S = sim_dcc(2000, .04, .93, rng)
    qa, qb, Rf = dcc(S, Cb)
    assert abs(qa - .04) < .015 and abs(qb - .93) < .03 and np.allclose(Rf, cl(qa, qb, S)[1]), "DCC estimates and forecast"
    S = sim_dcc(252, .02, .95, np.random.default_rng(1))         # 252 days on which a gradient search stops at a = b = 0
    qa, qb, _ = dcc(S, Cb)
    assert cl(qa, qb, S)[0] <= min(cl(p * k, p * (1 - k), S)[0] for p in (.5, .8, .95, .99)
                                   for k in (.01, .02, .05, .15)) + 1e-3, "DCC fit on 252 days"
    assert np.isclose(_avg(.9, 3), (1 + .9 + .81) / 3)
    # single crossing: between two equicorrelation beliefs the long-only GMV built on the lower one has the lower
    # realized variance iff the realized correlation is below rho* = (aH - aL) / (aH - aL + bL - bH)
    eq = lambda N, r: (1 - r) * np.eye(N) + r * np.ones((N, N))
    V = lambda w, s, r: (1 - r) * np.sum((w * s) ** 2) + r * (w @ s) ** 2
    ab = lambda w, s: (np.sum((w * s) ** 2), (w @ s) ** 2)
    for s, lo, hi in [(np.array([1., 2.]), .2, .4)] + [(rng.uniform(.1, .6, 20), .1 + .05 * i, .5 + .05 * i) for i in range(5)]:
        wL, wH = (m.gmv(np.outer(s, s) * eq(len(s), b)) for b in (lo, hi))
        (aL, bL), (aH, bH) = ab(wL, s), ab(wH, s)
        rs, tol = (aH - aL) / (aH - aL + bL - bH), 1e-6 * V(wH, s, hi)
        assert lo < rs < hi and all((V(wL, s, r) - V(wH, s, r)) * np.sign(r - rs) > -tol for r in np.linspace(0, .95, 20)), "single crossing"
        assert len(s) > 2 or (abs(rs - .3105) < 1e-3 and abs(V(wL, s, .3976) / V(wH, s, .3976) - 1.0238) < 1e-3), "two-asset example"
        # paper Proposition 1(a): slope of the saving in the fall of correlation is vL - vH > 0, V'(rho_k) = v_k (envelope)
        vk = lambda w: (w @ s) ** 2 - np.sum((w * s) ** 2)
        Vmin = lambda b: V(m.gmv(np.outer(s, s) * eq(len(s), b)), s, b)
        assert vk(wL) > vk(wH) and all(abs((Vmin(b + 1e-3) - Vmin(b - 1e-3)) / 2e-3 - vk(w)) < 1e-2 * abs(vk(w))
                                       for b, w in ((lo, wL), (hi, wH))), "corollary: slope and envelope"
    assert all(m.pop_gs(r, .3) < r and m.pop_mgs(r) < r for r in (.1, .3, .6, .9)), "map shrinkage"
    assert abs(m.pop_gs(.3, .3) - .188) < 1e-3 and abs(m.pop_mgs(.3) - .216) < 1e-3, "population maps at rho = .3"
    assert abs(m.pop_gs(.3, .5) - .177) < 1e-3, "GS map at rho = .3 with the paper's c = .5"
    # NOTE 5.13, monotone in the belief: when both beliefs are on the same side of the realized correlation, the one
    # closer to it has the lower realized variance (a corollary of single crossing)
    s = rng.uniform(.1, .6, 20)
    w = {b: m.gmv(np.outer(s, s) * eq(20, b)) for b in (.15, .3, .45, .6)}
    assert all(V(w[b1], s, r) < V(w[b2], s, r) for r in (.05, .15) for b1, b2 in ((.15, .3), (.3, .45), (.45, .6)))
    assert all(V(w[b2], s, r) < V(w[b1], s, r) for r in (.6, .8) for b1, b2 in ((.15, .3), (.3, .45), (.45, .6)))
    # NOTE 5.13, burst mixture: g < rP < r1; the lower (GS) belief loses with no burst and with an ongoing burst, and
    # after a burst wins only when the burst lifted rP far enough above r0
    assert abs(burst_mix(.3, 4, 0)[2] - m.pop_gs(.3, .3)) < 1e-9 and np.isclose(burst_mix(.3, 4, 0)[1], .3)
    T, rs = 100_000, np.random.default_rng(2)
    f = rs.standard_normal(T) * np.where(rs.random(T) < .25, 3., 1.)
    assert abs(m.gerber_corr(np.sqrt(.3) * f[:, None] + np.sqrt(.7) * rs.standard_normal((T, 2)), .3)[0, 1]
               - burst_mix(.3, 9, .25)[2]) < .01, "GS limit on the mixture vs the estimator"
    s = np.linspace(.8, 2., 30)
    rv = lambda b, r: V(m.gmv(np.outer(s, s) * eq(30, b)), s, r)
    for r0, mult, pi, aged_win in [(.3, 4, .1, False), (.4, 2, .25, False), (.3, 9, .25, True), (.2, 4, .25, True)]:
        r1, rP, g = burst_mix(r0, mult, pi)
        assert g < rP < r1 and rv(g, r1) > rv(rP, r1) and (rv(g, r0) < rv(rP, r0)) == aged_win, "burst mixture"
        assert rv(m.pop_gs(r0, .3), r0) > rv(r0, r0), "no burst: the true belief wins"
    print("adv self-check passed")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "analyze", "summary", "mech", "events", "burst", "sim", "neff", "kish", "figure", "check", "bcheck", "blend", "gsblend", "comp", "episodes", "signal", "mix"])
    ap.add_argument("tag", help="panel tag(s); for neff: number of repetitions")
    ap.add_argument("arg", nargs="?", help="build: prices csv; analyze: ptype (gmv, cmv, ugmv)")
    ap.add_argument("--n", type=int, help="random subset size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lenient", action="store_true")
    ap.add_argument("--max-abs", type=float, help="drop names with any |daily return| above this")
    ap.add_argument("--start", help="first price date to use")
    ap.add_argument("--drop-bad", action="store_true", help="drop names with impossible returns / bad ticks")
    ap.add_argument("--max-zero", type=float, help="drop names with a window of at least this share of zero returns")
    ap.add_argument("--drop", default="", help="comma-separated names to drop by hand")
    ap.add_argument("--pit", help="build: membership spells csv (fetch_data.py SP500PIT); arg = SP500PIT_close.csv")
    ap.add_argument("--bench", default="HC")
    ap.add_argument("--est", default="MGS", help="burst / episodes: estimator compared with --bench")
    ap.add_argument("--thr", type=float, default=1.65, help="burst: burst-day threshold in sd (Bloom 2009)")
    ap.add_argument("--lam", type=float, default=.94, help="burst: EWMA decay (RiskMetrics)")
    ap.add_argument("--base", default="trailing", choices=["trailing", "expanding"], help="burst: log-vol baseline")
    ap.add_argument("--z", default="rho_win", help="regime variable for summary")
    ap.add_argument("--ests", help="comma-separated estimators for summary / mech")
    ap.add_argument("--after", help="summary / mech: first month to use")
    ap.add_argument("--before", help="summary / mech: last month to use")
    ap.add_argument("--months", type=int, default=600)
    ap.add_argument("--M", type=float, default=4.0, help="sim: market-vol multiple in a burst")
    ap.add_argument("--E", type=float, default=1.0, help="sim: idiosyncratic-vol multiple in a burst")
    ap.add_argument("--dist", default="gauss", choices=["gauss", "t4"])
    ap.add_argument("--slow", action="store_true", help="sim: smooth 8-year correlation cycle, no bursts")
    ap.add_argument("--dur", type=float, default=25, help="sim: mean burst length in days")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    SPAN = slice(a.after, a.before)
    if a.pit:                                                   # point-in-time universe, build only
        assert a.cmd == "build" and a.n, "--pit needs build and --n"
        R, M, nmem = pit_returns(a.arg, a.pit, [x for x in a.drop.split(",") if x])
        build(R, a.tag, pick=pit_pick(R, M, nmem, a.n, a.seed))
    elif a.cmd in ("build", "blend", "gsblend", "comp"):
        R = load(a.arg, lenient=a.lenient, max_abs=a.max_abs, start=a.start, drop_bad=a.drop_bad,
                 drop=[x for x in a.drop.split(",") if x], max_zero=a.max_zero)
        if a.n:
            R = R.sample(n=a.n, axis=1, random_state=a.seed)
        {"build": build, "blend": build_blend, "gsblend": build_gsblend, "comp": build_comp}[a.cmd](R, a.tag)
    elif a.cmd == "mix":                                        # NOTE 5.13 burst-mixture table
        mix_table()
    elif a.cmd == "check":
        self_check()
    elif a.cmd == "bcheck":                                     # tag: threshold in sd (Bloom: 1.65)
        burst_check(thr=float(a.tag), base=a.arg or "expanding")
    elif a.cmd == "episodes":                                   # tag = comma-separated panels of one market
        t = burst_episodes(a.tag.split(","), est=a.est, bench=a.bench if "--bench" in sys.argv else "LWcc")
        print(t.round(2).to_string())
        for typ in ("aged", "ongoing"):
            v = t[("mean", typ)].dropna()
            print(f"{typ}: {len(v)} episodes, mean {v.mean():+.2f} (t {v.mean() / v.std() * np.sqrt(len(v)):.2f}), wins {(v > 0).sum()}")
    elif a.cmd == "signal":                                     # tag = comma-separated panels of one market
        print(corr_signal(a.tag.split(",")).round(3).to_string())
    elif a.cmd == "figure":
        figure()
    elif a.cmd == "kish":
        exp_kish(a.arg, a.n or 50, a.seed, lenient=a.lenient, start=a.start, drop_bad=a.drop_bad,
                 drop=[x for x in a.drop.split(",") if x])
    elif a.cmd == "neff":
        exp_neff(N=a.n or 50, reps=int(a.tag), seed=a.seed)
    elif a.cmd == "sim":
        sim(a.tag, a.n or 50, a.months, a.M, a.E, a.dist, a.slow, seed=a.seed, dur=a.dur)
    elif a.cmd == "summary":                                    # tag = comma-separated panels
        summary(a.tag.split(","), a.arg or "gmv", a.bench, z=a.z, **({"ests": a.ests.split(",")} if a.ests else {}))
    elif a.cmd == "mech":
        mech(a.tag.split(","), a.arg or "gmv", a.bench, **({"ests": a.ests.split(",")} if a.ests else {}))
    elif a.cmd == "burst":                                      # tag = comma-separated panels, pooled as one group
        cells, rules = burst_state(a.tag.split(","), est=a.est, bench=a.bench if "--bench" in sys.argv else "LWcc",
                                   thr=a.thr, lam=a.lam, base=a.base)
        print(cells.round(2).to_string()); print(rules.round(2).to_string())
    elif a.cmd == "events":                                     # tag = comma-separated panels, pooled as one group
        E = event_bins(a.tag.split(","), bench=a.bench)
        print(E.round(1).to_string())
        print(pd.DataFrame({"mean": E.mean(), "se": E.std() / np.sqrt(len(E))}).T.round(2).to_string())
    else:
        analyze(a.tag, a.arg or "gmv")
