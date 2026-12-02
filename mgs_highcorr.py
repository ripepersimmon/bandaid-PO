"""High-correlation conditioning advantage of Gerber (GS) and Modified Gerber (MGS).

Run:  uv run --with numpy,scipy,scikit-learn,cvxpy,matplotlib python mgs_highcorr.py
Outputs go to ./out/ (CSV tables + fig_highcorr.png).
"""
import pathlib
import numpy as np
import cvxpy as cp
from scipy import integrate, optimize, stats
from scipy.special import ndtr
from sklearn.covariance import LedoitWolf

OUT = pathlib.Path(__file__).with_name("out")


# ---------------------------------------------------------------- estimators
def gerber_corr(R, c=0.5, robust=False):
    """Gerber et al. (2022) statistic, g = (n_UU+n_DD-n_UD-n_DU)/(T-n_NN), H_k = c*s_k.

    robust=True uses s_k = 1.4826 * MAD_k instead of the sample std.
    """
    s = 1.4826 * np.median(np.abs(R - np.median(R, 0)), 0) if robust else R.std(0, ddof=1)
    H = c * s
    U, D = (R >= H).astype(float), (R <= -H).astype(float)
    N0 = 1.0 - U - D
    G = (U.T @ U + D.T @ D - U.T @ D - D.T @ U) / (len(R) - N0.T @ N0)
    np.fill_diagonal(G, 1.0)
    return G


def mgs_corr(R, n=1, gamma=1, band=0.0):
    """Modified Gerber statistic (Gerber et al., 2026, eq. 4-5).

    band > 0 adds a GS-style neutral zone in percentile space: |u| < band casts no vote, and
    observations where both assets are neutral leave the denominator (cf. T - n_NN).
    band = Phi(c) - 0.5 matches a GS threshold c under normality (c=.3 -> .118, c=.5 -> .191).
    """
    T, N = R.shape
    u = (stats.rankdata(R, axis=0) - 1) / (T - 1) - 0.5        # centered percentile in [-.5, .5]
    A = np.abs(u)
    S, Z = np.sign(u) * (A >= band), A < band
    M = np.empty((N, N))
    for i in range(N):
        w = (np.sqrt((1 + A[:, [i]]) * (1 + A)) / (1 + np.abs(A[:, [i]] - A) ** n)) ** gamma
        w[Z[:, [i]] & Z] = 0.0
        M[i] = (S[:, [i]] * S * w).sum(0) / w.sum(0)
    np.fill_diagonal(M, 1.0)
    return M


def psd_repair(C, floor=1e-6):
    """Eigenvalue clipping + unit-diagonal rescale. Returns (matrix, was_repaired)."""
    lam, V = np.linalg.eigh(C)
    if lam[0] >= floor:
        return C, False
    C = (V * np.maximum(lam, floor)) @ V.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d), True


EST = ["Sample", "LW", "GS", "MGS", "MGS-band"]


def covs(R, c=0.3):
    """Covariance estimates; GS/MGS share the sample vols (D M D). MGS-band uses band = Phi(c) - .5."""
    d = R.std(0, ddof=1)
    out = {"Sample": np.cov(R.T), "LW": LedoitWolf().fit(R).covariance_}
    rep = {}                                   # which matrices needed PSD repair (GS is PSD in theory)
    for k, M in (("GS", gerber_corr(R, c)), ("MGS", mgs_corr(R)), ("MGS-band", mgs_corr(R, band=ndtr(c) - 0.5))):
        M, rep[k] = psd_repair(M)
        out[k] = np.outer(d, d) * M
    return out, rep


def kappa(S):
    lam = np.linalg.eigvalsh(S)
    return lam[-1] / lam[0]


_gmv = {}
def gmv(S):
    """Long-only global minimum variance: min w'Sw s.t. 1'w = 1, w >= 0. Solved with Clarabel (interior point):
    the default OSQP is warm-started across calls and its tolerance moved monthly realized variance by ~1 log point."""
    N = len(S)
    if N not in _gmv:
        L, w = cp.Parameter((N, N)), cp.Variable(N)
        _gmv[N] = (L, w, cp.Problem(cp.Minimize(cp.sum_squares(L.T @ w)), [cp.sum(w) == 1, w >= 0]))
    L, w, prob = _gmv[N]
    L.value = np.linalg.cholesky(S + 1e-10 * np.eye(N))
    prob.solve(solver="CLARABEL")
    v = np.clip(w.value, 0, None)
    return v / v.sum()


# ------------------------------------------- population maps (Gaussian copula)
def _gl(panels, k=120):
    g, gw = np.polynomial.legendre.leggauss(k)
    return (np.concatenate([(b - a) / 2 * g + (a + b) / 2 for a, b in panels]),
            np.concatenate([(b - a) / 2 * gw for a, b in panels]))

# Integrate over the triangle 0 <= y <= x of the positive quadrant (y = x t);
# symmetry gives the other seven octants. Integrand is smooth there (|u|-|v| kink sits on t = 1).
_X, _WX = _gl([(0, .05), (.05, .3), (.3, 1), (1, 2.5), (2.5, 4.5), (4.5, 9)])
_T, _WT = _gl([(0, .5), (.5, .9), (.9, .99), (.99, 1)])
_x, _y = _X[:, None], _X[:, None] * _T[None, :]
_jac, _a, _b = _WX[:, None] * _WT[None, :] * _x, ndtr(_x) - .5, ndtr(_y) - .5


def _phi2(r):
    return np.exp(-(_x**2 - 2*r*_x*_y + _y**2) / (2*(1 - r*r))) / (2*np.pi*np.sqrt(1 - r*r))


def pop_mgs(rho, n=1, gamma=1):
    w = (np.sqrt((1 + _a) * (1 + _b)) / (1 + np.abs(_a - _b) ** n)) ** gamma
    C, D = (w * _phi2(rho) * _jac).sum(), (w * _phi2(-rho) * _jac).sum()
    return (C - D) / (C + D)


def _Phi2(h, k, r):
    s = np.sqrt(1 - r*r)
    return integrate.quad(lambda t: stats.norm.pdf(t) * ndtr((k - r*t) / s), -np.inf, h,
                          epsabs=1e-14, epsrel=1e-12, limit=500)[0]


def pop_gs(rho, c=0.5):
    uu, ud = _Phi2(-c, -c, rho), _Phi2(-c, -c, -rho)
    nn = _Phi2(c, c, rho) - _Phi2(c, -c, rho) - _Phi2(-c, c, rho) + _Phi2(-c, -c, rho)
    return 2 * (uu - ud) / (1 - nn)


def asym_const_gs(c):      # 1 - g_c(rho) ~ C sqrt(1-rho)
    return 2 * stats.norm.pdf(c) / (np.sqrt(np.pi) * ndtr(-c))


def asym_const_mgs(gamma=1):  # independent of n; E(1+|U|)^g, U ~ Unif(-1/2, 1/2)
    return 2 * np.sqrt(2) / np.pi / (2 * ((1.5 ** (gamma + 1) - 1) / (gamma + 1)))


# ------------------------------------------------------------- data generators
def one_factor(N, rng):
    return rng.uniform(.5, 1.5, N), rng.uniform(.5, 1.5, N)    # beta, idio vol


def sigma_f_for(med, beta, sig):
    """Market vol giving median pairwise correlation = med."""
    iu = np.triu_indices(len(beta), 1)
    def f(log_sf):
        v = beta * np.exp(log_sf)
        C = np.outer(v, v) / np.sqrt(np.outer(v**2 + sig**2, v**2 + sig**2))
        return np.median(C[iu]) - med
    return np.exp(optimize.brentq(f, -10, 10))


def draw(T, beta, sig, sf, dist, rng):
    f, e = rng.standard_normal(T), rng.standard_normal((T, len(beta)))
    R = np.outer(f, beta * sf) + e * sig
    if dist == "t4":                                            # multivariate t(4), unit variance
        R *= np.sqrt(2 / rng.chisquare(4, T))[:, None]
    return R


# ------------------------------------------------------------------ experiments
def exp_population(N=100):
    rg = np.r_[np.arange(0, .99, .005), np.arange(.99, .9991, .0005)]
    maps = {"Pearson": rg, "Kendall (GS c=0)": 2/np.pi*np.arcsin(rg),
            "GS c=0.3": np.array([pop_gs(r, .3) for r in rg]),
            "GS c=0.5": np.array([pop_gs(r, .5) for r in rg]),
            **{f"MGS n={n}": np.array([pop_mgs(r, n) for r in rg]) for n in (1, 2, 3, 5)},
            "MGS n=1 g=2": np.array([pop_mgs(r, 1, 2) for r in rg])}
    print("\n[1] Population maps h(rho), Gaussian copula, equicorrelation N=%d" % N)
    print(f"{'estimator':18s} {'h(.3)':>7s} {'h(.6)':>7s} {'h(.9)':>7s} {'h<=rho':>7s} {'convex':>7s} "
          f"{'gap up':>7s} {'(1-h)/sqrt(1-r)@.999':>21s}")
    rows = []
    for k, h in maps.items():
        sl = np.diff(h) / np.diff(rg)
        convex, below = np.all(np.diff(sl) > -1e-9), np.all(h <= rg + 1e-12)
        gap = N * (1 / (1 - rg) - 1 / (1 - h))
        up = np.all(np.diff(gap) > 0) if k != "Pearson" else True
        ac = (1 - h[-1]) / np.sqrt(1 - rg[-1])
        print(f"{k:18s} {h[60]:7.4f} {h[120]:7.4f} {h[180]:7.4f} {below!s:>7s} {convex!s:>7s} {up!s:>7s} {ac:21.3f}")
        rows.append(h)
    print("asymptotic constants (theory): GS c=.3 %.3f, c=.5 %.3f, Kendall %.3f, MGS g=1 %.3f, g=2 %.3f"
          % (asym_const_gs(.3), asym_const_gs(.5), asym_const_gs(0), asym_const_mgs(1), asym_const_mgs(2)))
    np.savetxt(OUT / "population_maps.csv", np.c_[rg, np.array(rows[1:]).T], delimiter=",",
               header="rho," + ",".join(list(maps)[1:]), comments="")
    return rg, maps


def exp_grid(N=100, T=252, reps=40, c=0.3, seed=0):
    rng = np.random.default_rng(seed)
    beta, sig = one_factor(N, rng)
    levels = [.05, .1, .2, .3, .4, .5, .6, .7, .8]
    est = EST
    res, nrep = [], 0
    for dist in ("gauss", "t4"):
        for med in levels:
            sf = sigma_f_for(med, beta, sig)
            Sig = sf**2 * np.outer(beta, beta) + np.diag(sig**2)
            w0 = gmv(Sig); v0 = w0 @ Sig @ w0
            for _ in range(reps):
                C, rep = covs(draw(T, beta, sig, sf, dist, rng), c)
                nrep += sum(rep.values())
                for e in est:
                    w = gmv(C[e])
                    res.append((dist, med, e, kappa(C[e]), (w @ Sig @ w) / v0 - 1))
    print(f"\n[2] One-factor grid: N={N}, T={T}, reps={reps}, GS c={c}; PSD repairs (GS+MGS+MGS-band): {nrep}/{6*len(levels)*reps}")
    print(f"{'dist':6s} {'medcorr':>7s} | " + " ".join(f"{'k_'+e:>10s}" for e in est) + " | "
          + " ".join(f"{'xr_'+e:>11s}" for e in est) + "   (xr = GMV excess true risk vs oracle, %)")
    tab = []
    for dist in ("gauss", "t4"):
        for med in levels:
            sub = [r for r in res if r[0] == dist and r[1] == med]
            k = [np.mean([r[3] for r in sub if r[2] == e]) for e in est]
            x = [100 * np.mean([r[4] for r in sub if r[2] == e]) for e in est]
            tab.append((dist, med, *k, *x))
            print(f"{dist:6s} {med:7.2f} | " + " ".join(f"{v:10.1f}" for v in k) + " | "
                  + " ".join(f"{v:11.2f}" for v in x))
    with open(OUT / "grid.csv", "w") as f:
        f.write("dist,medcorr," + ",".join(f"kappa_{e}" for e in est) + "," + ",".join(f"xrisk_{e}" for e in est) + "\n")
        for t in tab:
            f.write(",".join(str(v) for v in t) + "\n")
    return tab, est


def exp_lammin(reps=20, c=0.3, seed=0):
    """Mechanism: sample/population lambda_min of the correlation-type matrix, across N/T."""
    rg = np.linspace(-.999, .999, 801)
    pmap = {"Pearson": rg, "Quadrant": 2/np.pi*np.arcsin(rg), "GS": np.array([pop_gs(r, c) for r in rg]),
            "MGS": np.array([pop_mgs(r) for r in rg])}
    band = ndtr(c) - .5
    samp = {"Pearson": lambda X: np.corrcoef(X.T), "Quadrant": lambda X: mgs_corr(X, gamma=0),
            "GS": lambda X: gerber_corr(X, c), "MGS": lambda X: mgs_corr(X),
            "MGS-band": lambda X: mgs_corr(X, band=band)}
    rng = np.random.default_rng(seed)
    print(f"\n[4] Mechanism: mean sample lam_min / population lam_min (Gaussian one-factor, {reps} reps; "
          f"MGS-band uses the MGS population value)")
    print(f"{'N':>4s} {'T':>5s} {'med':>4s} " + " ".join(f"{k:>9s}" for k in samp))
    rows = []
    for N, T in ((10, 156), (30, 60), (100, 252), (100, 1000)):
        beta, sig = one_factor(N, rng)
        for med in (.3, .8):
            sf = sigma_f_for(med, beta, sig)
            v = beta * sf
            Rt = np.outer(v, v) / np.sqrt(np.outer(v**2 + sig**2, v**2 + sig**2))
            lp = {}
            for k, h in pmap.items():
                P = np.interp(Rt, rg, h)
                np.fill_diagonal(P, 1)
                lp[k] = np.linalg.eigvalsh(P)[0]
            lp["MGS-band"] = lp["MGS"]
            ls = {k: np.mean([np.linalg.eigvalsh(f(draw(T, beta, sig, sf, "gauss", rng)))[0] for _ in range(reps)])
                  for k, f in samp.items()}
            r = [ls[k] / lp[k] for k in samp]
            rows.append((N, T, med, *r))
            print(f"{N:4d} {T:5d} {med:4.1f} " + " ".join(f"{x:9.2f}" for x in r))
    np.savetxt(OUT / "lammin_ratio.csv", np.array(rows), delimiter=",", header="N,T,medcorr," + ",".join(samp), comments="")


def exp_dk(p=100, k=3, T=252, eps=.05, reps=30, c=0.3, seed=2):
    """Slide 8-10 style: sin(Theta) of top-k eigenvectors vs oracle under F_eps = (1-eps)F + eps H_M.

    F: k-factor Gaussian. H_M: a contaminated day is replaced by independent shocks M * sigma_clean.
    Eigenvectors are taken from correlation-type matrices (oracle: true correlation).
    """
    rng = np.random.default_rng(seed)
    Ms = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    names = ["Pearson", "GS", "GS-MAD", "MGS", "MGS-band"]
    print(f"\n[5] Davis-Kahan contamination: p={p}, k={k}, T={T}, eps={eps}, reps={reps}, c={c}; mean sin(Theta)")
    rows = []
    for level, sm in (("normal", .5), ("high", 1.5)):
        B = np.c_[sm * rng.uniform(.5, 1.5, p), rng.normal(0, .6, (p, k - 1))]
        Sig = B @ B.T + np.diag(rng.uniform(.5, 1., p))
        sd = np.sqrt(np.diag(Sig))
        Rt = Sig / np.outer(sd, sd)
        U = np.linalg.eigh(Rt)[1][:, -k:]
        L = np.linalg.cholesky(Sig)
        med = np.median(Rt[np.triu_indices(p, 1)])
        print(f"  market={level} (median corr {med:.2f})   " + " ".join(f"{n:>9s}" for n in names))
        for M in Ms:
            s = {n: [] for n in names}
            for _ in range(reps):
                X = rng.standard_normal((T, p)) @ L.T
                bad = rng.random(T) < eps
                X[bad] = M * sd * rng.standard_normal((bad.sum(), p))
                mats = {"Pearson": np.corrcoef(X.T), "GS": gerber_corr(X, c), "GS-MAD": gerber_corr(X, c, robust=True),
                        "MGS": mgs_corr(X), "MGS-band": mgs_corr(X, band=ndtr(c) - .5)}
                for n, A in mats.items():
                    Uh = np.linalg.eigh(A)[1][:, -k:]
                    s[n].append(np.linalg.norm(U - Uh @ (Uh.T @ U), 2))
            r = [np.mean(s[n]) for n in names]
            rows.append((med, M, *r))
            print(f"    M={M:4d}                         " + " ".join(f"{v:9.4f}" for v in r))
    np.savetxt(OUT / "dk_contamination.csv", np.array(rows), delimiter=",", header="medcorr,M," + ",".join(names), comments="")


H1_EST = ["GS", "MGS", "MGS-band"]


def h1_test(R, window=252, step=21, c=0.3):
    """Slide-15 test on a return panel R (T x N): corr(kappa_LW - kappa_X, rolling median pairwise corr).

    Returns ({X: (pearsonr, spearmanr)}, rows) with rows = [medcorr, kLW, kGS, kMGS, kMGS-band].
    """
    iu = np.triu_indices(R.shape[1], 1)
    rows = []
    for end in range(window, len(R) + 1, step):
        X = R[end - window:end]
        C, _ = covs(X, c)
        rows.append([np.median(np.corrcoef(X.T)[iu]), kappa(C["LW"])] + [kappa(C[e]) for e in H1_EST])
    rows = np.array(rows)
    rho, kLW = rows[:, 0], rows[:, 1]
    out = {e: (stats.pearsonr(kLW - rows[:, 2 + j], rho), stats.spearmanr(kLW - rows[:, 2 + j], rho))
           for j, e in enumerate(H1_EST)}
    return out, rows


def exp_h1(Ns=(50, 100, 200), years=20, seed=1, c=0.3):
    """Time-varying market correlation (AR(1) log market vol, t(5) days), then h1_test."""
    print(f"\n[3] Slide-15 replication on simulated panels ({years}y daily, window 252, monthly step, c={c})")
    keep = None
    for N in Ns:
        rng = np.random.default_rng(seed)
        beta, sig = one_factor(N, rng)
        T = 252 * years
        logsf = np.zeros(T)
        for t in range(1, T):
            logsf[t] = 0.995 * logsf[t-1] + 0.06 * rng.standard_normal()
        sf = 0.6 * np.exp(logsf)
        R = np.outer(rng.standard_normal(T) * sf, beta) + rng.standard_normal((T, N)) * sig
        R *= np.sqrt(3 / rng.chisquare(5, T))[:, None]
        out, rows = h1_test(R, c=c)
        print(f"  N={N}: windows={len(rows)}, median corr {rows[:,0].min():.2f}-{rows[:,0].max():.2f}")
        for e, (p, s) in out.items():
            print(f"    kLW - k[{e:8s}]: Pearson r={p[0]:+.4f} (p={p[1]:.1e})  Spearman={s[0]:+.4f} (p={s[1]:.1e})")
        np.savetxt(OUT / f"h1_sim_N{N}.csv", rows, delimiter=",",
                   header="medcorr,kLW," + ",".join(f"k{e}" for e in H1_EST), comments="")
        keep = rows if N == 100 else keep
    return keep


# ---------------------------------------------------------------------- checks
def self_check():
    rng = np.random.default_rng(0)
    for rho in (.3, .8):                                         # SE ~ 1e-3 at T = 1e6
        R = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 1_000_000)
        assert abs(mgs_corr(R)[0, 1] - pop_mgs(rho)) < 5e-3, "MGS sample vs population"
        assert abs(gerber_corr(R, .5)[0, 1] - pop_gs(rho, .5)) < 5e-3, "GS sample vs population"
        assert abs(mgs_corr(R, gamma=0)[0, 1] - 2/np.pi*np.arcsin(rho)) < 5e-3, "quadrant corr"
    assert abs(pop_mgs(.7, 1, 0) - 2/np.pi*np.arcsin(.7)) < 1e-12, "quadrature"
    X = rng.standard_normal((60, 5))
    assert np.allclose(mgs_corr(X), mgs_corr(X, band=1e-12)), "band -> 0 recovers MGS"
    u = (stats.rankdata(X, axis=0) - 1) / 59 - .5               # gamma=0 band: GS count in percentile space
    U, D = (u >= .2) * 1., (u <= -.2) * 1.
    G = (U.T @ U + D.T @ D - U.T @ D - D.T @ U) / (60 - (1 - U - D).T @ (1 - U - D))
    np.fill_diagonal(G, 1)
    assert np.allclose(mgs_corr(X, gamma=0, band=.2), G), "gamma=0 band = percentile Gerber"
    print("self-check passed")


# ------------------------------------------------------------------------ figure
def figure(rg, maps, tab, est, h1rows, N=100):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    col = {"GS": "#2a78d6", "MGS": "#eb6834", "MGS-band": "#1baf7a", "ref": "#8a8984"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": grid,
                         "grid.linewidth": .6, "lines.linewidth": 2})
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.4))
    series = [("Pearson", "Pearson", col["ref"], "--"), ("GS c=0.3", "GS c=0.3", col["GS"], "-"),
              ("MGS n=1", "MGS", col["MGS"], "-")]
    a = ax[0, 0]
    for k, lab, cl, ls in series:
        a.plot(rg, maps[k] - rg, color=cl, ls=ls, label=lab)
    a.set(xlabel=r"population correlation $\rho$", ylabel=r"$h(\rho)-\rho$",
          title="(a) Population map: implicit shrinkage toward 0")
    a.legend(frameon=False)
    a = ax[0, 1]
    for k, lab, cl, ls in series:
        h = maps[k]
        a.semilogy(rg, (1 + (N - 1) * h) / (1 - h), color=cl, ls=ls, label=lab)
    a.set(xlabel=r"$\rho$", ylabel=r"$\kappa$ (log)", title=fr"(b) Population $\kappa$, equicorrelation N={N}")
    a.legend(frameon=False)
    t = np.array([r[1:] for r in tab if r[0] == "t4"], float)
    a = ax[1, 0]
    a.axhline(1, color=col["ref"], ls="--", lw=1)
    for e in H1_EST:
        a.semilogy(t[:, 0], t[:, 1 + est.index(e)] / t[:, 1 + est.index("LW")], color=col[e], marker="o", ms=4, label=e)
    a.set(xlabel="median pairwise correlation", ylabel=r"$\kappa_X/\kappa_{LW}$ (log; <1 = better than LW)",
          title="(c) Finite sample, t(4), N=100, T=252")
    a.legend(frameon=False)
    a = ax[1, 1]
    a.axhline(1, color=col["ref"], ls="--", lw=1)
    for j, e in enumerate(H1_EST):
        a.scatter(h1rows[:, 0], h1rows[:, 2 + j] / h1rows[:, 1], s=9, color=col[e], label=e,
                  edgecolors="white", linewidths=.4)
    a.set_yscale("log")
    a.set(xlabel=r"rolling median pairwise correlation $\rho_t$", ylabel=r"$\kappa_X/\kappa_{LW}$ (log)",
          title="(d) Rolling-window panel, N=100 (slide-15 design)")
    a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_highcorr.png", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    self_check()
    rg, maps = exp_population()
    tab, est = exp_grid()
    h1rows = exp_h1()
    exp_lammin()
    exp_dk()
    figure(rg, maps, tab, est, h1rows)
