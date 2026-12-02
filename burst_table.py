"""Long-only GMV backtest by ex-ante window type (aged burst / ongoing burst / no burst), every estimator.

For each universe group and estimator: annualized realized volatility (%) of the portfolio in the holding months
of each window type, and d = 100 log(RV_bench/RV_est) with Newey-West t (lag 3) against --bench.
Run: uv run --with numpy,scipy,scikit-learn,cvxpy,pandas python -I burst_table.py [--bench LWcc] [--est HC,LWcc,...]
     [--pit]  (S&P groups from the point-in-time panels SPePIT_*; works with main and infer)
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import adv

GROUPS = {"S&P 100": [f"SPe_n100s{i}" for i in range(10)], "S&P 50": [f"SPe_n50s{i}" for i in range(10)],
          "S&P 30": [f"SPe_n30s{i}" for i in range(10)], "EuroStoxx": ["ESTX50Le"]}
TYPES = ("aged", "ongoing", "none")


def group_d(tags, ests, bench):
    """Monthly d per estimator (averaged across the group's panels) and the window type of each holding month."""
    D, K = [], []
    for t in tags:
        r = pd.read_csv(adv.OUT / f"adv_{t}_daily.csv", index_col=0, parse_dates=True)
        for x in ("comp", "gsc", "fr", "gp"):                               # adv.py comp (LWdv, NL, DCC, ...); wrds_run gsc (GS7, GS9), gp (gP)
            f = adv.OUT / f"adv_{t}_{x}_daily.csv"
            if f.exists():
                r = r.join(pd.read_csv(f, index_col=0, parse_dates=True))
        g = pd.read_csv(adv.OUT / f"adv_{t}_regime.csv", index_col=0, parse_dates=True)
        wt = adv.window_types(adv._market_bd(t, .94, 1.65, "trailing"), g.index)
        typ = wt.type.copy()
        typ.index = typ.index.to_period("M") + 1                      # window end -> holding month
        m = r.index.to_period("M")
        cols = list(dict.fromkeys(list(ests) + [bench]))
        rv = (r[cols] ** 2).groupby(m).mean()                         # monthly realized variance per estimator
        rv = rv.reindex(typ.index).dropna()
        D.append(rv)
        K.append(typ.reindex(rv.index))
    rv = sum(D) / len(D)                                              # same months in every panel of a group
    dpan = {e: sum(100 * np.log(x[bench] / x[e]) for x in D) / len(D) for e in ests}   # d averaged across panels, as in adv.burst_state
    return rv, pd.DataFrame(dpan), K[0]


def pool(DK, e, ty):
    """Pool markets with their own window types: each month, d of estimator e averaged over the markets whose
    window is of type ty that month. DK is a list of (monthly d frame, monthly type series), one per market.
    Returns (mean, NW t, months, markets with a positive mean)."""
    S = [d.loc[k == ty, e] for d, k in DK]
    s = pd.concat(S, axis=1).mean(axis=1).sort_index()
    (mu,), (t_,) = adv.nw(s.values)
    return mu, t_, len(s), sum(x.mean() > 0 for x in S)


def main(bench="LWcc", ests=("HC", "LWcc", "GS3", "MGS", "Ktau", "HCdv", "iMGS", "mP"), pooled=()):
    vol, dd, DK = [], [], []
    for name, tags in GROUPS.items():
        rv, dpan, typ = group_d(tags, ests, bench)
        if name in pooled:
            DK.append((dpan, typ))
        for e in ests:
            row_v, row_d = {"universe": name, "est": e}, {"universe": name, "est": e}
            for ty in TYPES:
                row_v[ty] = 100 * np.sqrt(252 * rv.loc[typ == ty, e].mean())
                (mu,), (t_,) = adv.nw(dpan.loc[typ == ty, e].values)
                row_d[ty] = f"{mu:+.1f} ({t_:.1f})"
            row_v["all"] = 100 * np.sqrt(252 * rv[e].mean())
            (mu,), (t_,) = adv.nw(dpan[e].values)
            row_d["all"] = f"{mu:+.1f} ({t_:.1f})"
            row_v["months"] = row_d["months"] = " / ".join(str((typ == ty).sum()) for ty in TYPES)
            vol.append(row_v)
            dd.append(row_d)
    print(f"Annualized realized volatility (%) of the long-only GMV portfolio by window type (aged / ongoing / none)")
    print(pd.DataFrame(vol).set_index(["universe", "est"]).round(2).to_string())
    print(f"\nd = 100 log(RV_{bench}/RV_est), mean (NW t) by window type")
    print(pd.DataFrame(dd).set_index(["universe", "est"]).to_string())
    if DK:
        print(f"\nPooled over {len(DK)} markets (each month, d averaged over the markets in that window type): "
              "mean (NW t), months, markets with a positive mean")
        print(pd.DataFrame({e: {ty: "%+.2f (%.2f), %d, %d/%d" % (*pool(DK, e, ty), len(DK)) for ty in TYPES}
                            for e in ests}).T.to_string())


def perf(ests=("EW", "HC", "LWcc", "GS3", "MGS", "Ktau", "mP")):
    """Portfolio performance by window type: annualized return and volatility (%), Sharpe (rf = 0), max drawdown (%)
    of the concatenated holding months of that type, and mean one-way monthly turnover (%). Panels of a group are
    averaged day by day (an equal-weight portfolio of the subsets)."""
    rows = []
    for name, tags in GROUPS.items():
        R, TO = [], []
        for t in tags:
            r = pd.read_csv(adv.OUT / f"adv_{t}_daily.csv", index_col=0, parse_dates=True)[list(ests)]
            p = pd.read_csv(adv.OUT / f"adv_{t}_panel.csv", parse_dates=["date"])
            p = p[p.ptype == "gmv"].pivot(index="date", columns="est", values="to")
            p.index = p.index.to_period("M") + 1                                  # rebalance date -> holding month
            R.append(r)
            TO.append(p.reindex(columns=[e for e in ests if e in p.columns]))
        r = sum(R) / len(R)
        to = sum(TO) / len(TO)
        g = pd.read_csv(adv.OUT / f"adv_{tags[0]}_regime.csv", index_col=0, parse_dates=True)
        wt = adv.window_types(adv._market_bd(tags[0], .94, 1.65, "trailing"), g.index)
        typ = wt.type.copy()
        typ.index = typ.index.to_period("M") + 1
        m = r.index.to_period("M")
        tm = typ.reindex(m).values
        for ty in TYPES + ("all",):
            x = r[(tm == ty) if ty != "all" else ~pd.isna(tm)]
            mo = typ.index[typ == ty] if ty != "all" else typ.index
            for e in ests:
                y = x[e]
                nav = (1 + y).cumprod()
                rows.append({"universe": name, "window": ty, "est": e, "ret %": 100 * 252 * y.mean(),
                             "vol %": 100 * np.sqrt(252) * y.std(), "Sharpe": np.sqrt(252) * y.mean() / y.std(),
                             "Sortino": np.sqrt(252) * y.mean() / np.sqrt((np.minimum(y, 0) ** 2).mean()),
                             "maxDD %": 100 * (nav / nav.cummax() - 1).min(),
                             "turnover %": 100 * to[e].reindex(mo).mean() if e in to.columns else np.nan,
                             "months": int((typ == ty).sum()) if ty != "all" else len(typ)})
    out = pd.DataFrame(rows).set_index(["universe", "window", "est"])
    print("Long-only GMV performance by window type (holding months of that type, concatenated; rf = 0)")
    print(out.round(2).to_string())


SW, SWHC, SWRHO = "aged->GS, else LW", "aged->GS, else HC", "high rho->GS, else LW"   # switches: one estimator at a time
GSH = "GerberShrink"                                              # Park and Kong (2026), as published (adv.build_gsblend)
IMPL = ("EW", "HC", "LWcc", "MGS", "GS3", SW, SWHC, SWRHO, GSH, "50/50", "delta blend", "aged->GS, else 50/50")


def impl():
    """Implementation table (all classified months): rules that switch between GS and a base estimator (the paper's
    table) and GS/LW weight blends (kept as a record), next to the pure estimators. Metrics are per subset and averaged
    across a group's subsets (each subset is one investor; rf = 0). Turnover of the rules comes from adv.py gsblend.
    The correlation switch holds GS when the GerberShrink correlation level (median pairwise Spearman correlation of
    the window, adv.py gsblend) is above 2/3 in its expanding percentile, LW otherwise.
    Tests on the subset-averaged series, each against LW, the sample covariance (HC), the 50/50 blend, the
    correlation switch and GerberShrink: cut = daily r_base^2 - r_X^2 (NW lag 21, the criterion behind an annualized-volatility
    column, in % of the base's second moment); d = monthly 100 log(RV_base/RV_X) (NW lag 3).
    The same table follows for the holding months of each window type (an ex-ante subset of the months).
    fit: full-sample WLS of the blend weight on delta (scale-free moments, as in log loss)."""
    for name, tags in GROUPS.items():
        P, fit, H = [], [], []
        for t in tags:
            gb = pd.read_csv(adv.OUT / f"adv_{t}_gsblend_to.csv", index_col=0, parse_dates=True)   # adv.py gsblend
            r = pd.read_csv(adv.OUT / f"adv_{t}_daily.csv", index_col=0, parse_dates=True).join(
                pd.read_csv(adv.OUT / f"adv_{t}_gsblend_daily.csv", index_col=0, parse_dates=True))
            g = pd.read_csv(adv.OUT / f"adv_{t}_regime.csv", index_col=0, parse_dates=True)
            wt = adv.window_types(adv._market_bd(t, .94, 1.65, "trailing"), g.index)
            hold, m = wt.index.to_period("M") + 1, r.index.to_period("M")
            xp = adv._xpct(gb.rho_sp).reindex(wt.index).values     # ex-ante percentile of the Spearman level
            assert not np.isnan(xp).any(), "gsblend and regime dates differ"
            A = {"50/50": np.full(len(wt), .5), "delta blend": (.5 - wt.delta / 2).clip(0, 1).values,
                 "aged->GS, else 50/50": np.where(wt.type == "aged", 1.0, .5),
                 SW: np.where(wt.type == "aged", 1.0, 0.0), SWHC: np.where(wt.type == "aged", 1.0, 0.0),
                 SWRHO: (xp > 2 / 3).astype(float)}
            H.append(pd.Series(A[SWRHO], hold))                    # months in which the correlation switch holds GS
            for k, x in A.items():
                x = pd.Series(x, hold).reindex(m).values
                r[k] = x * r.GS3 + (1 - x) * (r.HC if k == SWHC else r.LWcc)
            keep = pd.Series(1, hold).reindex(m).notna().values
            u, rl = (r.GS3 - r.LWcc)[keep], r.LWcc[keep]
            mk = m[keep]
            ll, uu, lu = (rl * rl).groupby(mk).sum(), (u * u).groupby(mk).sum(), (rl * u).groupby(mk).sum()
            x = np.c_[np.ones(len(hold)), wt.delta.clip(-1, 1).values]
            y, w = (-(lu / uu)).reindex(hold).values, (uu / ll).reindex(hold).values
            ok = ~np.isnan(y)
            fit.append(np.linalg.lstsq(x[ok] * np.sqrt(w[ok])[:, None], y[ok] * np.sqrt(w[ok]), rcond=None)[0])
            p = pd.read_csv(adv.OUT / f"adv_{t}_panel.csv", parse_dates=["date"])
            to = p[p.ptype == "gmv"].pivot(index="date", columns="est", values="to")
            to = to.join(gb[list(A) + [GSH]])
            to.index = to.index.to_period("M") + 1
            assert not r.loc[keep, GSH].isna().any(), "GerberShrink returns missing"
            P.append((r.loc[keep, list(IMPL)], to.reindex(hold), pd.Series(wt.type.values, hold)))
        typ0 = P[0][2]
        assert all(p[2].equals(typ0) for p in P), "the subsets of a group share the window types"
        idx = P[0][0].index
        for r, _, _ in P[1:]:
            idx = idx.intersection(r.index)
        for ty in ("all",) + TYPES:            # all classified months, then the holding months of each window type
            on = lambda ix: (typ0.reindex(ix.to_period("M")).values == ty) | (ty == "all")   # days of those months
            rows = {}
            for e in IMPL:
                S = []
                for r, to, _ in P:
                    y = r.loc[on(r.index), e]
                    nav = (1 + y).cumprod()                        # drawdown only over consecutive months (all)
                    S.append([100 * 252 * y.mean(), 100 * np.sqrt(252) * y.std(), np.sqrt(252) * y.mean() / y.std(),
                              100 * (nav / nav.cummax() - 1).min() if ty == "all" else np.nan,
                              100 * to.loc[(typ0 == ty) | (ty == "all"), e].mean()])
                rows[e] = list(np.mean(S, axis=0))
            ix = idx[on(idx)]
            mo = ix.to_period("M")
            sq = {e: sum(r.loc[ix, e] ** 2 for r, _, _ in P) / len(P) for e in IMPL}
            dm = {e: sum(100 * np.log((r.loc[ix, "LWcc"] ** 2).groupby(mo).mean() / (r.loc[ix, e] ** 2).groupby(mo).mean())
                         for r, _, _ in P) / len(P) for e in IMPL}
            aged = (typ0.reindex(dm[SW].index) == "aged").values
            assert np.allclose(dm[SW], np.where(aged, dm["GS3"], 0)), "the switch holds GS in aged-burst months, LW otherwise"

            def vs(e, b):                                          # e against base b: [cut %, t (NW 21), d, t (NW 3)]
                if e == b or (e == "LWcc" and b != "HC"):          # LW is tested against the sample covariance only
                    return [np.nan] * 4
                (mu,), (t1,) = adv.nw((sq[b] - sq[e]).values, L=21)
                (md,), (t2,) = adv.nw((dm[e] - dm[b]).values)      # dm is d against LW, so the difference is d against b
                return [100 * mu / sq[b].mean(), t1, md, t2]
            for e in IMPL:
                rows[e] += vs(e, "LWcc") + vs(e, "50/50")[2:] + vs(e, "HC") + vs(e, SWRHO) + vs(e, GSH)
            out = pd.DataFrame(rows, index=["ret %", "vol %", "Sharpe", "maxDD %", "turnover %", "var cut %", "t1",
                                             "d vs LW", "t2", "d vs 50/50", "t3", "cut vs HC %", "t4", "d vs HC", "t5",
                                             "cut vs rho %", "t6", "d vs rho", "t7", "cut vs GSh %", "t8", "d vs GSh",
                                             "t9"]).T
            if ty == "all":
                b = np.mean(fit, axis=0)
                typ = typ0.reindex(mo).values                              # window type of each day's holding month
                share = (sq["LWcc"].groupby(typ).sum() / sq["LWcc"].sum()).to_dict()
                print(f"\n=== {name}: {len(mo.unique())} months; full-sample fit a = {b[0]:.2f} {b[1]:+.2f} * delta; "
                      "share of LW pooled variance: " + " ".join(f"{k} {v:.2f}" for k, v in share.items()))
            else:
                sh = np.mean([h[(typ0 == ty).values].mean() for h in H])
                print(f"\n=== {name} / {ty}: {len(mo.unique())} holding months of '{ty}' windows (concatenated; "
                      f"no drawdown; turnover at entry into those months); the correlation switch holds GS in "
                      f"{100 * sh:.1f}% of them (mean over subsets)")
            print(out.round(2).to_string())


def cbb(n, L=12, B=9999, seed=0):
    """Index draws of a circular block bootstrap: B resamples of length n built from blocks of L consecutive months."""
    s = np.random.default_rng(seed).integers(0, n, (B, -(-n // L)))
    return ((s[:, :, None] + np.arange(L)) % n).reshape(B, -1)[:, :n]


def infer(ests=("GS3", "MGS"), bench="LWcc", L=12):
    """Inference robustness of the aged-burst mean d (outside review, point 4). The switch of impl() equals the
    estimator in aged-burst months and the benchmark elsewhere, so these rows are its inference too.
    NW t at lags 3 / 6 / 12; circular block bootstrap of the monthly series (L-month blocks, window types travel with
    their months): bootstrap t = mean / sd of resampled means, two-sided p from the centred distribution; leave one
    aged-burst episode out (min mean and min NW t, with the episode); split at 2013-01."""
    rows = []
    for name, tags in GROUPS.items():
        _, dpan, typ = group_d(tags, ests, bench)
        ep = adv.episode_months(tags[0]).episode.reindex(dpan.index)
        aged = (typ == "aged").values
        ix = cbb(len(dpan), L)
        for k, (d, sel) in {f"{e}, aged": (dpan[e].values, aged) for e in ests}.items():
            dd = np.nan_to_num(d)
            mu = d[sel].mean()
            bm = (dd[ix] * sel[ix]).sum(1) / sel[ix].sum(1)
            row = {"universe": name, "series": k, "mean": mu,
                   **{f"NW{l}": adv.nw(d[sel], L=l)[1][0] for l in (3, 6, 12)},
                   "boot t": mu / bm.std(), "boot p": (np.abs(bm - mu) >= abs(mu)).mean()}
            lo = {e_: adv.nw(d[sel & (ep != e_).values])[0][0] for e_ in ep[aged].unique()}
            lt = {e_: adv.nw(d[sel & (ep != e_).values])[1][0] for e_ in ep[aged].unique()}
            w = min(lo, key=lo.get)
            row.update({"LOEO min mean": lo[w], "LOEO min t": min(lt.values()), "dropped": w})
            pre = (dpan.index < pd.Period("2013-01", "M"))
            for lab, p_ in (("<=2012", pre), (">=2013", ~pre)):
                (row[lab],), (row[lab + " t"],) = adv.nw(d[sel & p_])
            rows.append(row)
    out = pd.DataFrame(rows).set_index(["universe", "series"])
    print(f"Inference robustness: NW t at 3/6/12 lags, {L}-month circular block bootstrap (9999), leave one episode out")
    print(out.round(2).to_string())
    return out


if __name__ == "__main__":
    if "--pit" in sys.argv:                                       # point-in-time S&P panels (adv.py build --pit)
        sys.argv.remove("--pit")
        GROUPS = {k: [t.replace("SPe_", "SPePIT_") for t in v] for k, v in GROUPS.items() if k != "EuroStoxx"}
    scan = ()
    if "--scan" in sys.argv:                                      # market scan (adv.SCAN), one panel per market
        sys.argv.remove("--scan")
        scan = tuple(k[:-1] for k, (_, _, t) in adv.SCAN.items() if (adv.OUT / f"adv_{t}_daily.csv").exists())
        GROUPS = {"S&P 100": GROUPS["S&P 100"], "EuroStoxx": GROUPS["EuroStoxx"],
                  **{k[:-1]: [t] for k, (_, _, t) in adv.SCAN.items() if k[:-1] in scan}}
        ix = pd.period_range("2020-01", periods=4, freq="M")      # check of pool: two markets, one shared aged month;
        toy = [(pd.DataFrame({"x": [1., 3., 9., 9.]}, ix), pd.Series(["aged", "aged", "none", "none"], ix)),   # stacking
               (pd.DataFrame({"x": [9., 5., 7., 9.]}, ix), pd.Series(["none", "aged", "aged", "aged"], ix))]   # gives 5,
        assert np.isclose(pool(toy, "x", "aged")[0], (1 + 4 + 7 + 9) / 4) and pool(toy, "x", "aged")[2:] == (4, 2)  # market means 4.5
    a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    if "impl" in sys.argv:
        impl()
    elif "infer" in sys.argv:
        infer()
    elif "perf" in sys.argv:
        perf(**({"ests": tuple(a["--est"].split(","))} if "--est" in a else {}))
    else:
        main(bench=a.get("--bench", "LWcc"), ests=tuple(a["--est"].split(",")) if "--est" in a else
             ("HC", "LWcc", "GS3", "MGS", "Ktau", "HCdv", "iMGS", "mP"), pooled=scan)
