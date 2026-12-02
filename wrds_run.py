"""Robustness on WRDS data ($WRDS_DATA, default ../../data): CRSP S&P 500, Compustat Global EuroStoxx 50 and KOSPI 200,
all with point-in-time index membership. Reuses adv.build unchanged; panels are tagged WSP*, WEU, WKR*.

prep            raw files -> data/wrds_<mk>.pkl = (daily total returns, membership), plus sanity prints
build TAG       TAG = WSP_n100s0 | WKR_n50s3 | WEU (WEU = every eligible member)
panels          one "tag|build tag" line per panel, for run_wave
report          window-type tables (the paper's main result) and inference, to stdout
prepsize        market value and dollar volume -> data/wrds_<mk>_size.pkl (for TAG = W{SP,KR}_{mcap,dvol}100)
wto / fr TAG    turnover and Forbes-Rigobon rebuilds of a panel; perf, frreport, top: their reports
mcap            the main report on top-N-by-market-value panels (N = 100, 50, 30) and EuroStoxx
win TAG         LW and GS on 126- and 504-day estimation windows; winreport: their table next to 252 (log only)
Run: uv run --with numpy,scipy,scikit-learn,cvxpy,pandas python -I wrds_run.py <cmd> [TAG]
"""
import os
import sys
import glob
import pathlib
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import adv
import burst_table as bt
from realdata import bad_data

RAW = pathlib.Path(os.environ.get("WRDS_DATA", HERE.parent.parent / "data"))   # the WRDS export (README.md)
GS = "GS5"          # the paper's GS: c = .5, the value Gerber et al. (2022) typically set (authors' decision 2026-11-27)
START = {"SP": "1957-03-01", "EU": "1999-01-04", "KR": "1994-06-01"}
# S&P: the CRSP member list widens from the 90-stock index to 500 names on 1957-03-01, the launch of the S&P 500
# (authors' decision 2026-11-27; was 1959-01-01 with no recorded reason)
# first return used by the panels (the market series of the burst days uses everything). KOSPI 200 membership before
# 2002 is incomplete (about 115 of 200 names), so its windows start there.
PANEL_START = {"SP": None, "EU": None, "KR": "2002-02-01"}
# Compustat data end on 2026-11-25, so November 2026 would be a partial holding month: end at the last full one
# (authors' decision 2026-11-27). CRSP ends in December 2025.
PANEL_END = {"SP": None, "EU": "2026-10-31", "KR": "2026-10-31"}


def trim_panel(tag):
    """Drop the holding months after PANEL_END from a panel's saved files. Equivalent to building on data that end at
    PANEL_END, because a window's type and estimates use data up to its end only. Holding-day files (*_daily.csv) keep
    days up to PANEL_END; window-end files keep windows that end before the last held month. Lines are filtered as
    text, so the kept rows are unchanged."""
    end = pd.Timestamp(PANEL_END[tag[1:3]])
    for f in sorted(adv.OUT.glob(f"adv_{tag}_*.csv")):
        cut = end if f.name.endswith("_daily.csv") else end.replace(day=1) - pd.Timedelta(days=1)
        lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
        keep = lines[:1] + [s for s in lines[1:] if s[:10] <= cut.strftime("%Y-%m-%d")]
        f.write_text("".join(keep), encoding="utf-8")
        print(f"{f.name}: kept {len(keep) - 1} of {len(lines) - 1} rows (through {cut.date()})")


def membership(idx, ids, spells):
    """spells: (id, from, thru) with thru inclusive and NaN = still a member -> bool frame days x ids."""
    M = pd.DataFrame(False, idx, ids)
    for i, a, b in spells.itertuples(index=False):
        if i in M:
            M.loc[a:(b if pd.notna(b) else None), i] = True
    return M


def crsp():
    sp = pd.read_csv(RAW / "sp500_crsp_full/membership_daily.csv.gz", parse_dates=["mbrstartdt", "mbrenddt"])
    sp = sp[sp.mbrenddt >= START["SP"]][["permno", "mbrstartdt", "mbrenddt"]]
    keep = set(sp.permno)
    d = pd.concat([x[x.permno.isin(keep)] for y in range(int(START["SP"][:4]), 2026) for x in
                   [pd.read_csv(RAW / f"sp500_crsp_full/daily/{y}.csv.gz", usecols=["permno", "dlycaldt", "dlyret"])]])
    R = d.pivot(index="dlycaldt", columns="permno", values="dlyret")
    R.index = pd.to_datetime(R.index)
    R = R.fillna(0.0).where(R.ffill(limit=5).notna() & R.bfill().notna())   # gaps <= 5 days: zero return
    return R.loc[START["SP"]:], sp


def compustat(mk):
    root = glob.glob(str(RAW / f"{'eurostoxx50' if mk == 'EU' else 'kospi200'}_compustat_full_csv/*"))[0]
    cols = ["gvkey", "iid", "datadate", "prccd", "ajexdi", "trfd", "qunit", "curcdd"]
    d = pd.concat([pd.read_csv(f, usecols=cols) for f in glob.glob(root + "/daily/*/*.csv.gz")], ignore_index=True)
    d["datadate"] = pd.to_datetime(d.datadate)
    d = d[(d.datadate >= START[mk]) & (d.datadate <= "2026-11-25") & (d.prccd > 0)]
    d = d[d.curcdd == {"EU": "EUR", "KR": "KRW"}[mk]]
    d["id"] = d.gvkey.astype(str) + "_" + d.iid
    d["p"] = d.prccd / d.qunit.fillna(1) / d.ajexdi * d.trfd.fillna(1)       # total-return price
    px = d.pivot(index="datadate", columns="id", values="p")
    px = px[(px.index.dayofweek < 5) | (px.index.year < 1999)]
    # holidays carried in the file: days on which most priced names do not move at all
    moved = px.ffill(limit=5).pct_change(fill_method=None)
    px = px[~((moved == 0).sum(1) > .8 * moved.notna().sum(1))]
    px = px.ffill(limit=5).where(px.bfill().notna())
    R = px.pct_change(fill_method=None).iloc[1:]
    if mk == "KR":                              # daily price limit is 15% / 30%: larger moves are adjustment errors
        R = R.mask(R.abs() > .35, 0.0)
    sp = pd.read_csv(root + ("/membership_history_provisional.csv.gz" if mk == "EU" else "/membership_history.csv.gz"), parse_dates=["from", "thru"])
    sp["id"] = sp.gvkey.astype(str) + "_" + sp.iid
    return R, sp[["id", "from", "thru"]]


def prep(mks=("SP", "EU", "KR")):
    for mk in mks:
        R, sp = crsp() if mk == "SP" else compustat(mk)
        sp = sp.copy()
        sp.columns = ["id", "a", "b"]
        M = membership(R.index, R.columns, sp)
        first = M.index[M.any(axis=1)][0]
        M.loc[:first] = M.loc[first].values              # before the first record (burn-in only): first member list
        R = R.loc[:, M.any()]
        M = M[R.columns]
        pd.to_pickle((R, M), HERE / f"data/wrds_{mk}.pkl")
        mem = R.where(M)
        y = R.index.year
        print(f"\n{mk}: {R.shape[1]} ids, {R.index[0].date()}..{R.index[-1].date()}, membership from {first.date()}")
        print(pd.DataFrame({"days": pd.Series(1, R.index).groupby(y).sum(), "members": M.sum(1).groupby(y).mean(),
                            "priced": mem.notna().sum(1).groupby(y).mean(), "max|r|": mem.abs().max(1).groupby(y).max(),
                            "ew vol %": mem.mean(axis=1).groupby(y).std() * np.sqrt(252) * 100,
                            "zero share": (mem == 0).sum(1).groupby(y).sum() / mem.notna().sum(1).groupby(y).sum()}
                           ).iloc[::3].round(3).to_string())


def market(mk, _cache={}):
    """Equal-weighted return of the day's priced members."""
    if mk not in _cache:
        R, M = pd.read_pickle(HERE / f"data/wrds_{mk}.pkl")
        R, M = R.loc[:PANEL_END[mk]], M.loc[:PANEL_END[mk]]
        _cache[mk] = R, M, R.where(M).mean(axis=1).fillna(0.0)
    return _cache[mk]


_orig_bd = adv._market_bd


def _market_bd(tag, lam, thr, base, _cache={}):
    if not tag.startswith("W"):
        return _orig_bd(tag, lam, thr, base)
    k = (tag[1:3], lam, thr, base)
    if k not in _cache:
        _cache[k] = adv.burst_days(market(tag[1:3])[2], lam, thr, base=base)
    return _cache[k]


adv._market_bd = _market_bd


def picker(R, M, mk, n, seed, score=None, win=adv.WIN):
    """As adv.pit_pick, but eligibility looks at the estimation window only (a name that stops trading in the holding
    month stays and earns 0 afterwards; CRSP returns include the delisting return). CRSP needs no bad-tick filter.
    score (days x names, aligned with R): take the n eligible names with the highest score at the window end instead of
    a random draw. win: length of the estimation window the eligibility looks at."""
    rng = np.random.default_rng(seed)
    Rv, Mv = R.values, M.values

    def pick(e, e1):
        Y = Rv[e - win + 1:e + 1]
        run, top = np.zeros(Y.shape[1]), np.zeros(Y.shape[1])
        for z in Y == 0:
            run = (run + 1) * z
            top = np.maximum(top, run)
        ok = Mv[e] & ~np.isnan(Y).any(0) & (top < 20) & ((Y == 0).mean(0) < .5)
        if mk != "SP":
            ok &= ~bad_data(pd.DataFrame(Y)).values
        el = np.flatnonzero(ok)
        k = len(el) if n is None else min(n, len(el)) if score is not None else n   # top-N: all eligible if fewer
        assert len(el) >= k >= 15, f"{R.index[e].date()}: {len(el)} eligible"
        x = {"n_elig": len(el), "n_mem": int(Mv[e].sum())}
        if score is not None:
            s = np.nan_to_num(score[e, el], nan=-np.inf)
            return np.sort(el[np.argsort(-s, kind="stable")[:k]]), x
        return np.sort(rng.choice(el, k, replace=False)), x
    return pick


def prep_size(mks=("SP", "KR")):
    """Market value and dollar volume (days x names, float32) for the top-N panels -> data/wrds_<mk>_size.pkl.
    CRSP: dlycap, dlyprcvol (price x volume). Compustat KOSPI: cshoc x prccd, cshtrd x prccd (KRW)."""
    if "SP" in mks:
        _prep_size_sp()
    if "KR" in mks:
        _prep_size_kr()
    for mk in mks:
        S = pd.read_pickle(HERE / f"data/wrds_{mk}_size.pkl")
        R, M = pd.read_pickle(HERE / f"data/wrds_{mk}.pkl")
        print(mk, {k: f"{(v.notna() & M).sum().sum() / M.sum().sum():.3f} of member-days priced" for k, v in S.items()})


def _prep_size_sp():
    R, _ = pd.read_pickle(HERE / "data/wrds_SP.pkl")
    keep, out = set(R.columns), {"mcap": [], "dvol": []}
    for y in range(R.index[0].year, R.index[-1].year + 1):
        d = pd.read_csv(RAW / f"sp500_crsp_full/daily/{y}.csv.gz", usecols=["permno", "dlycaldt", "dlycap", "dlyprcvol"])
        d = d[d.permno.isin(keep)]
        for k, c in (("mcap", "dlycap"), ("dvol", "dlyprcvol")):
            out[k].append(d.pivot(index="dlycaldt", columns="permno", values=c).astype("float32"))
    S = {k: pd.concat(v).rename(index=pd.Timestamp).reindex(index=R.index, columns=R.columns) for k, v in out.items()}
    pd.to_pickle(S, HERE / "data/wrds_SP_size.pkl")


def _prep_size_kr():
    R, _ = pd.read_pickle(HERE / "data/wrds_KR.pkl")
    root = glob.glob(str(RAW / "kospi200_compustat_full_csv/*"))[0]
    d = pd.concat([pd.read_csv(f, usecols=["gvkey", "iid", "datadate", "prccd", "cshoc", "cshtrd", "curcdd"])
                   for f in glob.glob(root + "/daily/*/*.csv.gz")], ignore_index=True)
    d = d[(d.curcdd == "KRW") & (d.prccd > 0)].assign(id=lambda x: x.gvkey.astype(str) + "_" + x.iid,
                                                      datadate=lambda x: pd.to_datetime(x.datadate))
    S = {k: d.assign(v=d.prccd * d[c]).pivot(index="datadate", columns="id", values="v").astype("float32")
              .reindex(index=R.index, columns=R.columns) for k, c in (("mcap", "cshoc"), ("dvol", "cshtrd"))}
    pd.to_pickle(S, HERE / "data/wrds_KR_size.pkl")


def top_score(mk, kind, _cache={}):
    """Ranking score known at each day: market value (last value within 5 days), or the median daily dollar volume over
    the trailing 252 days (at least 126 observed), so a burst moves it less than a short average would."""
    if (mk, kind) not in _cache:
        v = pd.read_pickle(HERE / f"data/wrds_{mk}_size.pkl")[kind].astype(float)
        _cache[mk, kind] = v.ffill(limit=5) if kind == "mcap" else v.rolling(adv.WIN, min_periods=126).median()
    return _cache[mk, kind]


def universe(tag, win=adv.WIN):
    """(daily returns with gaps as 0, monthly picker or None) for a panel tag: W{SP,KR}_n{N}s{seed} (random draw),
    W{SP,KR}_{mcap,dvol}{N} (top N by market value or dollar volume), WEU (all eligible members), or the paper's
    survivor panels SPe_* and ESTX50Le (fixed universe, panels.txt)."""
    if tag.startswith("W"):
        mk, rest = tag[1:3], tag[4:]
        R, M, _ = market(mk)
        R, M = R.loc[PANEL_START[mk]:PANEL_END[mk]], M.loc[PANEL_START[mk]:PANEL_END[mk]]
        if rest[:4] in ("mcap", "dvol"):
            sc = top_score(mk, rest[:4]).reindex(index=R.index, columns=R.columns).values
            return R.fillna(0.0), picker(R, M, mk, int(rest[4:]), 0, sc, win)
        n, seed = (None, 0) if not rest else map(int, rest[1:].split("s"))
        return R.fillna(0.0), picker(R, M, mk, n, seed, win=win)
    path, kw, _ = adv.MARKETS["SP" if tag.startswith("SPe") else "ESTX"]
    F = adv.load(path, **kw)
    if "_n" in tag:
        n, seed = map(int, tag.split("_n")[1].split("s"))
        F = F.sample(n=n, axis=1, random_state=seed)
    return F, None


def build(tag):
    F, pick = universe(tag)
    adv.build(F, tag, pick=pick)


def turnover(tag):
    """Rebuilds HC, LW and GS (the paper's threshold) on the same monthly draws as build() (returns checked against
    adv_{tag}_daily.csv) and records per rebalance date the one-way turnover sum_i |w_t - w_{t-1}| of each and of the
    switch (GS after an aged-burst window, LW otherwise; names outside the month's universe at 0, so with a re-drawn
    subset it is mostly the redraw), and D = |w_GS - w_LW|_1. Entering or leaving GS adds at most D (of that month, or of the last GS month)
    to LW's turnover (triangle inequality); sw_extra is that bound. -> adv_{tag}_wto.csv."""
    F, pick = universe(tag)
    idx, Rv = F.index, F.values
    ends = [idx.get_loc(d) for d in F.groupby(idx.to_period("M")).tail(1).index]
    ends = [e for e in ends if e >= adv.WIN - 1]
    wt = adv.window_types(_market_bd(tag, .94, 1.65, "trailing"), idx[ends])
    aged = wt.type.eq("aged")
    ref = pd.read_csv(adv.OUT / f"adv_{tag}_daily.csv", index_col=0, parse_dates=True)
    fr = adv.OUT / f"adv_{tag}_fr_daily.csv"                    # CFlw (Section 4.4, Table 3 Panel B; 2026-11-28)
    if fr.exists():
        ref = ref.join(pd.read_csv(fr, index_col=0, parse_dates=True)[["CFlw"]])
    comp = adv.OUT / f"adv_{tag}_comp_daily.csv"                # NL and DCC-NL (Section 4.4, Table 3, Table C.1; 2026-11-29)
    if comp.exists():
        ref = ref.join(pd.read_csv(comp, index_col=0, parse_dates=True)[["NL", "DCC"]])
    rows, prev, err, a0, d0 = [], {}, 0.0, False, 0.0
    for e, e1 in zip(ends[:-1], ends[1:]):
        cols = pick(e, e1)[0] if pick else slice(None)
        X = Rv[e - adv.WIN + 1:e + 1, cols]
        sd = X.std(0, ddof=1)
        Cl, dl = adv.cov2corr(adv.lw_cc(X)[0]), wt.delta.get(idx[e], np.nan)
        W = {}
        for k, c in (("HC", np.corrcoef(X.T)), ("LWcc", Cl), (GS, adv.m.gerber_corr(X, int(GS[2:]) / 10)),
                     ("CFlw", cf_corr(Cl, dl) if dl == dl else Cl),        # unclassified windows: LW
                     ("NL", adv.cov2corr(adv.qis((X - X.mean(0)) / sd))), ("DCC", adv.dcc_nl(X)[0])):   # as build_comp
            W[k] = np.zeros(F.shape[1])
            W[k][cols] = adv.m.gmv(np.outer(sd, sd) * adv.m.psd_repair(c)[0])
            if k in ref:
                v = ref[k].reindex(idx[e + 1:e1 + 1]).values
                ok = ~np.isnan(v)
                if ok.any():
                    err = max(err, np.abs((Rv[e + 1:e1 + 1] @ W[k])[ok] - v[ok]).max())
        a = bool(aged.get(idx[e], False))
        W["switch"] = W[GS if a else "LWcc"]
        D = np.abs(W[GS] - W["LWcc"]).sum()
        rows.append({"date": idx[e], **{k: np.abs(w - prev[k]).sum() if prev else np.nan for k, w in W.items()}, "D": D,
                     "sw_extra": D * (a and not a0) + d0 * (a0 and not a) if prev else np.nan, "aged": a})
        prev, a0, d0 = W, a, D
    assert err < 1e-10, f"rebuilt returns differ from adv_{tag}_daily.csv by {err:.1e}"
    pd.DataFrame(rows).set_index("date").to_csv(adv.OUT / f"adv_{tag}_wto.csv")
    print(f"done wto {tag}: months={len(rows)}, max |rebuilt - stored| = {err:.1e}")


def metrics(y):
    """Risk metrics of a daily return series (rf = 0): annualized %, daily CVaR95 %, worst calendar month %."""
    mo = (1 + y).groupby(y.index.to_period("M")).prod() - 1
    nav, dn = (1 + y).cumprod(), np.sqrt((np.minimum(y, 0) ** 2).mean())
    return {"ret %": 25200 * y.mean(), "vol %": 100 * np.sqrt(252) * y.std(), "downside %": 100 * np.sqrt(252) * dn,
            "CVaR95 %": -100 * y[y <= y.quantile(.05)].mean(), "worst mo %": 100 * mo.min(),
            "maxDD %": 100 * (nav / nav.cummax() - 1).min(), "Sharpe": np.sqrt(252) * y.mean() / y.std(),
            "Sortino": np.sqrt(252) * y.mean() / dn}


def perf(G=None, TC=10e-4, fig=False):
    """Long-only GMV of HC, LW, GS and the switch over the holding months of aged-burst windows (concatenated, so
    maxDD runs across them) and over all classified months. Each subset is one investor: metrics per subset, averaged
    over the group. var cut = 100 (1 - E r_X^2 / E r_LW^2) on subset-averaged daily squares, NW t (lag 21).
    Turnover (EuroStoxx and the top-N panels, which are not re-drawn at random) is at entry into the months. Switching cost: the sw_extra bound
    of turnover() at TC per unit, % per year of classified months. fig: also Figure C.1 (_figure_switch), three groups."""
    R, A = {}, {}
    for name, tags in (G or groups()).items():
        S, SQ, X = {}, {}, []
        for t in tags:
            r = pd.read_csv(adv.OUT / f"adv_{t}_daily.csv", index_col=0, parse_dates=True)[["HC", "LWcc", GS]].join(
                pd.read_csv(adv.OUT / f"adv_{t}_fr_daily.csv", index_col=0, parse_dates=True)[["CFlw"]]).join(
                pd.read_csv(adv.OUT / f"adv_{t}_comp_daily.csv", index_col=0, parse_dates=True)[["NL", "DCC"]])
            # NL and DCC-NL: Section 4.4, Table 3 and Table C.1 (authors' decision 2026-11-29)
            to = pd.read_csv(adv.OUT / f"adv_{t}_wto.csv", index_col=0, parse_dates=True)
            g = pd.read_csv(adv.OUT / f"adv_{t}_regime.csv", index_col=0, parse_dates=True)
            wt = adv.window_types(_market_bd(t, .94, 1.65, "trailing"), g.index).type
            assert (to.aged.reindex(wt.index) == (wt == "aged")).all(), "wto and regime window types differ"
            to = to.reindex(wt.index)
            wt.index = to.index = wt.index.to_period("M") + 1                # window end -> holding month
            ty = wt.reindex(r.index.to_period("M")).values
            r, ty = r[pd.notna(ty)], ty[pd.notna(ty)]
            r["switch"] = np.where(ty == "aged", r[GS], r.LWcc)
            X.append(to)
            for win, sel, tsel in (("aged", ty == "aged", wt == "aged"), ("all", np.ones(len(r), bool), wt.notna())):
                for k in r:
                    x = metrics(r.loc[sel, k])
                    x["turnover %"] = 100 * to.loc[tsel, k].mean() if t == "WEU" or t[4:8] in ("mcap", "dvol") else np.nan
                    S.setdefault((win, k), []).append(x)
                    SQ.setdefault((win, k), []).append(r.loc[sel, k] ** 2)
        out = pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in S.items()}).T
        out["var cut %"] = out["t"] = np.nan
        for (win, k) in S:
            sq = {j: sum(SQ[win, j]) / len(tags) for j in ("LWcc", k)}
            (mu,), (tt,) = adv.nw((sq["LWcc"] - sq[k]).values, L=21)
            out.loc[(win, k), ["var cut %", "t"]] = 100 * mu / sq["LWcc"].mean(), tt
        # net of costs at TC per unit of one-way turnover (Table C.1): annual cost = 12 TC turnover; break-even TC of the
        # switch against LW equates their net Sharpe ratios (authors' decision 2026-11-28)
        out["net Sharpe"] = (out["ret %"] - 12 * TC * out["turnover %"]) / out["vol %"]
        out["net Sortino"] = (out["ret %"] - 12 * TC * out["turnover %"]) / out["downside %"]
        be = {(k, win, r, s): (out.loc[(win, k), r] - out.loc[(win, "LWcc"), r]) / (12 * (
              out.loc[(win, k), "turnover %"] / out.loc[(win, k), s]
              - out.loc[(win, "LWcc"), "turnover %"] / out.loc[(win, "LWcc"), s]))
              for k in ("switch", "CFlw", "NL", "DCC") for win in ("aged", "all")
              for r, s in (("Sharpe", "vol %"), ("Sortino", "downside %"))}
        ex = pd.concat([x.sw_extra for x in X], axis=1).mean(axis=1)
        print(f"\n=== {name}: {len(X[0])} classified months, {int((X[0].aged == True).sum())} aged; switch enters or "
              f"leaves GS {12 * (ex > 0).mean():.2f} times a year, extra turnover <= {1200 * ex.mean():.1f}% a year, "
              f"cost <= {1200 * TC * ex.mean():.3f}% a year at {TC * 1e4:.0f} bp")
        for k in ("switch", "CFlw", "NL", "DCC"):
            print(f"break-even one-way cost of {k} against LW: " + ", ".join(
                  f"{r} {win} {1e4 * be[k, win, r, s]:.0f} bp" for (k_, win, r, s) in be if k_ == k)
                  + f"; net ratios at {TC * 1e4:.0f} bp")
            print(f"{k} turnover minus LW (pp a month, Table 3): " + ", ".join(
                  f"{win} {out.loc[(win, k), 'turnover %'] - out.loc[(win, 'LWcc'), 'turnover %']:.1f}" for win in ("aged", "all")))
            # Table 3 cost column (authors' decision 2026-11-29, replaces the Sharpe break-even, which mostly reflected
            # mean-return differences): annual cost of the extra turnover at TC per unit, % a year
            print(f"{k} extra cost at {TC * 1e4:.0f} bp (% a year, Table 3): " + ", ".join(
                  f"{win} {12 * TC * (out.loc[(win, k), 'turnover %'] - out.loc[(win, 'LWcc'), 'turnover %']):.3f}"
                  for win in ("aged", "all")))
        print(out.round(2).to_string())
        R[name] = pd.DataFrame({k: sum(SQ["all", k]) / len(tags) for k in ("LWcc", GS, "switch", "CFlw", "NL", "DCC")})
        A[name] = wt                                                     # window type by holding month
    if fig:
        print("\nFigure C.1 (out/Figure_switch.pdf): running variance cut vs LW; ends = 'all' var cut % above. "
              f"Months contributing most to the {GS} loss (% of the all-months variance cut, window type):")
        for name, sq in R.items():
            c = (100 * (sq.LWcc - sq[GS]) / sq.LWcc.sum()).groupby(sq.index.to_period("M")).sum()
            print(f"  [{name}] total {c.sum():+.2f}; " + ", ".join(f"{p} {v:+.2f} ({A[name][p]})" for p, v in c.nsmallest(3).items()))
        _figure_switch(R, A)


def fr_corr(Rh, dfr):
    """Forbes-Rigobon (2002) adjustment of a correlation matrix estimated on a window whose market variance was
    (1 + dfr) times today's: rho* = rho / sqrt(1 + dfr (1 - rho^2)). dfr > 0 (aged burst) lowers correlations,
    dfr < 0 (ongoing burst) raises them; dfr > -1 keeps |rho*| <= 1."""
    C = Rh / np.sqrt(1 + dfr * (1 - Rh**2))
    np.fill_diagonal(C, 1.0)
    return C


def cf_corr(C, delta):
    """Section 3 one-factor map (Corsetti et al. 2005): with idiosyncratic variances fixed, a market variance (1 + delta)
    times the window's turns correlation rho into rho (1 + delta) / (1 + delta rho). Applied only when delta < 0, so
    correlations are lowered after the window's volatility has passed and never raised."""
    if delta >= 0:
        return C
    D = C * (1 + delta) / (1 + delta * C)
    np.fill_diagonal(D, 1.0)
    return D


def build_fr(tag):
    """Pearson (FRhc) and LW (FRlw) correlations conditioned on the window's variance ratio: fr_corr with
    1 + dfr = window-average market variance / next-day forecast = 1 / (1 + delta), delta of window_types. Long-only
    GMV with the sample volatilities on the panel's own universe (WRDS draws, or the paper's survivor panels SPe_* /
    ESTX50Le); HC and LWcc are rebuilt and checked against adv_{tag}_daily.csv. Unclassified windows are skipped.
    -> adv_{tag}_fr_daily.csv."""
    F, pick = universe(tag)
    idx, Rv = F.index, F.values
    ends = [idx.get_loc(d) for d in F.groupby(idx.to_period("M")).tail(1).index]
    ends = [e for e in ends if e >= adv.WIN - 1]
    wt = adv.window_types(_market_bd(tag, .94, 1.65, "trailing"), idx[ends])
    ref = pd.read_csv(adv.OUT / f"adv_{tag}_daily.csv", index_col=0, parse_dates=True)
    out, err = [], 0.0
    for e, e1 in zip(ends[:-1], ends[1:]):
        cols = pick(e, e1)[0] if pick else slice(None)           # draw every month, as build() does
        if idx[e] not in wt.index:
            continue
        X, nxt = Rv[e - adv.WIN + 1:e + 1, cols], Rv[e + 1:e1 + 1, cols]
        sd = X.std(0, ddof=1)
        dfr = 1 / (1 + wt.delta[idx[e]]) - 1
        Rh, Cl = np.corrcoef(X.T), adv.cov2corr(adv.lw_cc(X)[0])
        W = {k: adv.m.gmv(np.outer(sd, sd) * adv.m.psd_repair(c)[0]) for k, c in
             (("HC", Rh), ("LWcc", Cl), ("FRhc", fr_corr(Rh, dfr)), ("FRlw", fr_corr(Cl, dfr)),
              ("CFlw", cf_corr(Cl, wt.delta[idx[e]])))}
        err = max(err, *(np.abs(nxt @ W[k] - ref[k].reindex(idx[e + 1:e1 + 1]).values).max() for k in ("HC", "LWcc")))
        out.append(pd.DataFrame({k: nxt @ W[k] for k in ("FRhc", "FRlw", "CFlw")}, index=idx[e + 1:e1 + 1]))
    assert err < 1e-10, f"rebuilt HC/LWcc returns differ from adv_{tag}_daily.csv by {err:.1e}"
    pd.concat(out).to_csv(adv.OUT / f"adv_{tag}_fr_daily.csv")
    print(f"done fr {tag}: months={len(out)}, max |rebuilt - stored| = {err:.1e}")


GSC = (.7, .9)                                                   # thresholds of Gerber et al. (2022) beyond .3/.5


def build_gsc(tag):
    """GS portfolios with c = .7 and .9 on the panel's own monthly universe; GS3 and GS5 are rebuilt and checked
    against adv_{tag}_daily.csv. -> adv_{tag}_gsc_daily.csv (holding-day returns) and adv_{tag}_gsc_regime.csv (mean
    off-diagonal correlation of each matrix by window end, for the band-aid g)."""
    F, pick = universe(tag)
    idx, Rv = F.index, F.values
    ends = [idx.get_loc(d) for d in F.groupby(idx.to_period("M")).tail(1).index]
    ends = [e for e in ends if e >= adv.WIN - 1]
    ref = pd.read_csv(adv.OUT / f"adv_{tag}_daily.csv", index_col=0, parse_dates=True)
    out, reg, err = [], [], 0.0
    for e, e1 in zip(ends[:-1], ends[1:]):
        cols = pick(e, e1)[0] if pick else slice(None)
        X, nxt = Rv[e - adv.WIN + 1:e + 1, cols], Rv[e + 1:e1 + 1, cols]
        sd = X.std(0, ddof=1)
        iu = np.triu_indices(X.shape[1], 1)
        Cs = {f"GS{int(round(10 * c))}": adv.m.psd_repair(adv.m.gerber_corr(X, c))[0] for c in (.3, .5) + GSC}
        W = {k: adv.m.gmv(np.outer(sd, sd) * C) for k, C in Cs.items()}
        err = max(err, *(np.abs(nxt @ W[k] - ref[k].reindex(idx[e + 1:e1 + 1]).values).max() for k in ("GS3", "GS5")))
        out.append(pd.DataFrame({k: nxt @ W[k] for k in W if k not in ("GS3", "GS5")}, index=idx[e + 1:e1 + 1]))
        reg.append(pd.Series({"cavg_" + k: C[iu].mean() for k, C in Cs.items() if k not in ("GS3", "GS5")}, name=idx[e]))
    assert err < 1e-10, f"rebuilt GS3/GS5 returns differ from adv_{tag}_daily.csv by {err:.1e}"
    pd.concat(out).to_csv(adv.OUT / f"adv_{tag}_gsc_daily.csv")
    pd.DataFrame(reg).to_csv(adv.OUT / f"adv_{tag}_gsc_regime.csv")
    print(f"done gsc {tag}: months={len(out)}, max |rebuilt - stored| = {err:.1e}")


_GMAP = []
def gs_map(R):
    """GS population map g(rho) (c = .5, bivariate normal) applied entrywise; odd in rho. The GS analogue of adv.mgs_map."""
    if not _GMAP:
        g = np.r_[np.arange(0, .99, .01), np.arange(.99, .9991, .001)]
        _GMAP.extend([np.r_[g, 1.0], np.r_[[adv.m.pop_gs(r, .5) for r in g], 1.0]])
    g, h = _GMAP
    return np.sign(R) * np.interp(np.abs(R), g, h)


def build_gp(tag):
    """GS map on Pearson (gP): gs_map applied to each Pearson correlation, so the shrinkage is what GS would give on
    normal data at the window's Pearson level, with no burst-specific counting (GS - gP isolates that part). Long-only
    GMV with the sample volatilities on the panel's own monthly universe; HC and mP are rebuilt and checked against
    adv_{tag}_daily.csv. -> adv_{tag}_gp_daily.csv and adv_{tag}_gp_regime.csv (mean off-diagonal correlation before
    the PSD repair, as adv.corr_set records it, and the smallest eigenvalue)."""
    F, pick = universe(tag)
    idx, Rv = F.index, F.values
    ends = [idx.get_loc(d) for d in F.groupby(idx.to_period("M")).tail(1).index]
    ends = [e for e in ends if e >= adv.WIN - 1]
    ref = pd.read_csv(adv.OUT / f"adv_{tag}_daily.csv", index_col=0, parse_dates=True)
    out, reg, err = [], [], 0.0
    for e, e1 in zip(ends[:-1], ends[1:]):
        cols = pick(e, e1)[0] if pick else slice(None)
        X, nxt = Rv[e - adv.WIN + 1:e + 1, cols], Rv[e + 1:e1 + 1, cols]
        sd = X.std(0, ddof=1)
        Rh = np.corrcoef(X.T)
        iu = np.triu_indices(len(sd), 1)
        Cs = {"HC": Rh, "mP": adv.mgs_map(Rh), "gP": gs_map(Rh)}
        W = {k: adv.m.gmv(np.outer(sd, sd) * adv.m.psd_repair(C)[0]) for k, C in Cs.items()}
        err = max(err, *(np.abs(nxt @ W[k] - ref[k].reindex(idx[e + 1:e1 + 1]).values).max() for k in ("HC", "mP")))
        out.append(pd.DataFrame({"gP": nxt @ W["gP"]}, index=idx[e + 1:e1 + 1]))
        reg.append(pd.Series({"cavg_gP": Cs["gP"][iu].mean(), "lmin_gP": np.linalg.eigvalsh(Cs["gP"])[0]}, name=idx[e]))
    assert err < 1e-10, f"rebuilt HC/mP returns differ from adv_{tag}_daily.csv by {err:.1e}"
    pd.concat(out).to_csv(adv.OUT / f"adv_{tag}_gp_daily.csv")
    pd.DataFrame(reg).to_csv(adv.OUT / f"adv_{tag}_gp_regime.csv")
    print(f"done gp {tag}: months={len(out)}, max |rebuilt - stored| = {err:.1e}")


def _type_table(r, g, wt, E):
    """r: holding-day returns; g: regime rows and wt: window types, both by window end. Per estimator in E: d vs LW by
    window type (NW t), band-aid g (LW mean window correlation minus the estimator's), slope of d on the next-month fall
    in correlation, and the switching rule (the estimator after aged-burst windows, LW otherwise) over all classified
    months. Returns (table, window type by holding month)."""
    g, wt = g.set_axis(g.index.to_period("M") + 1), wt.set_axis(wt.index.to_period("M") + 1)
    rv = (r[["LWcc"] + E] ** 2).groupby(r.index.to_period("M")).mean().reindex(wt.index).dropna()
    d, k, g = 100 * np.log(rv[["LWcc"]].values / rv[E]), wt.reindex(rv.index), g.reindex(rv.index)
    drop = g.rho_avg - g.rho_next
    cell = lambda x: "%+.2f (%.2f)" % tuple(v[0] for v in adv.nw(x.values))
    rows = {}
    for e in E:
        b, tt = adv.nw(d[e].values, drop.values[:, None])
        sw = d[e].where(k == "aged", 0.0)                       # switch: GS after aged bursts, LW otherwise
        rows[e] = {**{ty: cell(d.loc[k == ty, e]) for ty in ("aged", "ongoing", "none")}, "all": cell(d[e]),
                   "switch all": cell(sw), "g": f"{(g.cavg_LWcc - g['cavg_' + e]).mean():.3f}",
                   "slope": f"{b[1]:.1f} ({tt[1]:.1f})"}
    return pd.DataFrame(rows).T, k


def gsc_report(G=None):
    """GS with c = .3, .5, .7, .9 against LW on the decided sample (_type_table)."""
    E = ["GS3", "GS5"] + [f"GS{int(round(10 * c))}" for c in GSC]
    for name, tags in (G or MCAP).items():
        t = tags[0]
        r = pd.read_csv(adv.OUT / f"adv_{t}_daily.csv", index_col=0, parse_dates=True).join(
            pd.read_csv(adv.OUT / f"adv_{t}_gsc_daily.csv", index_col=0, parse_dates=True))
        g = pd.read_csv(adv.OUT / f"adv_{t}_regime.csv", index_col=0, parse_dates=True).join(
            pd.read_csv(adv.OUT / f"adv_{t}_gsc_regime.csv", index_col=0, parse_dates=True))
        tab, k = _type_table(r, g, adv.window_types(_market_bd(t, .94, 1.65, "trailing"), g.index).type, E)
        print(f"\n=== {name}: d vs LW, mean (NW t); months aged/ongoing/none "
              + " / ".join(str((k == ty).sum()) for ty in ("aged", "ongoing", "none")))
        print(tab.to_string())


WINS = (126, 504)       # estimation-window lengths beside the paper's 252 (robustness, 2026-12-01; log only)


def build_win(tag, T, months=None):
    """LW (constant-correlation target) and GS on a T-day estimation window, the universe picked as eligible over those
    T days, as adv.build computes them. Returns (holding-day returns, regime rows by window end: rho_avg, rho_next and
    the mean off-diagonal correlation of each matrix). The burst days keep their 252-day baseline; win_report takes the
    window type over the same T days. months: stop after that many windows (the T = 252 check)."""
    F, pick = universe(tag, T)
    idx, Rv = F.index, F.values
    ends = [idx.get_loc(d) for d in F.groupby(idx.to_period("M")).tail(1).index]
    ends = [e for e in ends if e >= T - 1]
    out, reg = [], []
    for e, e1 in list(zip(ends[:-1], ends[1:]))[:months]:
        cols = pick(e, e1)[0]
        X, nxt = Rv[e - T + 1:e + 1, cols], Rv[e + 1:e1 + 1, cols]
        sd = X.std(0, ddof=1)
        iu = np.triu_indices(X.shape[1], 1)
        Cs = {"LWcc": adv.cov2corr(adv.lw_cc(X)[0]), GS: adv.m.gerber_corr(X, .5)}
        out.append(pd.DataFrame({k: nxt @ adv.m.gmv(np.outer(sd, sd) * adv.m.psd_repair(C)[0]) for k, C in Cs.items()},
                                index=idx[e + 1:e1 + 1]))
        reg.append(pd.Series({"rho_avg": np.corrcoef(X.T)[iu].mean(),
                              "rho_next": np.nanmean(np.corrcoef(nxt.T)[iu]) if len(nxt) >= 10 else np.nan,
                              **{"cavg_" + k: C[iu].mean() for k, C in Cs.items()}}, name=idx[e]))
    g = pd.DataFrame(reg)
    g.index.name = "date"
    return pd.concat(out), g


def win_report(G=None):
    """GS against LW on 126-, 252- and 504-day estimation windows (_type_table; files of the win command). Window type
    over the paper's 252 days (the paper's labels, only the estimation window changes) and, as a second row, over the
    same T days as the estimation window. Months: those of the 252-day panel (Table 1), so only the window changes; the
    KOSPI 200 with 504 days starts a year later, as its windows cannot begin before PANEL_START (2026-12-01)."""
    for name, tags in (G or MCAP).items():
        bd, rows = _market_bd(tags[0], .94, 1.65, "trailing"), {}
        main = adv.window_types(bd, pd.read_csv(adv.OUT / f"adv_{tags[0]}_regime.csv", index_col=0,
                                                parse_dates=True).index).type.dropna().index   # classified 252-day ends
        for T in sorted(WINS + (adv.WIN,)):
            f = adv.OUT / (f"adv_{tags[0]}" + ("" if T == adv.WIN else f"_w{T}"))
            r = pd.read_csv(f"{f}_daily.csv", index_col=0, parse_dates=True)
            g = pd.read_csv(f"{f}_regime.csv", index_col=0, parse_dates=True)
            g = g[g.index.isin(main)]
            for L in sorted({adv.WIN, T}):
                tab, k = _type_table(r, g, adv.window_types(bd, g.index, T=L).type, [GS])
                rows[T, L] = {**tab.loc[GS], **{"n " + ty: (k == ty).sum() for ty in ("aged", "ongoing", "none")},
                              "from": str(k.index[0])}
        print(f"\n=== {name}: {GS} vs LW by estimation-window length T (days); type over: days the window type looks at")
        print(pd.DataFrame(rows).T.rename_axis(["T", "type over"]).to_string())


SURV = {f"survivor S&P {n}": [f"SPe_n{n}s{i}" for i in range(10)] for n in (100, 50, 30)} | {"survivor EuroStoxx": ["ESTX50Le"]}


def fr_report(ests=("HC", "mP", "HCdv", "FRhc", "FRlw", "DCC", "GS3"), G=None):
    """d = 100 log(RV_LW/RV_X) by window type (classified months), averaged over a group's panels, NW t (lag 3).
    FR1 = FRlw when the window was more volatile than now (delta < 0), LW otherwise.
    DCC (DCC-NL correlation) exists for the survivor panels only (adv.py comp)."""
    for name, tags in (G or {**groups(), **SURV}).items():
        D, K = [], None
        for t in tags:
            r = pd.read_csv(adv.OUT / f"adv_{t}_daily.csv", index_col=0, parse_dates=True).join(
                pd.read_csv(adv.OUT / f"adv_{t}_fr_daily.csv", index_col=0, parse_dates=True))
            if (adv.OUT / f"adv_{t}_comp_daily.csv").exists():
                r = r.join(pd.read_csv(adv.OUT / f"adv_{t}_comp_daily.csv", index_col=0, parse_dates=True))
            g = pd.read_csv(adv.OUT / f"adv_{t}_regime.csv", index_col=0, parse_dates=True)
            wt = adv.window_types(_market_bd(t, .94, 1.65, "trailing"), g.index)
            wt.index = wt.index.to_period("M") + 1
            lo = (wt.delta < 0).reindex(r.index.to_period("M")).values == True   # one-sided FR: lower only
            r["FR1"] = np.where(lo, r.FRlw, r.LWcc)
            wt = wt.type
            cols = ["LWcc"] + [e for e in ests if e in r]
            rv = (r[cols] ** 2).groupby(r.index.to_period("M")).mean().reindex(wt.index).dropna()
            D.append(100 * np.log(rv[["LWcc"]].values / rv[cols[1:]]))
            K = wt.reindex(rv.index)
        d = sum(D) / len(D)
        cell = lambda x: "%+.1f (%.1f)" % tuple(v[0] for v in adv.nw(x.values))
        tab = pd.DataFrame({ty: {e: cell(d.loc[K == ty, e]) for e in d} for ty in ("aged", "ongoing", "none")} |
                           {"all": {e: cell(d[e]) for e in d}})
        print(f"\n=== {name}: d vs LW, mean (NW t); months aged/ongoing/none "
              + " / ".join(str((K == ty).sum()) for ty in ("aged", "ongoing", "none")))
        print(tab.to_string())


MCAP = {f"{lab} top-{n} mcap": [f"W{mk}_mcap{n}"] for mk, lab in (("SP", "CRSP S&P"), ("KR", "KOSPI"))
        for n in (100,)} | {"EuroStoxx PIT": ["WEU"]}   # decided design (2026-11-27); N = 30, 50, 200 were tried (not in the paper)
TOP = {f"{lab} top-100 {k}": [f"W{mk}_{k}100"] for mk, lab in (("SP", "CRSP S&P"), ("KR", "KOSPI")) for k in ("mcap", "dvol")}
RAND100 = {f"{lab} random 100": [f"W{mk}_n100s{i}" for i in range(10)] for mk, lab in (("SP", "CRSP S&P"), ("KR", "KOSPI"))}


def rand_report():
    """Appendix B (authors' decisions 2026-11-27/28): 100 names drawn at random each month from the eligible members, as
    Ledoit and Wolf (2017) do, 10 draws averaged into one monthly d series. GS, MGS and the delta-corrected LW against LW by window type,
    NW t to three decimals (the table rounds it to one and sets the stars from it). Window types depend on the market only, so the holding
    months must match the top-100 panel of the same market."""
    for (name, tags), top in zip(RAND100.items(), ("WSP_mcap100", "WKR_mcap100")):
        _, d, k = bt.group_d(tags, (GS, "MGS", "CFlw"), "LWcc")
        _, _, k0 = bt.group_d([top], (GS,), "LWcc")
        assert k.equals(k0), f"{name}: window types differ from {top}"
        print(f"\n[{name}] holding months {d.index[0]} to {d.index[-1]}; aged/ongoing/none/all "
              + "/".join(str(n) for n in [(k == ty).sum() for ty in bt.TYPES] + [len(k)]))
        for e in (GS, "MGS", "CFlw"):
            cells = []
            for ty in (*bt.TYPES, "all"):
                (mu,), (t,) = adv.nw((d[e] if ty == "all" else d.loc[k == ty, e]).values)
                cells.append(f"{ty} {mu:+.1f} ({t:.3f})")
            print(f"  {e:4s} " + ", ".join(cells))


def bench_report(G=None):
    """Record (Table 1 Panels D and E were tried and rolled back, authors, 2026-11-29): GS against nonlinear shrinkage (NL) and DCC-NL in place of
    LW, d = 100 log(RV_bench / RV_GS) by window type, NW t to three decimals (the table rounds it to one and sets the
    stars from it). Months must match Table 1."""
    for name, tags in (G or MCAP).items():
        _, _, k0 = bt.group_d(tags, (GS,), "LWcc")
        for bench in ("NL", "DCC"):
            _, d, k = bt.group_d(tags, (GS,), bench)
            assert k.equals(k0), f"{name}: months against {bench} differ from Table 1"
            cells = []
            for ty in (*bt.TYPES, "all"):
                (mu,), (t,) = adv.nw((d[GS] if ty == "all" else d.loc[k == ty, GS]).values)
                cells.append(f"{ty} {mu:+.1f} ({t:.3f})")
            print(f"[{name}] {GS} vs {bench}, {len(d)} months: " + ", ".join(cells))


def top_report():
    """Top-100 panels by market value and by dollar volume, next to the random-subset groups: window-type tables and
    inference (as report), universe statistics, Forbes-Rigobon rebuilds and risk performance with measured turnover."""
    G = {k: v for k, v in groups().items() if k.split()[-1] == "100" and not k.startswith("Euro")} | TOP
    ests = ("HC", "LWcc", "GS3", "GS5", "MGS")
    bt.GROUPS = G
    print("######## d by window type (bench LWcc)")
    bt.main(bench="LWcc", ests=ests)
    print("\n######## inference")
    bt.infer()
    print("\n######## universe: names per month, eligible names, mean window correlation, LW turnover (top-N only)")
    for name, tags in G.items():
        g = pd.concat([pd.read_csv(adv.OUT / f"adv_{t}_regime.csv", index_col=0, parse_dates=True)[["N", "rho_avg", "n_elig"]]
                       for t in tags]).groupby(level=0).mean()
        to = pd.read_csv(adv.OUT / f"adv_{tags[0]}_wto.csv", index_col=0, parse_dates=True) if tags[0][4:8] in ("mcap", "dvol") else None
        print(f"{name:22s} N {g.N.mean():.0f}, eligible {g.n_elig.mean():.0f}, mean corr {g.rho_avg.mean():.3f}"
              + (f", LW turnover {100 * to.LWcc.mean():.1f}%/month" if to is not None else ""))
    print("\n######## Forbes-Rigobon rebuilds (d vs LW)")
    fr_report(ests=("HC", "FRlw", "GS3"), G=G)
    print("\n######## risk performance")
    perf(G)


E13 = ["HC", "Ktau", "iMGS", "HCdv", "HCw", "LWi", "mP", "gP", "MGSb", "MGS", "Q", "GS3m", "GS3", "GS5", "GS7", "GS9"]
E6 = ["HC", "Ktau", "mP", "MGS", "gP", "GS5", "GS7", "GS9"]        # the paper's band-aid table (decided 2026-11-27; gP added 2026-11-30)


def _regime(tags):
    """Window variables by holding month, averaged over a group's panels."""
    def one(t):
        g = pd.read_csv(adv.OUT / f"adv_{t}_regime.csv", index_col=0, parse_dates=True)
        for x in ("gsc", "gp"):                                       # GS with c = .7, .9 (build_gsc); gP (build_gp)
            f = adv.OUT / f"adv_{t}_{x}_regime.csv"
            if f.exists():
                g = g.join(pd.read_csv(f, index_col=0, parse_dates=True))
        return g
    g = sum(one(t) for t in tags) / len(tags)
    g.index = g.index.to_period("M") + 1
    return g


def paper_extra(G=None):
    """Manuscript numbers beyond report / fr_report / perf, on the decided sample (MCAP). d = 100 log(RV_LW/RV_X),
    NW t (lag 3); drop = window mean Pearson correlation - next-month correlation.
    1. GS and MGS by window type under other burst definitions; 'no burst, delta < 0' = calm windows above the forecast.
    2. Burst days on the pre-specified shocks (adv.EVENTS); never reads portfolio outcomes. Detection accuracy in the
       simulated markets does not depend on the market and is adv_results.log section 21.
    3. Band-aid size g = LW mean window correlation - the estimator's, and the slope of d on drop (Proposition 1(a):
       slope = kappa g, so corr(g, slope) across estimators).
    4. GS band-aid next to the one-factor correction of LW (cf_corr applied to the window-mean LW correlation).
    5. Correlation level against its fall (GS, all classified months; level = percentile of the window mean).
    6. Figure: mean d of GS, MGS and the delta-corrected LW by bins of drop, one panel each -> out/Figure_drop.pdf."""
    G = G or MCAP
    cell = lambda m, t, n: f"{m:+.1f} ({t:.1f}) n{int(n)}"
    print("######## 1. window types under other burst definitions (vs LW)")
    specs = (("baseline", {}), ("base expanding", dict(base="expanding")), ("thr 1.28", dict(thr=1.28)),
             ("thr 1.96", dict(thr=1.96)), ("lam 0.97", dict(lam=.97)))
    for est in (GS, "MGS"):
        rows = {}
        for lab, kw in specs:
            for name, tags in G.items():
                c = adv.burst_state(tags, est=est, bench="LWcc", **kw)[0]
                rows[(lab, name)] = {k: cell(*c.loc[k, ["mean", "t", "months"]]) for k in c.index}
        print(f"\n[{est}]\n" + pd.DataFrame(rows).T.to_string())
    print("\n######## 2. burst days on the pre-specified shocks (trailing baseline, z > 1.65)")
    for name, tags in G.items():
        bd = _market_bd(tags[0], .94, 1.65, "trailing")
        ok = bd.z.notna()
        ev = [(mo, nm, bool(s.burst.any()), round(s.z.max(), 2)) for mo, nm in adv.EVENTS.items()
              for s in [bd[bd.index.to_period("M") == mo]] if s.z.notna().any()]
        wt = adv.window_types(bd, pd.read_csv(adv.OUT / f"adv_{tags[0]}_regime.csv", index_col=0, parse_dates=True).index)
        print(f"\n[{name}] burst days {bd.burst[ok].mean():.1%} of {ok.sum()} classified days from {bd.index[ok][0].date()}; "
              f"shocks with a burst day {sum(e[2] for e in ev)} of {len(ev)}")
        print(pd.DataFrame(ev, columns=["month", "event", "burst day", "max z"]).to_string(index=False))
        print(wt.groupby("type").agg(windows=("delta", "size"), delta=("delta", "mean")).round(3).to_string())
    print("\n######## 3. band-aid size g and the slope of d on drop, all classified months")
    X = {}
    for name, tags in G.items():
        _, d, k = bt.group_d(tags, E13, "LWcc")
        g = _regime(tags).reindex(d.index)
        drop = g.rho_avg - g.rho_next
        ok = drop.notna()
        rows = {}
        for e in E13:
            b, t = adv.nw(d.loc[ok, e].values, drop[ok].values[:, None])
            rows[e] = {"g": (g.cavg_LWcc - g["cavg_" + e])[ok].mean(),
                       **{ty: d.loc[ok & (k == ty), e].mean() for ty in ("aged", "ongoing", "none")}, "slope": b[1], "t": t[1]}
        tab = pd.DataFrame(rows).T.sort_values("g")
        tab["slope/g"] = (tab.slope / tab.g).where(tab.g > .03)          # kappa_bar, where the band-aid is visible
        t6 = tab.loc[[e for e in tab.index if e in E6]]
        print(f"\n[{name}] {ok.sum()} months, holding months {d.index[ok][0]} to {d.index[ok][-1]}; corr(g, slope) across the paper's {len(E6)} estimators "
              f"{np.corrcoef(t6.g, t6.slope)[0, 1]:+.2f}, across all {len(E13)} {np.corrcoef(tab.g, tab.slope)[0, 1]:+.2f}")
        print(tab.round(3).to_string())
        X[name] = pd.DataFrame({"d": d[GS], "k": k, "drop": drop, "lvl": g.rho_avg.rank(pct=True)}).dropna()
        X[name]["MGS"] = d["MGS"]
    print("\n######## 4. GS and MGS band-aid next to the one-factor correction of LW (window means by type)")
    for name, tags in G.items():
        g = pd.read_csv(adv.OUT / f"adv_{tags[0]}_regime.csv", index_col=0, parse_dates=True)
        g = g.join(pd.read_csv(adv.OUT / f"adv_{tags[0]}_gp_regime.csv", index_col=0, parse_dates=True))   # cavg_gP (build_gp)
        g = g.join(adv.window_types(_market_bd(tags[0], .94, 1.65, "trailing"), g.index)[["type", "delta"]], how="inner")
        # the paper defines s against the sample correlation; LW-cc keeps the window's mean correlation, so the gap to LW is the same
        assert (g.cavg_LWcc - g.cavg_HC).abs().max() < 1e-12, f"{name}: LW mean correlation differs from the sample's"
        r, dl = g.cavg_LWcc, g.delta.clip(upper=0)
        x = pd.DataFrame({"type": g.type, "g_GS": r - g["cavg_" + GS], "g_gP": r - g.cavg_gP, "g_MGS": r - g.cavg_MGS,
                          "g_mP": r - g.cavg_mP, "a_CF": r - r * (1 + dl) / (1 + dl * r), "drop": g.rho_avg - g.rho_next}).dropna()
        x.insert(3, "GS-gP", x.g_GS - x.g_gP)                     # Table 2 Panel B: shrinkage beyond the GS map
        a = x[x.type == "aged"]
        _, dg, kg = bt.group_d(tags, [GS], "LWcc")                 # share of the GS gain that the explicit correction earns
        y = pd.concat([pd.read_csv(adv.OUT / f"adv_{tags[0]}_daily.csv", index_col=0, parse_dates=True).LWcc,
                       pd.read_csv(adv.OUT / f"adv_{tags[0]}_fr_daily.csv", index_col=0, parse_dates=True).CFlw], axis=1).dropna()
        y = (y ** 2).groupby(y.index.to_period("M")).mean().reindex(dg.index)
        cf, ag = 100 * np.log(y.LWcc / y.CFlw), kg == "aged"
        X[name]["CFlw"] = cf                                         # Figure panel (c)
        print(f"\n[{name}] aged d: {GS} {dg[GS][ag].mean():.3f}, CFlw {cf[ag].mean():.3f}, "
              f"CFlw / {GS} {100 * cf[ag].mean() / dg[GS][ag].mean():.1f}%")
        print(x.groupby("type").mean().round(3).to_string())
        print(f"aged: corr(g_GS, drop) {a.g_GS.corr(a['drop']):+.2f}, corr(a_CF, drop) {a.a_CF.corr(a['drop']):+.2f}, "
              f"corr(g_GS, a_CF) {a.g_GS.corr(a.a_CF):+.2f}")
        # Burst-specific shrinkage: gP (mP) shrinks as GS (MGS) would on normal data at the window's Pearson level, so
        # GS - gP is the shrinkage beyond that map. Window series overlap by 11 of 12 months: NW t with 12 lags.
        Z = np.c_[(x.type == "aged") * 1.0, (x.type == "ongoing") * 1.0]
        for lab, s in (("g_GS", x.g_GS), ("g_gP", x.g_gP), ("g_GS - g_gP", x.g_GS - x.g_gP), ("g_MGS - g_mP", x.g_MGS - x.g_mP)):
            b, t = adv.nw(s.values, Z, L=12)
            print(f"  {lab:12s} no burst {b[0]:+.3f}, aged - no burst {b[1]:+.3f} ({t[1]:.1f}), ongoing - no burst {b[2]:+.3f} ({t[2]:.1f})")
        _, dp, kp = bt.group_d(tags, (GS,), "gP")                  # GS against its map on Pearson, d = 100 log(RV_gP / RV_GS)
        assert kp.equals(kg), f"{name}: months against gP differ from Table 1"
        cells = []
        for ty in (*bt.TYPES, "all"):
            (mu,), (t,) = adv.nw((dp[GS] if ty == "all" else dp.loc[kp == ty, GS]).values)
            cells.append(f"{ty} {mu:+.2f} ({t:.2f})")
        print(f"  {GS} vs gP, d = 100 log(RV_gP/RV_GS): " + ", ".join(cells))
    print(f"\n######## 5. correlation level against its fall ({GS} vs LW)")
    for name, x in X.items():
        Z = pd.DataFrame({"drop": x["drop"], "level": x.lvl, "aged": (x.k == "aged") * 1.0, "ongoing": (x.k == "ongoing") * 1.0})
        print(f"\n[{name}] {len(x)} months")
        for ty in ("aged", "ongoing", "none"):
            y = x[x.k == ty]
            b, t = adv.nw(y.d.values, y[["drop"]].values)
            print(f"  {ty:8s} n {len(y):3d}: mean d {y.d.mean():+.2f}, mean drop {y['drop'].mean():+.3f}, "
                  f"d = {b[0]:+.2f} ({t[0]:.1f}) + {b[1]:.1f} ({t[1]:.1f}) x drop")
        for cols in (["level"], ["drop", "level"], ["drop", "aged", "ongoing"], ["drop", "level", "aged", "ongoing"]):
            b, t = adv.nw(x.d.values, Z[cols].values)
            print(f"  d on [{', '.join(cols)}]: " + "  ".join(f"{c} {bb:+.2f} ({tt:.1f})" for c, bb, tt in zip(["const"] + cols, b, t)))
        hi = x.lvl > 2 / 3
        for lab, s in (("top-third level, corr did not fall", hi & (x["drop"] <= 0)),
                       ("top-third level, corr fell > .05", hi & (x["drop"] > .05)),
                       ("lower two-thirds level, corr fell > .05", ~hi & (x["drop"] > .05))):
            print(f"  {lab:40s} n {s.sum():3d}: mean d {x.d[s].mean():+.3f}")
    print(f"\n######## 6. Figure: mean d of {GS}, MGS and delta-corrected LW (CFlw) by bins of drop (all classified months)")
    edges, B = [-np.inf, -.05, 0, .05, .10, np.inf], {}
    for e, col in ((GS, "d"), ("MGS", "MGS"), ("CFlw", "CFlw")):
        for name, x in X.items():
            x = x.dropna(subset=[col])
            B[e, name] = x.groupby(pd.cut(x["drop"], edges), observed=False).agg(
                drop=("drop", "mean"), d=(col, "mean"), months=(col, "size"))
            b, t = adv.nw(x[col].values, x[["drop"]].values)
            B[e, name].attrs["fit"] = b
            print(f"\n[{e}, {name}] d = {b[0]:+.2f} ({t[0]:.1f}) + {b[1]:.1f} ({t[1]:.1f}) x drop; "
                  f"months with d = 0: {(x[col].abs() < 1e-9).mean():.0%}\n" + B[e, name].round(3).to_string())
    _figure_drop(B)


def _plt():
    """matplotlib with the paper's figure style; returns (pyplot, muted ink color)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted = "#0b0b0b", "#52514e"
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                         "axes.edgecolor": muted, "xtick.color": muted, "ytick.color": muted, "axes.labelcolor": ink,
                         "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": .6})
    return plt, muted


def _figure_switch(R, A):
    """Figure C.1: running variance cut against LW, 100 cumsum(r_LW^2 - r_X^2) / sum(r_LW^2) over the classified days,
    so each line ends at Table C.1's all-months variance cut; aged-burst holding months shaded. R[name]: daily squared
    returns (group mean), A[name]: window type by holding month."""
    plt, muted = _plt()
    from matplotlib.dates import YearLocator
    sty = ((GS, "#257de0", "-", "GS"), ("switch", "#f47230", "-", "Switching rule"),
           ("CFlw", "#00b894", "-", r"$\delta$-corrected LW"),
           ("NL", "#8a8984", "--", "Nonlinear shrinkage"), ("DCC", "#9b59b6", "--", "DCC-NL"))   # dashed: no window type (2026-11-30)
    fig, axs = plt.subplots(3, 1, figsize=(5.6, 4.2))                # one wide, flat panel per market (authors, 2026-11-28)
    for ax, (name, sq), title in zip(axs, R.items(), ("S&P 500", "KOSPI 200", "EuroStoxx 50")):
        for p in A[name].index[A[name] == "aged"]:
            ax.axvspan(p.start_time, p.end_time, color="#f2e6d9", lw=0, zorder=0)
        ax.axhline(0, color=muted, lw=.6)
        for e, c, ls, lab in sty:
            ax.plot(sq.index, 100 * (sq.LWcc - sq[e]).cumsum() / sq.LWcc.sum(), color=c, ls=ls, lw=.9, label=lab)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.xaxis.set_major_locator(YearLocator(10 if title == "S&P 500" else 5))
        ax.margins(x=.01)
    fig.supylabel("Cumulative variance cut vs LW (%)", fontsize=8)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)   # flat panels have no empty corner
    fig.tight_layout(rect=(0, 0, 1, .91))
    fig.savefig(adv.OUT / "Figure_switch.pdf")
    fig.savefig(adv.OUT / "Figure_switch.png", dpi=200)


def _figure_drop(B):
    plt, muted = _plt()
    # validated categorical slots 1-3 (dataviz palette); marker shapes carry identity in grayscale print
    sty = (("#257de0", "o", "CRSP S&P 500"), ("#f47230", "s", "KOSPI 200"), ("#00b894", "^", "EuroStoxx 50"))
    fig, axs = plt.subplots(1, 3, figsize=(5.6, 2.4), sharey=True)   # ~ text width, so 8pt prints at about 8pt
    for ax, (e, title) in zip(axs, ((GS, "(a) GS"), ("MGS", "(b) MGS"), ("CFlw", r"(c) $\delta$-corrected LW"))):
        ax.axhline(0, color=muted, lw=.6)
        for (c, mk, lab), b in zip(sty, [v for k, v in B.items() if k[0] == e]):   # markets in MCAP order
            fit, xs = b.attrs["fit"], np.array([b["drop"].min(), b["drop"].max()])
            ax.plot(xs, fit[0] + fit[1] * xs, color=c, lw=1.5, ls="--")
            ax.plot(b["drop"], b.d, color=c, marker=mk, ms=4.5, lw=0, mec="white", mew=.6, label=lab)
        ax.set_title(title, loc="left", fontsize=8.5)
        ax.set_xlabel("Fall in mean correlation")
    axs[0].set_ylabel("d vs Ledoit-Wolf (log points)")
    axs[2].legend(frameon=False, loc="upper left")                   # (c)'s upper left is empty; (a)'s is not
    fig.tight_layout()
    fig.savefig(adv.OUT / "Figure_drop.pdf")
    fig.savefig(adv.OUT / "Figure_drop.png", dpi=200)


def groups():
    g = {}
    for mk, lab in (("SP", "CRSP S&P"), ("KR", "KOSPI")):
        for n in (100, 50, 30):
            g[f"{lab} {n}"] = [f"W{mk}_n{n}s{i}" for i in range(10)]
    g["EuroStoxx PIT"] = ["WEU"]
    return {k: v for k, v in g.items() if all((adv.OUT / f"adv_{t}_daily.csv").exists() for t in v)}


def report(G=None):
    G = G or groups()
    ests = ("HC", "LWcc", GS, "MGS", "Ktau", "mP")
    # CRSP split: months before the Yahoo-based sample of the paper are new evidence
    spans = {"all": (None, None), "to 2002": (None, "2002-12"), "2003 on": ("2003-01", None)}
    full = bt.group_d
    for lab, (a, b) in spans.items():
        def cut(tags, ests_, bench):
            rv, d, k = full(tags, ests_, bench)
            return rv.loc[a:b], d.loc[a:b], k.loc[a:b]
        bt.GROUPS = G if lab == "all" else {k: v for k, v in G.items() if k.startswith("CRSP")}
        if not bt.GROUPS:
            continue
        bt.group_d = cut
        for bench in ("LWcc", "HC"):
            print(f"\n######## sample: {lab}, bench {bench}")
            bt.main(bench=bench, ests=ests)
    bt.group_d, bt.GROUPS = full, G
    print("\n######## inference")
    bt.infer(ests=(GS, "MGS"))
    print("\n######## next-month correlation change, and burst episodes")
    for name, tags in G.items():
        print(f"\n[{name}]")
        print(adv.corr_signal(tags).round(3).to_string())
        for e in (GS, "MGS"):
            t = adv.burst_episodes(tags, est=e)
            for typ in ("aged", "ongoing"):
                v = t[("mean", typ)].dropna()
                print(f"{e} {typ}: {len(v)} episodes, mean {v.mean():+.2f} "
                      f"(t {v.mean() / v.std() * np.sqrt(len(v)):.2f}), wins {(v > 0).sum()}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        T = pd.bdate_range("2000-01-03", periods=4)
        m_ = membership(T, ["a"], pd.DataFrame([("a", T[1], T[2])]))
        assert list(m_.a) == [False, True, True, False], "inclusive membership"
        prep(*([sys.argv[2].split(",")] if len(sys.argv) > 2 else []))           # e.g. prep SP
    elif cmd == "build":
        build(sys.argv[2])
    elif cmd == "panels":
        for t in [f"W{mk}_n{n}s{i}" for mk in ("SP", "KR") for n in (100, 50, 30) for i in range(10)] + ["WEU"]:
            print(f"{t}|{t}")
    elif cmd == "report":
        report()
    elif cmd == "wto":
        turnover(sys.argv[2])
    elif cmd == "perf":
        perf()
    elif cmd == "fr":
        c2 = np.eye(2) * .7 + .3                                 # rho = .3: lowered when delta < 0, unchanged otherwise
        assert np.isclose(cf_corr(c2, -.5)[0, 1], .3 * .5 / .85) and np.allclose(cf_corr(c2, .4), c2), "one-factor map"
        r, dl = np.array([[1, .3], [.3, 1]]), .8                 # inverts the Forbes-Rigobon map; dfr = 0 is identity
        hi = r * np.sqrt((1 + dl) / (1 + dl * r**2))
        np.fill_diagonal(hi, 1.0)
        assert np.allclose(fr_corr(hi, dl), r) and np.allclose(fr_corr(r, 0.0), r), "fr_corr"
        build_fr(sys.argv[2])
    elif cmd == "frreport":
        fr_report()
    elif cmd == "trim":                                       # end a saved panel at PANEL_END
        trim_panel(sys.argv[2])
    elif cmd == "gsc":                                        # GS with c = .7, .9 on a panel
        build_gsc(sys.argv[2])
    elif cmd == "gscreport":
        gsc_report()
    elif cmd == "win":                                        # LW and GS on 126- and 504-day windows on a panel
        t = sys.argv[2]
        d, g = build_win(t, adv.WIN, months=24)              # check: the 252-day rebuild equals the stored panel
        r0 = pd.read_csv(adv.OUT / f"adv_{t}_daily.csv", index_col=0, parse_dates=True).reindex(d.index)
        g0 = pd.read_csv(adv.OUT / f"adv_{t}_regime.csv", index_col=0, parse_dates=True).reindex(g.index)
        assert np.abs(d - r0[d.columns]).max().max() < 1e-10 and np.allclose(g, g0[g.columns], equal_nan=True), \
            f"252-day rebuild differs from adv_{t}_*.csv"
        for T in WINS:
            d, g = build_win(t, T)
            d.to_csv(adv.OUT / f"adv_{t}_w{T}_daily.csv")
            g.to_csv(adv.OUT / f"adv_{t}_w{T}_regime.csv")
            print(f"done win {t} T={T}: months={len(g)}", flush=True)
    elif cmd == "winreport":
        win_report()
    elif cmd == "gp":                                         # GS map on Pearson on a panel
        r = np.array([[1, .3, -.6], [.3, 1, .95], [-.6, .95, 1]])
        G = gs_map(r)
        assert abs(G[0, 1] - .177) < 1e-3 and np.allclose(np.diag(G), 1) and np.isclose(G[0, 2], -adv.m.pop_gs(.6, .5), atol=1e-4) \
            and abs(G[1, 2] - adv.m.pop_gs(.95, .5)) < 1e-3, "GS map: value at rho = .3 (Section 3), odd, interpolation"
        build_gp(sys.argv[2])
    elif cmd == "comp":                                       # DCC-NL and other competitors on a panel
        F, pick = universe(sys.argv[2])
        adv.build_comp(F, sys.argv[2], pick=pick)
    elif cmd == "prepsize":
        prep_size(*([sys.argv[2].split(",")] if len(sys.argv) > 2 else []))      # e.g. prepsize SP
    elif cmd == "top":
        top_report()
    elif cmd == "mcap":                                       # top-N by market value: the main report (the paper)
        report(MCAP)
        print("\n######## competing estimators and the one-factor (CFlw) and Forbes-Rigobon (FR1) corrections of LW (d vs LW)")
        fr_report(ests=("HC", "mP", "Ktau", "NL", "LWdv", "DCC", "FRlw", "FR1", "CFlw", GS, "MGS"), G=MCAP)
        print("\n######## risk performance")
        perf(MCAP, fig=True)
        print()
        paper_extra(MCAP)
        print(f"\n######## 7. random 100-name universes (Appendix D): {GS} and MGS vs LW by window type")
        rand_report()
        print("\n######## 8. PSD repair (Table 2 note): estimation windows whose matrix had an eigenvalue below 1e-6")
        for name, tags in MCAP.items():
            g = pd.read_csv(adv.OUT / f"adv_{tags[0]}_regime.csv", index_col=0)
            print(f"[{name}] " + "  ".join(f"{e} {(g['lmin_' + e] < 1e-6).sum()}/{len(g)}"
                                         for e in ("HC", "LWcc", GS, "MGS", "Ktau", "mP")))
        print(f"\n######## 9. {GS} against nonlinear shrinkage (NL) and DCC-NL instead of LW (Table C.2; NL and DCC-NL "
              "against LW are in Table C.1)")
        bench_report(MCAP)
