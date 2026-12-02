# A Band-Aid for Correlation Peaks in Portfolio Optimization — code

Code for *A Band-Aid for Correlation Peaks in Portfolio Optimization: Gerber Statistics as an Implicit
Heteroskedasticity Correction*. It compares Gerber-type correlation estimators with Ledoit–Wolf shrinkage,
nonlinear shrinkage and DCC-NL in long-only global minimum-variance portfolios, by the type of the estimation window
(aged burst, ongoing burst, no burst).

## Files

| File | Contents |
|---|---|
| `mgs_highcorr.py` | Estimators (Gerber, modified Gerber, PSD repair) and the GMV solver (cvxpy with Clarabel) |
| `adv.py` | Correlation estimators used everywhere (`corr_set`), panel builds, burst days and window types, Newey–West, nonlinear shrinkage (QIS) and DCC-NL; `adv.py check x` runs the self-checks |
| `realdata.py`, `burst_table.py` | Helpers imported by `adv.py` and `wrds_run.py` |
| `wrds_run.py` | Data preparation from the WRDS export, panel builds and every table of the paper |
| `reproduce.sh` | The whole pipeline: raw data → panels → `out/adv_results.log` |
| `adv_report.sh` | The report step alone, from saved panels |

`adv.py` also holds commands of an earlier version of the study that used other data. The paper does not use them.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/). The scripts run `uv run --with numpy,scipy,scikit-learn,cvxpy,pandas,matplotlib python -I`.
  The panels were built with numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1, cvxpy 1.9.3 and clarabel 0.11.1.
- R with the CRAN package `nlshrink`, for the QuEST nonlinear shrinkage in DCC-NL (`wrds_run.py comp`).
  Set `NLSHRINK_RSCRIPT` to its `Rscript` if it is not on the path.

## Data

The data are **not included**. CRSP and Compustat are licensed through Wharton Research Data Services (WRDS) and
cannot be redistributed. `data/` and `out/` are not tracked because they hold files derived from them.

`WRDS_DATA` points to an export with this layout:

| Path | Columns | Source |
|---|---|---|
| `sp500_crsp_full/membership_daily.csv.gz` | `permno, mbrstartdt, mbrenddt` | CRSP S&P 500 membership spells |
| `sp500_crsp_full/daily/<year>.csv.gz` | `permno, dlycaldt, dlyret, dlycap, dlyprcvol` | CRSP daily stock file (`dsf_v2`) |
| `kospi200_compustat_full_csv/<snapshot>/daily/*/*.csv.gz` | `gvkey, iid, datadate, prccd, ajexdi, trfd, qunit, curcdd, cshoc, cshtrd` | Compustat Global security daily |
| `kospi200_compustat_full_csv/<snapshot>/membership_history.csv.gz` | `gvkey, iid, from, thru` | KOSPI 200 constituents (`gvkeyx` 150355) |
| `eurostoxx50_compustat_full_csv/<snapshot>/daily/*/*.csv.gz` | as for KOSPI 200 | Compustat Global security daily |
| `eurostoxx50_compustat_full_csv/<snapshot>/membership_history_provisional.csv.gz` | `gvkey, iid, from, thru` | EuroStoxx 50 constituents (`gvkeyx` 150940) |

The EuroStoxx 50 file is provisional: in the source, 26 membership spells all end on 2026-06-17, and here those
spells are treated as continuing. The CRSP data end in December 2025. The Compustat data end on 2026-11-25, and the
panels end on 2026-10-31 (`PANEL_END` in `wrds_run.py`).

## Running

```bash
WRDS_DATA=/path/to/export JOBS=8 bash reproduce.sh
```

The script runs these steps in order:

1. Self-checks, then `prep` and `prepsize` → `data/wrds_*.pkl`.
2. Panel builds: the top 100 by market value for the S&P 500 and the KOSPI 200, the EuroStoxx 50, and 20 panels of
   100 names drawn at random.
3. Companion rebuilds: `fr`, `gsc`, `gp`, `comp` and `win`, then `wto`.
4. `adv_report.sh`.

Every number in the paper is in `out/adv_results.log`. The figures are `out/Figure_drop.pdf` (Figure 1) and
`out/Figure_switch.pdf` (Figure C.1). Each panel build takes tens of minutes on one core, so a machine with many
cores helps. The companion steps check the portfolios they rebuild against the stored panel.
