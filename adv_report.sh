#!/usr/bin/env bash
# Regenerates every number quoted in the manuscript (paper/frl_bandaid_*.tex) into out/adv_results.log:
# WRDS point-in-time CRSP S&P 500 and KOSPI 200 top-100 by market value and EuroStoxx 50 (panels W*_mcap100, WEU),
# plus out/Figure_drop.pdf. The retired Yahoo-sample paper's tables are adv_report_old.sh -> out/adv_results_old.log.
cd "$(dirname "$0")"
{
echo "##### 22. revised paper: WRDS point-in-time CRSP S&P 500 and KOSPI 200 top-100 by market value, EuroStoxx 50 (panels W*_mcap100, WEU; out/Figure_drop.pdf)"
uv run --with numpy,scipy,scikit-learn,cvxpy,pandas,matplotlib python -I wrds_run.py mcap
echo "##### 23. estimation windows of 126 and 504 days (Appendix B.1, Table B.1; Table 1 months; needs 'wrds_run.py win' on W*_mcap100 and WEU)"
uv run --with numpy,scipy,scikit-learn,cvxpy,pandas,matplotlib python -I wrds_run.py winreport
} 2>&1 | grep -v -E 'hardlink|UV_LINK|Installed|Warning|return b|t = lambda|^  (zz|d) = ' > out/adv_results.log
echo "wrote out/adv_results.log ($(wc -l < out/adv_results.log) lines)"
if [ -d paper/figs ]; then                                    # the manuscript's figures (FRL file naming)
  cp out/Figure_drop.pdf paper/figs/Figure_1.pdf               # Figure 1
  cp out/Figure_switch.pdf paper/figs/Figure_C1.pdf            # Appendix C, Figure C.1
fi
