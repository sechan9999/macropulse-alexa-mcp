"""TSM simple DCF using MacroPulse's own dcf.value / sensitivity / scenario rules (main 7216c6d).
Usage: python tsm_dcf.py <path to macropulse-alexa-mcp clone>
The app refuses TSM (20-F, IFRS, NT$), so the inputs below are typed in by hand from TSMC filings."""
import sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, sys.argv[1])
from src.equity_report.engine.dcf import (DCFInputs, value, sensitivity, scenario_growth_delta,
                                          SCENARIO_SHIFTS, SENS_WACC_STEPS, SENS_STEPS, implied_growth, implied_wacc)
from src.equity_report.engine.regime import overlay
from src.equity_report.config import GROWTH_CLIP, DCFAssumptions

a = DCFAssumptions()
FX = 33.11                       # NT$ per US$, Dec 18 2026 10am (Focus Taiwan); Q4 guide assumed 31.8
B = 1e9 / FX                     # NT$1 bn in US$
# Quarterly IFRS revenue (NT$ bn): 4Q25, 1Q26, 2Q26, 3Q26; and 1-3Q25
rev_q = [1046.09, 1134.10, 1270.38, 1494.24]
rev_ttm = sum(rev_q)
ytd26, ytd25 = sum(rev_q[1:]), 839.25 + 933.79 + 989.92
g_raw = ytd26 / ytd25 - 1                       # app rule: 9-month YTD vs prior-year YTD
g_high = float(np.clip(g_raw, *GROWTH_CLIP))
# App FCFF = CFO - capex + interest x (1 - tax). TTM = 9M26 (Q3 statements) + 4Q25 (1Q26 mgmt report)
cfo_ttm = 2402.117 + 725.51
capex_ttm = 1289.971 + 356.91                  # acquisition of PP&E
interest_ttm = 8.962 + 3.1                     # finance costs 9M26 + 4Q25 estimate (9M25 9.33 / 3)
fcff_ttm = cfo_ttm - capex_ttm + interest_ttm * (1 - a.tax_rate)
margin = fcff_ttm / rev_ttm
cash = 3621.894                                # app uses cash & equivalents only (Sep 30 2026)
mkt_sec = 207.463 + 187.366 + 0.237            # marketable securities (excluded by app rule; used in a check)
debt = 213.198 + 770.315 + 48.066              # bonds + bank loans incl. current portion (leases excluded)
shares_common = 25_932_365_000
adr = shares_common / 5                        # 1 ADR = 5 common shares
price = 355.94                                 # Dec 21 2026 1:46 PM ET (stockanalysis)
rf = 0.0502                                    # app header, live 10Y, Dec 21 2026
ov = overlay("Risk-On")                        # app header, Dec 21 2026
beta_raw = 1.24                                # 5Y beta vs S&P 500 (S&P Global via stockanalysis); see README
beta = 0.67 * beta_raw + 0.33                  # app's Blume adjustment
erp = a.equity_risk_premium + ov.erp_shift
ke = rf + beta * erp
kd = float(np.clip(interest_ttm / debt, 0.03, 0.10))   # app rule
kd_after = kd * (1 - a.tax_rate)
mcap = price * adr
w_e = mcap / (mcap + debt * B)
wacc = w_e * ke + (1 - w_e) * kd_after
stub = (np.datetime64("2026-12-21") - np.datetime64("2026-09-30")).astype(int) / 365.25

inp = DCFInputs(rev_ttm * B, margin, g_high, a.terminal_growth, wacc, a.projection_years,
                (debt - cash) * B, adr, price, stub, a.growth_half_life)
base = value(inp)
scen = {}
dg = scenario_growth_delta(g_high)
for k, s0 in SCENARIO_SHIFTS.items():
    s = {**s0, "d_growth": s0["d_growth"] * dg}
    v = value(DCFInputs(**{**asdict(inp), "growth_high": g_high + s["d_growth"],
                           "fcf_margin": margin * s["margin_mult"], "wacc": wacc + s["d_wacc"]}))
    scen[k] = v["per_share"]
pw = sum(scen[k] * ov.probs[k] for k in scen)
print(f"TTM rev NT${rev_ttm:.1f}bn = ${rev_ttm*B/1e9:.1f}B; CFO {cfo_ttm:.1f}; capex {capex_ttm:.1f}; "
      f"FCFF {fcff_ttm:.1f}bn; margin {margin:.1%}")
print(f"growth raw {g_raw:.1%} -> {g_high:.1%}; scen delta {dg:.1%}; stub {stub:.3f}")
print(f"beta raw {beta_raw} adj {beta:.3f}; ERP {erp:.2%}; ke {ke:.2%} kd {kd:.2%} w_e {w_e:.4f} WACC {wacc:.2%}")
print(f"net cash ${(cash-debt)*B/1e9:.1f}B = ${(cash-debt)*B/adr:.2f}/ADR; mcap ${mcap/1e9:.0f}B; regime probs {ov.probs}")
print(f"BASE ${base['per_share']:.2f} ({base['upside']:+.0%}); TV share {base['tv_share_of_ev']:.0%}")
print("growth path:", np.round(base['growth'], 3))
print("rev path $B:", np.round(base['revenue']/1e9, 0))
for k, v in scen.items(): print(f"{k}: ${v:.2f} ({v/price-1:+.0%})")
print(f"PW (Risk-On {ov.probs}) ${pw:.2f} ({pw/price-1:+.0%})")
gi, wi = implied_growth(inp), implied_wacc(inp)
print(f"reverse DCF: implied year-1 growth {gi:.1%}, implied WACC {wi:.2%}")
sens = sensitivity(inp, base["fcf"], wacc + SENS_WACC_STEPS, a.terminal_growth + SENS_STEPS)
print(sens.round(0))

# Checks
fy25_rev = 839.25 + 933.79 + 989.92 + 1046.09
fy25_fcff = (1549.467 + 725.51) - (915.505 + 356.91) + (9.327 + 3.1) * (1 - a.tax_rate)
capex_guide = 62 * 31.9                         # 2026 guidance mid US$62bn at ~NT$31.9
guide_margin = (cfo_ttm - capex_guide + interest_ttm * (1 - a.tax_rate)) / rev_ttm
q4_runrate = 4 * 53.3e9                         # Q4 2026 guidance midpoint x 4, US$
checks = [("FY2025 margin", {"fcf_margin": fy25_fcff / fy25_rev}),
          ("capex at 2026 guide mid (US$62bn)", {"fcf_margin": guide_margin}),
          ("growth 0% (TTM held, fade from 0)", {"growth_high": 0.0}),
          ("Q4 guide run-rate base, growth 0", {"revenue0": q4_runrate, "growth_high": 0.0}),
          ("raw beta 1.24 (no Blume)", {"wacc": w_e * (rf + beta_raw * erp) + (1 - w_e) * kd_after}),
          ("beta 1.5", {"wacc": w_e * (rf + 1.5 * erp) + (1 - w_e) * kd_after}),
          ("cash incl. marketable securities", {"net_debt": (debt - cash - mkt_sec) * B}),
          ("FX 31.8 (Q4 guide rate)", {"revenue0": rev_ttm * 1e9 / 31.8, "net_debt": (debt - cash) * 1e9 / 31.8})]
print(f"FY2025 margin {fy25_fcff/fy25_rev:.1%}; capex-guide margin {guide_margin:.1%}")
for lab, kw in checks:
    v = value(DCFInputs(**{**asdict(inp), **kw}))
    print(f"check {lab}: ${v['per_share']:.2f} ({v['per_share']/price-1:+.0%})")

# Volatility of TSM (weekly, from saved file)
p = pd.read_csv(Path(__file__).parent / "data/tsm_weekly_adj.txt", sep=" ", comment="#", header=None,
                names=["d", "px"], parse_dates=["d"]).set_index("d").sort_index()["px"]
print(f"TSM weekly vol (annualized, {len(p)-1} weeks): {p.pct_change().std()*np.sqrt(52):.0%}")

# Extra checks: Jan-Nov growth, what it takes to reach the $420 target price
v = value(DCFInputs(**{**asdict(inp), "growth_high": 0.453}))
print(f"check growth 45.3% (Jan-Nov 2026 y/y, NT$): ${v['per_share']:.2f}")
g420 = implied_growth(DCFInputs(**{**asdict(inp), "price": 420.0}))
w420 = implied_wacc(DCFInputs(**{**asdict(inp), "price": 420.0}))
print(f"for $420: year-1 growth {g420:.1%} or WACC {w420:.2%}")
from scipy.optimize import brentq
m420 = brentq(lambda m: value(DCFInputs(**{**asdict(inp), "fcf_margin": m}))["per_share"] - 420, 0.05, 0.9)
print(f"for $420: FCFF margin {m420:.1%} (TTM {margin:.1%})")
print(f"DCF base per common share NT${base['per_share']*FX/5:,.0f}; ADR price per common share NT${price*FX/5:,.0f}")
