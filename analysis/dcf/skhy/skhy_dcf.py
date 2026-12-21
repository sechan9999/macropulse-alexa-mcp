"""SKHY simple DCF using MacroPulse's own dcf.value / sensitivity / scenario rules (main 7216c6d)."""
import sys
from dataclasses import asdict
import numpy as np
sys.path.insert(0, sys.argv[1])
from src.equity_report.engine.dcf import (DCFInputs, value, sensitivity, scenario_growth_delta,
                                          SCENARIO_SHIFTS, SENS_WACC_STEPS, SENS_STEPS, implied_growth, implied_wacc)
from src.equity_report.engine.regime import overlay
from src.equity_report.config import GROWTH_CLIP, DCFAssumptions

a = DCFAssumptions()
FX = 1338.1                      # KRW per USD, Dec 18 2026 3:30pm reference rate
T = 1e12 / FX                    # 1 trillion KRW in USD
# Quarterly K-IFRS (trillion KRW): 4Q25, 1Q26, 2Q26, 3Q26
rev_q = [32.8267, 52.5763, 79.3187, 104.6155]
op_q = [19.1696, 37.6103, 60.5426, 83.3338]
rev_ttm, op_ttm = sum(rev_q), sum(op_q)
ytd26, ytd25 = sum(rev_q[1:]), 97.1467 - 32.8267
g_raw = ytd26 / ytd25 - 1
g_high = float(np.clip(g_raw, *GROWTH_CLIP))
# FCFF proxy (no cash-flow statement in releases): NOPAT + D&A - capex, working capital not included
da_ttm = 4 * 4.34                # Q3 D&A 4.34T (EBITDA 87.675 - OP 83.334) x 4
capex_ttm = 30.2 / 4 + 0.75 * 48 # 4Q25 ~ 1/4 of 2025's 30.2T; 1-3Q26 ~ 3/4 of 2026 guidance high-40s (48T)
fcff_ttm = op_ttm * (1 - a.tax_rate) + da_ttm - capex_ttm
margin = fcff_ttm / rev_ttm
cash, debt = 114.5, 15.8         # Sep 30 2026
shares_common = 706_799_093      # after Nov 5 2026 cancellation
ads = shares_common * 10         # 10 ADS = 1 common share
price = 128.338                  # last trade Dec 18 2026
rf = 0.0502                      # app's live 10Y on Dec 21
ov = overlay("Risk-On")
beta = 1.0                       # app rule: < 26 weekly returns -> beta 1.0
erp = a.equity_risk_premium + ov.erp_shift
ke = rf + beta * erp
kd = rf + 0.015                  # app rule when interest expense not available
kd_after = kd * (1 - a.tax_rate)
mcap = price * ads
w_e = mcap / (mcap + debt * T)
wacc = w_e * ke + (1 - w_e) * kd_after
stub = (np.datetime64("2026-12-18") - np.datetime64("2026-09-30")).astype(int) / 365.25

inp = DCFInputs(rev_ttm * T, margin, g_high, a.terminal_growth, wacc, a.projection_years,
                (debt - cash) * T, ads, price, stub, a.growth_half_life)
base = value(inp)
scen = {}
dg = scenario_growth_delta(g_high)
for k, s0 in SCENARIO_SHIFTS.items():
    s = {**s0, "d_growth": s0["d_growth"] * dg}
    v = value(DCFInputs(**{**asdict(inp), "growth_high": g_high + s["d_growth"],
                           "fcf_margin": margin * s["margin_mult"], "wacc": wacc + s["d_wacc"]}))
    scen[k] = v["per_share"]
pw = sum(scen[k] * ov.probs[k] for k in scen)
print(f"TTM rev {rev_ttm:.1f}T KRW = ${rev_ttm*T/1e9:.0f}B; OP {op_ttm:.1f}T; FCFF proxy {fcff_ttm:.1f}T; margin {margin:.1%}")
print(f"growth raw {g_raw:.1%} -> {g_high:.0%}; scen delta {dg:.1%}; stub {stub:.2f}")
print(f"ke {ke:.2%} kd_after {kd_after:.2%} w_e {w_e:.3f} WACC {wacc:.2%}")
print(f"net cash ${(cash-debt)*T/1e9:.1f}B = ${(cash-debt)*T/ads:.2f}/ADS; mcap ${mcap/1e9:.0f}B")
print(f"BASE ${base['per_share']:.2f} ({base['upside']:+.0%}); TV share {base['tv_share_of_ev']:.0%}")
print("rev path $B:", np.round(base['revenue']/1e9, 0))
for k, v in scen.items(): print(f"{k}: ${v:.2f}")
print(f"PW (Risk-On 20/50/30) ${pw:.2f} ({pw/price-1:+.0%}); neutral 25/50/25 ${0.25*scen['Bear']+0.5*scen['Base']+0.25*scen['Bull']:.2f}")
gi, wi = implied_growth(inp), implied_wacc(inp)
print(f"implied growth {gi}, implied wacc {wi}")
sens = sensitivity(inp, base["fcf"], wacc + SENS_WACC_STEPS, a.terminal_growth + SENS_STEPS)
print(sens.round(0))
# Checks
for lab, kw in [("2025-like margin 21.8%", {"fcf_margin": (47.2063*0.75 + 16 - 30.2)/97.1467}),
                ("beta 1.4", {"wacc": w_e*(rf+1.4*erp)+(1-w_e)*kd_after}),
                ("growth 0% (TTM held, fade from 0)", {"growth_high": 0.0}),
                ("Q3 run-rate base, growth 0", {"revenue0": 4*104.6155*T, "growth_high": 0.0})]:
    v = value(DCFInputs(**{**asdict(inp), **kw}))
    print(f"{lab}: ${v['per_share']:.2f}")
