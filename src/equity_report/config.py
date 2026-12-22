"""Default assumptions for the US equity report.

Every number here is an input the user can override (Streamlit tab, CLI, or the
Excel model's yellow cells). Nothing is hidden inside the math.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class DCFAssumptions:
    risk_free: float | None = None      # None -> live 10Y Treasury (^TNX / dashboard dgs10); 4.25% if unavailable
    equity_risk_premium: float = 0.050  # Damodaran-style implied ERP range for the US is ~4-6%
    beta: float | None = None           # None -> 2y weekly and 5y monthly raw betas vs S&P 500 weighted 2:5
    #                                     (window length), Blume-adjusted
    cost_of_debt: float | None = None   # None -> interest expense / debt, clipped to [3%, 10%]
    tax_rate: float = 0.25              # 21% federal + ~4% blended state
    growth_high: float | None = None    # None -> latest year-to-date revenue growth (10-Q vs prior-year 10-Q),
    #                                     else latest fiscal-year y/y growth (10-K); clipped to [-10%, 50%]
    terminal_growth: float = 0.025
    projection_years: int = 10
    growth_half_life: float | None = 2.0  # years for excess growth (g - terminal) to halve; None -> linear fade.
    #                                     Revenue growth mean-reverts fast (Chan, Karceski & Lakonishok 2003)
    fcf_margin: float | None = None     # None -> trailing-twelve-month FCFF margin, else 3-year average
    #                                     (FCFF = CFO - CapEx + interest x (1 - tax)); an override is held flat
    margin_fade_years: int | None = 5   # TTM margin below the normalized margin -> linear fade to it by this year
    #                                     (then flat, incl. terminal value); 0/None -> TTM margin held flat
    margin_norm_years: int = 5          # normalized margin = median FCFF margin of the last N fiscal years (>= 3)


FALLBACK_RISK_FREE = 0.0425
GROWTH_CLIP = (-0.10, 0.50)

# Public URL of the Streamlit app: report links (?ticker=...) from MCP / Alexa and the Buy Zone scanner.
APP_URL = os.getenv("MACROPULSE_APP_URL", "https://hf-macro-dashboard.streamlit.app/")

# SEC EDGAR requires a descriptive User-Agent with a contact e-mail; without
# one it returns 403 (seen live 2026-12-02 on company_tickers.json). The
# default below is a valid contact UA, so a deploy without the env var set
# still works; SEC_USER_AGENT overrides it when present.
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "MacroPulse/1.0 (hkchun@ohmycodellc.com)")
