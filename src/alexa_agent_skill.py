"""
src/alexa_agent_skill.py
─────────────────────────────────────────────────────────────────
Alexa+ Agent Skill Orchestrator for Macro Pulse & Fire TV.

Handles:
  1. Natural language query intent classification & Fire TV routing
     (e.g., "Alexa, ask MacroPulse for today's market regime",
            "Alexa, show the NVDA Danger Zone on the TV",
            "Alexa, run an FOMC rate shock test on my portfolio")
  2. Execution of quant tools (Regimes, Rates, Monte Carlo VaR, NVDA Danger Zone,
     Quant Signals, Ridge Expected Returns, Multi-Asset FOMC Shocks)
  3. Alexa Presentation Language (APL 2024.1) full-screen TV render directives
     specifically optimized for 1080p and 4K Fire TV / Echo Show viewports.
  4. Spoken voice response synthesis for Alexa Voice Service.
  5. Standard Alexa Skills Kit (ASK) JSON webhook protocol handling.
"""
from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

from src.alexa_mcp_server import (
    execute_get_macro_regime,
    execute_get_rates_and_spreads,
    execute_simulate_portfolio_risk,
    execute_check_nvda_danger_zone,
    execute_scan_quant_signals,
    execute_get_expected_returns,
    execute_get_equity_report,
    execute_get_morning_brief,
    EquityReportUnsupported,
    MarketDataUnavailable,
)
# NOTE (2026-12-02, Alexa removal): the voice analyst (execute_ask_macro_analyst)
# was removed with the Alexa feature. This module is no longer wired to any
# endpoint; it is kept importable only so the dashboard's voice tab and the
# tests can still import it. Unclassified prompts now fall back to the regime
# tool instead of the retired analyst.
from src.brokerage_sync import BrokeragePortfolio


class AlexaMacroSkill:
    """Agent Skill orchestrator that maps voice prompts to MacroPulse MCP tools and Fire TV APL."""

    SKILL_NAME = "MacroPulse Institutional Copilot"
    VERSION = "2.0.0"

    INTENT_KEYWORDS = {
        "regime": ["regime", "market state", "risk-on", "risk-off", "macro status", "stress score"],
        "rates": ["rate", "yield", "spread", "10y", "treasury", "curve", "inversion"],
        "fomc": ["fomc", "shock test", "rate shock", "rate hike", "rate cut", "fed hike", "fed decision", "cross-asset shock"],
        "var": ["var", "risk", "simulation", "monte carlo", "shortfall", "cvar", "drawdown risk"],
        "nvda": ["nvda", "nvidia", "danger", "danger zone", "block trade", "order flow"],
        "signals": ["signal", "breakout", "squeeze", "bollinger", "quant score", "technical signal"],
        "returns": ["expected return", "forecast", "ridge", "projection", "forward return"]
    }

    # Pre-market brief, e.g. from an Alexa Routine action "ask MacroPulse for my morning brief".
    BRIEF_KEYWORDS = ("morning brief", "market brief", "daily brief", "morning briefing", "market briefing",
                      "good morning", "pre-market", "premarket", "morning update", "market update",
                      "catch me up", "brief me")

    EQUITY_KEYWORDS = ("equity report", "stock report", "research report", "research note", "report on",
                       "report for", "fair value", "valuation", "dcf", "price target", "intrinsic value")
    # Spoken company names -> tickers (voice users say "Apple", not "AAPL").
    COMPANY_ALIASES = {
        "apple": "AAPL", "microsoft": "MSFT", "nvidia": "NVDA", "amazon": "AMZN", "alphabet": "GOOGL",
        "google": "GOOGL", "meta": "META", "facebook": "META", "tesla": "TSLA", "netflix": "NFLX",
        "broadcom": "AVGO", "costco": "COST", "eli lilly": "LLY", "lilly": "LLY", "visa": "V",
        "mastercard": "MA", "jpmorgan": "JPM", "jp morgan": "JPM", "walmart": "WMT", "home depot": "HD",
        "coca cola": "KO", "coca-cola": "KO", "exxon": "XOM", "chevron": "CVX", "unitedhealth": "UNH",
        "johnson and johnson": "JNJ", "j and j": "JNJ", "procter and gamble": "PG", "exxonmobil": "XOM", "salesforce": "CRM", "adobe": "ADBE",
        "oracle": "ORCL", "intel": "INTC", "amd": "AMD", "micron": "MU", "berkshire": "BRK-B",
    }
    _TICKER_AFTER = re.compile(r"\b(?:on|for|of|about)\s+(?:the\s+)?\$?([a-z]{1,5}(?:[.-][a-z])?)\b", re.I)
    _NOT_TICKERS = {"the", "my", "a", "an", "me", "it", "this", "that", "tv", "stock", "shares", "today"}

    # The company a request names: what follows "report on", "fair value of", "DCF for"...
    _NAME_AFTER = re.compile(r"\b(?:on|for|of|about)\s+(?:the\s+)?(.+?)(?:\s+(?:on|to)\s+the\s+tv|\s+stock|\s+shares)?\s*[.?!]*$",
                             re.I)

    @staticmethod
    def _spoken(text: str) -> str:
        """Lower case, '&' read as 'and', dots dropped: 'Johnson & Johnson' and 'J.&J.' match the aliases."""
        t = re.sub(r"\s*&\s*", " and ", text.lower()).replace(".", " ")
        return re.sub(r"\s+", " ", t).strip()

    @classmethod
    def requested_company(cls, prompt: str) -> Optional[str]:
        """The company name as spoken, or None when the request names none ('give me an equity report')."""
        m = cls._NAME_AFTER.search(prompt.strip())
        return m.group(1).strip() if m else None

    @classmethod
    def extract_equity_ticker(cls, prompt: str) -> Optional[str]:
        p = cls._spoken(prompt)
        for name in sorted(cls.COMPANY_ALIASES, key=len, reverse=True):
            if re.search(rf"\b{re.escape(name)}\b", p):
                return cls.COMPANY_ALIASES[name]
        spelled = (cls._spoken(cls.requested_company(prompt) or "")).split()
        if 2 <= len(spelled) <= 5 and all(len(w) == 1 and w.isalpha() for w in spelled):
            return "".join(spelled).upper()                 # a ticker spelled out: "J N J" -> JNJ
        for m in cls._TICKER_AFTER.finditer(prompt):
            tok = m.group(1)
            if tok.lower() not in cls._NOT_TICKERS:
                return tok.upper().replace(".", "-")
        caps = re.findall(r"\b[A-Z]{2,5}\b", prompt)
        caps = [c for c in caps if c not in {"DCF", "TV", "ETF", "MACRO"}]
        return caps[0] if caps else None

    @classmethod
    def identify_intent(cls, prompt: str) -> Tuple[str, Dict[str, Any]]:
        """Identifies target tool and extracts arguments from user voice or text prompt."""
        p_low = prompt.lower()
        args: Dict[str, Any] = {}

        # Detect Fire TV display routing
        is_tv_request = any(k in p_low for k in ["on the tv", "on tv", "on the big screen", "to the tv", "on the television"])
        args["is_tv_request"] = is_tv_request

        # Detect ticker
        tickers = ["SPY", "QQQ", "IWM", "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "TSLA", "TLT", "GLD"]
        found_ticker = None
        for t in tickers:
            if re.search(rf"\b{t.lower()}\b", p_low):
                found_ticker = t
                break

        # Equity report (checked first: "show the Apple report on the TV" is still an equity report)
        if any(k in p_low for k in cls.EQUITY_KEYWORDS):
            ticker = cls.extract_equity_ticker(prompt)
            if ticker is None and cls.requested_company(prompt):
                args["ticker"] = None                      # a name we can't map: ask, never report on another stock
                args["company"] = cls.requested_company(prompt)
            else:
                args["ticker"] = ticker or "AAPL"
            return "get_equity_report", args

        # Morning brief (after the equity check: "a market update on Apple" still wants the Apple report)
        if any(k in p_low for k in cls.BRIEF_KEYWORDS):
            return "get_morning_brief", args

        # Check explicit TV routing keywords
        if is_tv_request:
            if "nvda" in p_low or "danger" in p_low:
                return "check_nvda_danger_zone", args
            elif "fomc" in p_low or "shock" in p_low or "portfolio" in p_low:
                args["scenario"] = "hawkish_50bps"
                return "simulate_fomc_shock", args
            elif "regime" in p_low or "market" in p_low:
                return "get_macro_regime", args
            elif "signal" in p_low or "squeeze" in p_low:
                args["ticker"] = found_ticker or "SPY"
                return "scan_quant_signals", args

        # Check standard intents
        if any(pat in p_low for pat in cls.INTENT_KEYWORDS["fomc"]):
            scenario = "hawkish_50bps"
            if "cut" in p_low or "dovish" in p_low:
                scenario = "dovish_50bps"
            elif "stagflation" in p_low or "inversion" in p_low:
                scenario = "stagflation_inversion"
            elif any(k in p_low for k in ("liquidity", "crunch", "cascade", "flash crash", "dash for cash")):
                scenario = "liquidity_cascade"
            args["scenario"] = scenario
            return "simulate_fomc_shock", args

        for intent, patterns in cls.INTENT_KEYWORDS.items():
            if any(pat in p_low for pat in patterns):
                if intent == "var":
                    args["ticker"] = found_ticker or "SPY"
                    if "99" in p_low:
                        args["confidence"] = 99
                    elif "95" in p_low:
                        args["confidence"] = 95
                    if "60" in p_low:
                        args["days"] = 60
                    elif "90" in p_low:
                        args["days"] = 90
                    return "simulate_portfolio_risk", args
                elif intent == "signals":
                    args["ticker"] = found_ticker or "SPY"
                    return "scan_quant_signals", args
                elif intent == "regime":
                    return "get_macro_regime", args
                elif intent == "rates":
                    return "get_rates_and_spreads", args
                elif intent == "nvda":
                    return "check_nvda_danger_zone", args
                elif intent == "returns":
                    return "get_expected_returns", args

        return "get_macro_regime", {"is_tv_request": is_tv_request}

    @classmethod
    def generate_apl_document(
        cls,
        title: str,
        subtitle: str,
        sentiment: str,
        badges: List[Dict[str, str]],
        speech_text: str,
        footer: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generates an Alexa Presentation Language (APL) 2024.1 document
        optimized for Fire TV 1080p/4K and Echo Show viewports.
        """
        bg_colors = {
            "bullish": "#064e3b",
            "bearish": "#7f1d1d",
            "caution": "#78350f",
            "neutral": "#0f172a"
        }
        accent_colors = {
            "bullish": "#34d399",
            "bearish": "#f87171",
            "caution": "#fbbf24",
            "neutral": "#38bdf8"
        }
        bg = bg_colors.get(sentiment, "#0f172a")
        accent = accent_colors.get(sentiment, "#38bdf8")

        items = [
            {
                "type": "Container",
                "width": "100vw",
                "height": "100vh",
                "paddingLeft": "5vw",
                "paddingRight": "5vw",
                "paddingTop": "5vh",
                "paddingBottom": "5vh",
                "backgroundColor": bg,
                "items": [
                    {
                        "type": "Text",
                        "text": "⚡ MACROPULSE INSTITUTIONAL TV DESK",
                        "color": accent,
                        "fontSize": "24dp",
                        "fontWeight": "800",
                        "letterSpacing": "2dp"
                    },
                    {
                        "type": "Text",
                        "text": title,
                        "color": "#ffffff",
                        "fontSize": "48dp",
                        "fontWeight": "700",
                        "spacing": "12dp"
                    },
                    {
                        "type": "Text",
                        "text": subtitle,
                        "color": "#94a3b8",
                        "fontSize": "26dp",
                        "spacing": "8dp"
                    },
                    {
                        "type": "Container",
                        "direction": "row",
                        "spacing": "24dp",
                        "paddingTop": "32dp",
                        "items": [
                            {
                                "type": "Container",
                                "backgroundColor": "rgba(255, 255, 255, 0.08)",
                                "paddingLeft": "20dp",
                                "paddingRight": "20dp",
                                "paddingTop": "16dp",
                                "paddingBottom": "16dp",
                                "borderRadius": "12dp",
                                "items": [
                                    {
                                        "type": "Text",
                                        "text": b.get("label", "").upper(),
                                        "color": "#94a3b8",
                                        "fontSize": "18dp",
                                        "fontWeight": "600"
                                    },
                                    {
                                        "type": "Text",
                                        "text": b.get("value", ""),
                                        "color": "#ffffff",
                                        "fontSize": "32dp",
                                        "fontWeight": "700",
                                        "spacing": "6dp"
                                    }
                                ]
                            }
                            for b in badges[:4]
                        ]
                    }
                ] + ([{
                    "type": "Text",
                    "text": footer,
                    "color": "#cbd5e1",
                    "fontSize": "22dp",
                    "paddingTop": "28dp"
                }] if footer else [])
            }
        ]

        return {
            "type": "APL",
            "version": "2024.1",
            "mainTemplate": {
                "parameters": ["payload"],
                "items": items
            }
        }

    @classmethod
    def _error_result(cls, prompt: str, tool: str, title: str, subtitle: str, speech: str, error: str,
                      message: str) -> Dict[str, Any]:
        """A spoken, honest refusal in the same shape as a tool result (status "error")."""
        return {
            "status": "error", "prompt": prompt, "is_tv_request": False, "tool_selected": tool,
            "tool_args": {}, "spoken_response": speech,
            "display_card": {"title": title, "subtitle": subtitle, "badges": [], "sentiment": "neutral"},
            "apl_document": cls.generate_apl_document(title=title, subtitle=subtitle, sentiment="neutral",
                                                      badges=[], speech_text=speech),
            "raw_payload": {"status": "error", "error": error, "message": message},
            "latency_ms": 0, "timestamp": datetime.now().isoformat(),
        }

    @classmethod
    def execute(cls, prompt: str) -> Dict[str, Any]:
        """Dispatches prompt to a tool. If live market data is unavailable the result is an
        honest spoken error card (status "error"), never an answer from made-up numbers."""
        try:
            return cls._execute(prompt)
        except EquityReportUnsupported as e:
            speech = ("I can only build equity reports for US companies that file 10-K reports with the SEC. "
                      f"{str(e).split(':')[0]} isn't one of them, so I won't guess.")
            return cls._error_result(prompt, "get_equity_report", "Equity report not available", str(e)[:120],
                                     speech, "unsupported_ticker", str(e))
        except MarketDataUnavailable as e:
            logging.getLogger("MacroPulse-AlexaSkill").warning("Market data unavailable: %s", e)
            speech = "I can't reach live market data right now, so I won't guess. Please try again in a minute."
            return cls._error_result(prompt, "market_data_unavailable", "Market data unavailable",
                                     "Live data could not be fetched", speech, "market_data_unavailable", str(e))
        except Exception as e:                              # a bug must not end the Alexa session with no answer
            logging.getLogger("MacroPulse-AlexaSkill").exception("Tool failed for prompt %r", prompt)
            speech = "Something went wrong while building that answer, so I won't guess. Please try again later."
            return cls._error_result(prompt, "internal_error", "MacroPulse could not answer",
                                     "An internal error occurred", speech, "internal_error",
                                     f"{type(e).__name__}: {e}"[:200])

    @classmethod
    def _execute(cls, prompt: str) -> Dict[str, Any]:
        tool_name, args = cls.identify_intent(prompt)
        start_time = datetime.now()
        is_tv = args.get("is_tv_request", False)
        footer = None

        if tool_name == "get_equity_report" and args.get("ticker") is None:
            name = args.get("company", "that company")
            speech = (f"I couldn't match {name} to a stock ticker, so I won't guess. "
                      "Try the ticker, such as J N J, or a name like Johnson and Johnson.")
            return cls._error_result(prompt, "get_equity_report", "Which company?", f"No ticker found for '{name}'",
                                     speech, "unknown_company", name)

        if tool_name == "get_equity_report":
            raw = execute_get_equity_report(args.get("ticker", "AAPL"))
            up, rating, rg = raw["upside_prob_weighted"], raw["rating"], raw["macro_regime"]
            sc = raw["scenarios"]
            card = {
                "title": f"{raw['ticker']} Equity Report: {rating}",
                "subtitle": f"Fair value ${raw['fair_value_prob_weighted']:,.0f} ({up * 100:+.0f}%) · {rg['regime']} weights",
                "badges": [
                    {"label": "Price", "value": f"${raw['price']:,.2f}"},
                    {"label": "Fair Value", "value": f"${raw['fair_value_prob_weighted']:,.0f}"},
                    {"label": "Upside", "value": f"{up * 100:+.1f}%"},
                    {"label": "Weekly Trend", "value": raw["weekly_trend"].upper()},
                ],
                "sentiment": "bullish" if rating in ("Buy", "Overweight") else
                             ("bearish" if rating in ("Sell", "Underweight") else "neutral"),
            }
            footer = (f"Bear ${sc['Bear']['per_share']:,.0f} ({sc['Bear']['prob']:.0%}) · "
                      f"Base ${sc['Base']['per_share']:,.0f} ({sc['Base']['prob']:.0%}) · "
                      f"Bull ${sc['Bull']['per_share']:,.0f} ({sc['Bull']['prob']:.0%}) · "
                      f"Stop ${raw['levels']['stop']:,.0f} · Target ${raw['levels']['target1']:,.0f}")

        elif tool_name == "get_morning_brief":
            raw = execute_get_morning_brief()
            chg, spy, lead = raw["sp500_change_pct"], raw["spy_signal"], raw["signal_leaders"]
            card = {
                "title": "MacroPulse Morning Brief",
                "subtitle": (f"As of the {raw['as_of']} close" if raw["as_of"] else "Latest close")
                            + f" · Regime {raw['regime']}",
                "badges": [
                    {"label": "S&P 500", "value": (f"{raw['sp500_close']:,.0f} ({chg:+.1f}%)"
                                                   if chg is not None else "n/a")},
                    {"label": "Stress Score", "value": f"{raw['stress_score']:+.2f}"},
                    {"label": "10Y Yield", "value": f"{raw['treasury_10y']:.2f}%"},
                    {"label": "SPY Signal", "value": (f"{spy['signal']} {spy['conviction_score']:+d}" if spy else "n/a")},
                ],
                "sentiment": "bullish" if "Risk-On" in raw["regime"] else
                             ("bearish" if "Risk-Off" in raw["regime"] else "neutral"),
            }
            if lead:
                footer = (f"Daily scan {lead['scan_date']} · Buy: "
                          + (", ".join(r["ticker"] for r in lead["buy"]) or "–")
                          + " · Sell: " + (", ".join(r["ticker"] for r in lead["sell"]) or "–"))

        elif tool_name == "get_macro_regime":
            raw = execute_get_macro_regime()
            card = {
                "title": f"Macro Regime: {raw['regime']}",
                "subtitle": f"Stress Z-Score: {raw['stress_score']:+.2f}",
                "badges": [
                    {"label": "S&P 500", "value": f"${raw['sp500']:,.0f}"},
                    {"label": "10Y Yield", "value": f"{raw['treasury_10y_yield']:.2f}%"},
                    {"label": "VIX", "value": f"{raw['vix']:.1f}"},
                    {"label": "Months Up In Regime",
                     "value": f"{raw['regime_win_rate_pct']:.0f}%" if raw.get('regime_win_rate_pct') is not None else "n/a"}
                ],
                "sentiment": "bullish" if "Risk-On" in raw['regime'] else ("bearish" if "Risk-Off" in raw['regime'] else "neutral")
            }

        elif tool_name == "simulate_fomc_shock":
            scenario = args.get("scenario", "hawkish_50bps")
            port = BrokeragePortfolio.from_preset("Macro Balanced (60/40 Modern)", 1_000_000.0)
            raw = port.simulate_fomc_shock(scenario)
            card = {
                "title": f"FOMC Shock: {raw['scenario_title']}",
                "subtitle": f"Portfolio Impact: {raw['total_pnl_pct']:+.2f}% (${raw['total_pnl_dollar']:+,.0f})",
                "badges": [
                    {"label": "PnL Return", "value": f"{raw['total_pnl_pct']:+.1f}%"},
                    {"label": "PnL Dollar", "value": f"${raw['total_pnl_dollar']:+,.0f}"},
                    {"label": "Stressed Value", "value": f"${raw['stressed_portfolio_value']:,.0f}"},
                    {"label": "Scenario", "value": scenario.upper().replace('_', ' ')}
                ],
                "sentiment": "bearish" if raw['total_pnl_pct'] < 0 else "bullish"
            }

        elif tool_name == "get_rates_and_spreads":
            raw = execute_get_rates_and_spreads()
            card = {
                "title": f"10Y Yield: {raw['treasury_10y']:.2f}%",
                "subtitle": f"Curve Slope: {raw['curve_slope_bps']:+.0f} bps ({raw['curve_status']})",
                "badges": [
                    {"label": "10Y Treasury", "value": f"{raw['treasury_10y']:.2f}%"},
                    {"label": "Short Rate", "value": f"{raw['short_rate']:.2f}%"},
                    {"label": "Credit Spread (Baa-Aaa)",
                     "value": f"{raw['credit_spread_bps']:.0f} bps" if raw.get('credit_spread_bps') is not None else "n/a"},
                    {"label": "Curve Status", "value": raw['curve_status'].upper()}
                ],
                "sentiment": "neutral"
            }

        elif tool_name == "simulate_portfolio_risk":
            t_args = {k: v for k, v in args.items() if k != "is_tv_request"}
            raw = execute_simulate_portfolio_risk(**t_args)
            card = {
                "title": f"Monte Carlo Risk ({raw['ticker']})",
                "subtitle": f"{raw['paths_simulated']:,} Paths over {raw['days_horizon']} Trading Days",
                "badges": [
                    {"label": f"VaR {raw['confidence_level']}%", "value": f"{raw['var_pct']:+.1f}%"},
                    {"label": "Expected Shortfall (CVaR)", "value": f"{raw['cvar_pct']:+.1f}%"},
                    {"label": "Median Return", "value": f"{raw['median_return_pct']:+.1f}%"},
                    {"label": "Current Price", "value": f"${raw['current_price']:,.2f}"}
                ],
                "sentiment": "bearish" if raw['var_pct'] < -7.0 else "neutral"
            }

        elif tool_name == "check_nvda_danger_zone":
            raw = execute_check_nvda_danger_zone()
            card = {
                "title": f"Nvidia Danger Zone: {raw['danger_level']}",
                "subtitle": f"Danger Index: {raw['danger_index']:.3f} / 1.0",
                "badges": [
                    {"label": "NVDA Price", "value": f"${raw['current_price']:,.2f}"},
                    {"label": "RSI (14)", "value": f"{raw['rsi_14']:.1f}"},
                    {"label": "SMA50 Gap", "value": f"{raw['sma50_distance_pct']:+.1f}%"},
                    {"label": "Relative Volume", "value": f"{raw['relative_volume']:.1f}×"}
                ],
                "sentiment": "bearish" if "DANGER" in raw['danger_level'] else ("caution" if "CAUTION" in raw['danger_level'] else "bullish")
            }

        elif tool_name == "scan_quant_signals":
            t_args = {k: v for k, v in args.items() if k != "is_tv_request"}
            raw = execute_scan_quant_signals(**t_args)
            card = {
                "title": f"Quant Signal: {raw['signal']}",
                "subtitle": f"{raw['ticker']} Conviction Score: {raw['conviction_score']:+d}",
                "badges": [
                    {"label": "Signal", "value": raw['signal']},
                    {"label": "20d Realized Vol", "value": f"{raw['realized_vol_20d_pct']:.1f}%"},
                    {"label": "BB Squeeze", "value": "ACTIVE ⚡" if raw['bb_squeeze_active'] else "Normal"},
                    {"label": "Price", "value": f"${raw['price']:,.2f}"}
                ],
                "sentiment": "bullish" if "BUY" in raw['signal'] else ("bearish" if "SELL" in raw['signal'] else "neutral")
            }

        elif tool_name == "get_expected_returns":
            raw = execute_get_expected_returns()
            card = {
                "title": "Reference Expected Return",
                "subtitle": "12-Month S&P 500 (static reference estimate)",
                "badges": [
                    {"label": "Expected Return", "value": f"{raw['expected_return_pct']:+.1f}%"},
                    {"label": "1σ Lower Bound", "value": f"{raw['lower_1sigma_pct']:+.1f}%"},
                    {"label": "1σ Upper Bound", "value": f"{raw['upper_1sigma_pct']:+.1f}%"},
                    {"label": "Horizon", "value": "12 Months"}
                ],
                "sentiment": "bullish" if raw['expected_return_pct'] > 6.0 else "neutral"
            }

        else:
            # Unrecognised tool: fall back to the macro regime (the voice
            # analyst that used to answer here was removed with Alexa).
            raw = execute_get_macro_regime()
            card = {
                "title": f"Market Regime: {raw['regime']}",
                "subtitle": f"S&P 500 {raw['sp500']:,.0f} · Stress Score {raw['stress_score']}",
                "badges": [
                    {"label": "Regime", "value": raw['regime']},
                    {"label": "10Y Treasury", "value": f"{raw['treasury_10y_yield']}%"},
                    {"label": "VIX", "value": f"{raw['vix']}"},
                    {"label": "Desk", "value": "Institutional"}
                ],
                "sentiment": "neutral"
            }

        latency_ms = int((datetime.now() - start_time).total_seconds() * 1000)
        spoken_text = raw.get("alexa_spoken_response", "")
        if is_tv:
            spoken_text = f"Displaying {card['title']} on your TV. " + spoken_text

        # Build APL directive
        apl_doc = cls.generate_apl_document(
            title=card["title"],
            subtitle=card["subtitle"],
            sentiment=card.get("sentiment", "neutral"),
            badges=card.get("badges", []),
            speech_text=spoken_text,
            footer=footer,
        )

        return {
            "status": "success",
            "prompt": prompt,
            "is_tv_request": is_tv,
            "tool_selected": tool_name,
            "tool_args": args,
            "spoken_response": spoken_text,
            "display_card": card,
            "apl_document": apl_doc,
            "raw_payload": raw,
            "latency_ms": latency_ms,
            "timestamp": datetime.now().isoformat()
        }

    @classmethod
    def handle_ask_request(cls, request_body: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handles official Alexa Skills Kit (ASK) JSON webhook requests
        from Amazon Alexa Cloud Services.
        """
        req_type = request_body.get("request", {}).get("type", "LaunchRequest")
        
        if req_type == "LaunchRequest":
            speech = ("Welcome to MacroPulse. You can ask for your morning brief, today's market regime, say show "
                      "the NVDA Danger Zone on the TV, or ask for an equity report on a stock like Apple.")
            return {
                "version": "1.0",
                "response": {
                    "outputSpeech": {"type": "PlainText", "text": speech},
                    "shouldEndSession": False
                }
            }

        elif req_type == "IntentRequest":
            intent = request_body.get("request", {}).get("intent", {})
            intent_name = intent.get("name", "")

            if intent_name in ["AMAZON.StopIntent", "AMAZON.CancelIntent"]:
                return {
                    "version": "1.0",
                    "response": {
                        "outputSpeech": {"type": "PlainText", "text": "Goodbye from MacroPulse."},
                        "shouldEndSession": True
                    }
                }
            elif intent_name == "AMAZON.HelpIntent":
                return {
                    "version": "1.0",
                    "response": {
                        "outputSpeech": {
                            "type": "PlainText",
                            "text": "You can ask for your morning brief, today's market regime, check the NVDA danger zone on your TV, or simulate an FOMC rate shock test. To hear the brief every morning, add 'ask MacroPulse for my morning brief' to an Alexa routine."
                        },
                        "shouldEndSession": False
                    }
                }

            # Map custom intents
            if intent_name == "MacroRegimeIntent":
                prompt = "Alexa, ask MacroPulse for today's market regime"
            elif intent_name == "ShowOnTvIntent":
                target_slot = intent.get("slots", {}).get("TargetView", {}).get("value", "NVDA Danger Zone")
                prompt = f"Alexa, show {target_slot} on the TV"
            elif intent_name == "PortfolioShockTestIntent":
                scenario_slot = intent.get("slots", {}).get("Scenario", {}).get("value", "hawkish_50bps")
                prompt = f"Alexa, run FOMC {scenario_slot} shock test"
            elif intent_name == "NvdaDangerZoneIntent":
                prompt = "Alexa, check if Nvidia is in the Danger Zone"
            elif intent_name == "MorningBriefIntent":
                prompt = "Alexa, give me my morning brief"
            elif intent_name == "EquityReportIntent":
                ticker_slot = intent.get("slots", {}).get("Ticker", {}).get("value", "AAPL")
                prompt = f"Alexa, give me an equity report on {ticker_slot}"
            elif intent_name == "QuantSignalIntent":
                ticker_slot = intent.get("slots", {}).get("Ticker", {}).get("value", "SPY")
                prompt = f"Alexa, scan quant signals on {ticker_slot}"
            else:
                prompt = "Alexa, what is today's market regime?"

            res = cls.execute(prompt)
            spoken = res["spoken_response"]
            apl = res["apl_document"]

            response_payload = {
                "version": "1.0",
                "response": {
                    "outputSpeech": {"type": "PlainText", "text": spoken},
                    "card": {
                        "type": "Standard",
                        "title": res["display_card"]["title"],
                        "text": res["display_card"]["subtitle"]
                    },
                    "directives": [
                        {
                            "type": "Alexa.Presentation.APL.RenderDocument",
                            "token": f"macropulse-{res['tool_selected']}",
                            "document": apl
                        }
                    ],
                    "shouldEndSession": True
                }
            }
            return response_payload

        return {
            "version": "1.0",
            "response": {
                "outputSpeech": {"type": "PlainText", "text": "MacroPulse session completed."},
                "shouldEndSession": True
            }
        }
