"""
tests/test_equity_review_fixes.py
─────────────────────────────────────────────────────────────────
Fixes from a review of the Dec 2026 AVGO report (rating Sell, DCF $218 vs a $390 price):
  * year-1 growth without a 10-Q = latest fiscal-year y/y growth, not the multi-year CAGR
  * beta: 2y weekly and 5y monthly regressions weighted 2:5 by window length
  * sensitivity grid spans WACC ±2pp
  * touch probabilities: drift note states the log drift (vol drag), values to one decimal
  * 52-week range uses the same daily highs/lows as the 1-year Fibonacci
  * short-interest penalty only when short interest is material (>= 3% of float)
Offline: synthetic bundles only.
"""
import copy
import unittest

import numpy as np

from src.equity_report.engine import analysis, dcf, synthetic


def _no_ttm_bundle():
    b = copy.deepcopy(synthetic.stock_bundle())
    b["ttm"] = None
    return b


class TestGrowthWithoutTenQ(unittest.TestCase):
    def test_latest_fiscal_year_growth(self):
        b = _no_ttm_bundle()
        v = dcf.build(b)
        rev = v["history"]["revenue"].dropna()
        want = float(np.clip(rev.iloc[-1] / rev.iloc[-2] - 1, -0.10, 0.50))
        self.assertAlmostEqual(v["assumptions"]["growth_high_used"], want)
        self.assertIn("latest fiscal-year revenue growth", v["assumptions"]["growth_source"])

    def test_clip_still_applies(self):
        b = _no_ttm_bundle()
        fin = b["financials"]
        fin.loc[fin.index[-1], "revenue"] = fin["revenue"].iloc[-2] * 1.9
        v = dcf.build(b)
        self.assertAlmostEqual(v["assumptions"]["growth_high_used"], 0.50)
        self.assertTrue(any("clipped" in n for n in v["notes"]))


class TestSensitivityGrid(unittest.TestCase):
    def test_wacc_rows_span_two_points(self):
        v = dcf.build(synthetic.stock_bundle())
        w = np.array(v["sensitivity"].index, float)
        self.assertAlmostEqual(w[0], v["assumptions"]["wacc"] - 0.02, places=4)
        self.assertAlmostEqual(w[-1], v["assumptions"]["wacc"] + 0.02, places=4)
        self.assertAlmostEqual(float(v["sensitivity"].iloc[2, 2]), v["base"]["per_share"], places=6)


class TestRange52w(unittest.TestCase):
    def test_matches_fibonacci_swing(self):
        b = synthetic.stock_bundle()
        r = dcf.build(b)["range_52w"]
        fib = analysis.fibonacci(b["prices"])
        self.assertAlmostEqual(r["low"], fib["swing_low"])
        self.assertAlmostEqual(r["high"], fib["swing_high"])


class TestShortInterestRule(unittest.TestCase):
    def _score(self, chg, lvl):
        ctx = copy.deepcopy(analysis.analyze(synthetic.stock_bundle()).ctx)
        ctx["money_flow"]["positioning"] = {"short_change_vs_prior_month": chg, "short_pct_float": lvl}
        return analysis.rule_opinion(ctx)

    def test_small_short_interest_is_ignored(self):
        self.assertNotIn("short interest", self._score(0.16, 0.013)["basis"])

    def test_material_short_interest_counts(self):
        a, b = self._score(0.16, 0.05), self._score(0.16, 0.013)
        self.assertIn("short interest -0.5", a["basis"])
        self.assertAlmostEqual(b["score"] - a["score"], 0.5)

    def test_unknown_level_keeps_old_rule(self):
        self.assertIn("short interest -0.5", self._score(0.16, None)["basis"])


class TestDriftNote(unittest.TestCase):
    def test_note_states_log_drift(self):
        ctx = copy.deepcopy(analysis.analyze(synthetic.stock_bundle()).ctx)
        ctx["volatility_annual"] = 0.50
        ctx["drift"] = {"source": "x", "as_of": "2026-12-01", "market_expected_return": 0.096,
                        "stock_expected_return": 0.119, "log_drift": float(np.log1p(0.119) - 0.125)}
        note = analysis._drift_note(ctx)
        self.assertIn("ν = ln(1 + E[R]) − σ²/2 = -1.3%", note)
        self.assertIn("drag", note)


if __name__ == "__main__":
    unittest.main()
