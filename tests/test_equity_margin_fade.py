"""
tests/test_equity_margin_fade.py
─────────────────────────────────────────────────────────────────
Normalized FCFF margin rule (GOOGL Dec 2026 report: TTM FCFF margin 4.7% after the capex surge, held for
10 years and in the terminal value, gave a $35 base value vs a $289 price; FY2021-25 margins were 18-26%).

  * TTM margin below the median FCFF margin of the last 5 fiscal years -> fades linearly to that median by
    year 5, flat after (terminal value included)
  * TTM margin at or above the median, a user override, or fade years 0 -> flat margin (old behaviour)
  * scenarios scale the whole margin path; the reverse DCF still reproduces the price
  * the Excel model, recalculated by LibreOffice, reproduces the faded DCF (skipped without soffice)
Offline: SEC facts, prices and splits are injected.
"""
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from src.equity_report.config import DCFAssumptions
from src.equity_report.engine import analysis, dcf
from tests.test_equity_valuation import _fixture_bundle


def _capex_surge_bundle():
    """Fixture with FY2022-24 FCFF margins of 35-37% and a TTM margin of 24.3% (capex surge)."""
    b = _fixture_bundle()
    fin = b["financials"]
    for fy, cfo in (("2022", 45.0), ("2023", 50.0), ("2024", 55.0)):
        fin.loc[fy, ["operating_cf", "capex", "interest_expense"]] = [cfo, 10.0, 0.0]
    return b


def _fy_margins(b):
    f = b["financials"]
    return (f["operating_cf"] - f["capex"] + f["interest_expense"].abs() * 0.75) / f["revenue"]


class TestMarginPath(unittest.TestCase):
    def test_linear_fade_then_flat(self):
        m = dcf.margin_path(0.05, 0.20, 10, 5)
        np.testing.assert_allclose(m[:5], [0.08, 0.11, 0.14, 0.17, 0.20])
        np.testing.assert_allclose(m[5:], 0.20)

    def test_no_target_or_no_fade_is_flat(self):
        np.testing.assert_allclose(dcf.margin_path(0.05, None, 10, 5), 0.05)
        np.testing.assert_allclose(dcf.margin_path(0.05, 0.20, 10, 0), 0.05)

    def test_value_uses_the_path_and_terminal_margin(self):
        inp = dcf.DCFInputs(1000, 0.05, 0.10, 0.025, 0.10, 10, 200, 10, 450, 0.3, 2.0, 0.20, 5)
        v = dcf.value(inp)
        np.testing.assert_allclose(v["fcf"], v["revenue"] * dcf.margin_path(0.05, 0.20, 10, 5))
        self.assertAlmostEqual(v["tv"], v["revenue"][-1] * 0.20 * 1.025 / 0.075)
        flat = dcf.value(replace(inp, margin_target=None, margin_fade_years=0))
        self.assertGreater(v["per_share"], flat["per_share"])

    def test_reverse_dcf_with_fade_reproduces_the_price(self):
        inp = dcf.DCFInputs(1000, 0.05, 0.10, 0.025, 0.10, 10, 200, 10, 450, 0.3, 2.0, 0.20, 5)
        g, w = dcf.implied_growth(inp), dcf.implied_wacc(inp)
        self.assertAlmostEqual(dcf.value(replace(inp, growth_high=g))["per_share"], 450, places=6)
        self.assertAlmostEqual(dcf.value(replace(inp, wacc=w))["per_share"], 450, places=6)

    def test_normalized_margin_needs_three_years(self):
        b = _capex_surge_bundle()
        fin = b["financials"].copy()
        fin["fcf_margin"] = _fy_margins(b)
        m, yrs = dcf.normalized_fcf_margin(fin)
        self.assertAlmostEqual(m, float(fin["fcf_margin"].median()))
        self.assertEqual([str(y) for y in yrs], ["2022", "2023", "2024", "2025"])
        self.assertTrue(np.isnan(dcf.normalized_fcf_margin(fin.iloc[-2:])[0]))


class TestBuildWithFade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.b = _capex_surge_bundle()
        cls.v = dcf.build(cls.b)

    def test_ttm_below_median_fades_to_the_median(self):
        a = self.v["assumptions"]
        ttm = (42 - 10 + 2.7 * 0.75) / 140
        self.assertAlmostEqual(a["fcf_margin_used"], ttm)
        self.assertAlmostEqual(a["fcf_margin_target"], float(_fy_margins(self.b).median()))
        self.assertEqual(a["fcf_margin_fade_years"], 5)
        self.assertIn("fading linearly", a["fcf_margin_source"])
        self.assertTrue(any(n.startswith("FCFF margin: the TTM margin") for n in self.v["notes"]))
        np.testing.assert_allclose(self.v["base"]["margin"][4:], a["fcf_margin_target"])

    def test_scenarios_scale_the_whole_path(self):
        a, inp = self.v["assumptions"], self.v["inputs"]
        bull = dcf.value(dcf.DCFInputs(**{**inp, "growth_high": inp["growth_high"] + self.v["scenarios"]["Bull"]["d_growth"],
                                          "fcf_margin": inp["fcf_margin"] * 1.2,
                                          "margin_target": a["fcf_margin_target"] * 1.2, "wacc": inp["wacc"] - 0.01}))
        self.assertAlmostEqual(self.v["scenarios"]["Bull"]["per_share"], bull["per_share"], places=9)

    def test_fade_raises_value_vs_flat_ttm(self):
        flat = dcf.build(self.b, DCFAssumptions(margin_fade_years=0))
        self.assertIsNone(flat["assumptions"]["fcf_margin_target"])
        self.assertGreater(self.v["base"]["per_share"], flat["base"]["per_share"])

    def test_override_is_flat(self):
        v = dcf.build(self.b, DCFAssumptions(fcf_margin=0.10))
        self.assertIsNone(v["assumptions"]["fcf_margin_target"])
        np.testing.assert_allclose(v["base"]["margin"], 0.10)

    def test_ttm_above_median_stays_flat(self):
        v = dcf.build(_fixture_bundle())          # one fiscal year of margins: no normalized margin
        self.assertIsNone(v["assumptions"]["fcf_margin_target"])
        b = _capex_surge_bundle()
        b["financials"].loc[["2022", "2023", "2024"], "capex"] = 40.0   # FY margins 5-14%, below the 24.3% TTM
        v = dcf.build(b)
        self.assertIsNone(v["assumptions"]["fcf_margin_target"])
        np.testing.assert_allclose(v["base"]["margin"], v["assumptions"]["fcf_margin_used"])


@unittest.skipIf(shutil.which("soffice") is None, "LibreOffice not installed")
class TestExcelWithFade(unittest.TestCase):
    def test_libreoffice_recalc_matches_python(self):
        from openpyxl import load_workbook
        from src.equity_report.render import excel
        rep = analysis.analyze(_capex_surge_bundle())
        v = rep.val
        self.assertIsNotNone(v["assumptions"]["fcf_margin_target"])
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "m.xlsx"
            src.write_bytes(excel.build(rep))
            subprocess.run(["soffice", "--headless", "--convert-to", "xlsx", "--outdir", str(Path(d) / "calc"), str(src)],
                           check=True, capture_output=True, timeout=180)
            wb = load_workbook(Path(d) / "calc" / "m.xlsx", data_only=True)
        self.assertAlmostEqual(wb["Assumptions"]["B41"].value, v["assumptions"]["fcf_margin_target"], places=9)
        self.assertAlmostEqual(wb["DCF"]["C8"].value * 1e6, v["base"]["fcf"][0], places=4)
        self.assertAlmostEqual(wb["DCF"]["L8"].value * 1e6, v["base"]["fcf"][-1], places=4)
        self.assertAlmostEqual(wb["DCF"]["B18"].value, v["base"]["per_share"], places=6)
        self.assertAlmostEqual(wb["Scenarios"]["I8"].value, v["expected_per_share"], places=6)
        for k, r in (("Bear", 5), ("Base", 6), ("Bull", 7)):
            self.assertAlmostEqual(wb["Scenarios"][f"I{r}"].value, v["scenarios"][k]["per_share"], places=6)
        sens = [wb["Sensitivity"].cell(r, c).value for r in range(5, 10) for c in range(2, 7)]
        self.assertAlmostEqual(min(sens), v["sensitivity"].values.min(), places=6)


if __name__ == "__main__":
    unittest.main()
