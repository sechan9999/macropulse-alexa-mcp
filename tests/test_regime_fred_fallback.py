"""
tests/test_regime_fred_fallback.py
─────────────────────────────────────────────────────────────────
A FRED timeout must not wipe out the regime or the stored mart:
  * the last real FRED values in the stored mart are used (labelled "stored copy", at most 3 months old)
  * a frame without live FRED data is never written over the mart
"""
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from src import macro_data
from src.macro_model import (UNAVAILABLE, add_regime, attach_live_or_stored_fred, find_fred_key,
                             stored_fred_series)
from tests._macro_fakes import fake_fred
from tests.test_macro_live_first import _daily


def _mart(last="today", source="FRED:BAA-AAA"):
    end = pd.Timestamp.today().normalize().replace(day=1) if last == "today" else pd.Timestamp(last)
    idx = pd.date_range(end=end, periods=200, freq="MS")
    return pd.DataFrame({"sp500": np.linspace(1000, 5000, 200),
                         "credit_spread": 0.01 + 0.002 * np.sin(np.arange(200) / 7),
                         "_credit_source": source, "yc_slope": 0.005, "_slope_source": "FRED:T10Y2Y"},
                        index=idx)


class TestStoredFredSeries(unittest.TestCase):
    def test_reads_percent_from_fred_rows(self):
        spread, slope = stored_fred_series(_mart(), as_of=pd.Timestamp.today())
        self.assertAlmostEqual(spread.iloc[-1], 100 * (0.01 + 0.002 * np.sin(199 / 7)))
        self.assertAlmostEqual(slope.iloc[-1], 0.5)

    def test_ignores_rows_that_are_not_fred(self):
        self.assertEqual(stored_fred_series(_mart(source="unavailable"))[0], None)
        self.assertEqual(stored_fred_series(_mart(source="proxy"))[0], None)

    def test_old_copy_is_not_used(self):
        spread, _ = stored_fred_series(_mart(last="2025-01-01"), as_of=pd.Timestamp("2026-12-01"))
        self.assertIsNone(spread)

    def test_none_mart(self):
        self.assertEqual(stored_fred_series(None), (None, None))


class TestAttachLiveOrStored(unittest.TestCase):
    def setUp(self):
        idx = pd.date_range("2005-01-01", pd.Timestamp.today().normalize(), freq="MS")
        rng = np.random.default_rng(3)
        self.df = pd.DataFrame({"realized_vol_12m": 0.15 + rng.normal(0, 0.02, len(idx))}, index=idx)

    def test_live_wins(self):
        live = fake_fred()
        out = attach_live_or_stored_fred(self.df, live, stored_fred_series(_mart()))
        self.assertEqual(out["_credit_source"].iloc[-1], "FRED:BAA-AAA")

    def test_stored_fills_a_live_failure_and_regime_is_classified(self):
        stored = (fake_fred()[0], fake_fred()[1])
        out = add_regime(attach_live_or_stored_fred(self.df, (None, None), stored))
        self.assertEqual(out["_credit_source"].iloc[-1], "FRED:BAA-AAA (stored copy)")
        self.assertNotEqual(out["regime"].iloc[-1], UNAVAILABLE)

    def test_neither_stays_unavailable(self):
        out = add_regime(attach_live_or_stored_fred(self.df, (None, None), (None, None)))
        self.assertEqual(out["regime"].iloc[-1], UNAVAILABLE)
        self.assertEqual(out["_credit_source"].iloc[-1], "unavailable")


class TestMacroDataFredDown(unittest.TestCase):
    def _run(self, fred):
        saver = mock.MagicMock()
        with mock.patch.object(macro_data, "_BQ_OK", True), \
             mock.patch.object(macro_data, "load_macro_from_bigquery", return_value=_mart(), create=True), \
             mock.patch.object(macro_data, "save_macro_to_bigquery", saver, create=True), \
             mock.patch.object(macro_data, "_try_load_fred_series", return_value=fred), \
             mock.patch.object(macro_data.yf, "download", side_effect=_daily):
            df = macro_data.load_macro.__wrapped__()
        return df, saver

    def test_fred_timeout_uses_stored_copy_and_does_not_overwrite_mart(self):
        df, saver = self._run((None, None))
        self.assertEqual(df["_credit_source"].iloc[-1], "FRED:BAA-AAA (stored copy)")
        self.assertNotEqual(df["regime"].iloc[-1], UNAVAILABLE)
        saver.assert_not_called()

    def test_live_fred_saves_mart(self):
        df, saver = self._run(fake_fred())
        self.assertEqual(df["_credit_source"].iloc[-1], "FRED:BAA-AAA")
        saver.assert_called_once()


class TestFindFredKey(unittest.TestCase):
    def test_top_level(self):
        self.assertEqual(find_fred_key({"FRED_API_KEY": "k1"}, environ={}), ("k1", "secrets (top level)"))

    def test_lower_case_name(self):
        self.assertEqual(find_fred_key({"fred_api_key": "k1"}, environ={})[0], "k1")

    def test_key_written_below_a_table_header(self):
        # FRED_API_KEY placed after [gcp_service_account] in TOML belongs to that table
        secrets = {"gcp_service_account": {"type": "service_account", "FRED_API_KEY": "k2"}}
        key, where = find_fred_key(secrets, environ={})
        self.assertEqual(key, "k2")
        self.assertEqual(where, "secrets [gcp_service_account] section")
        self.assertNotIn("k2", where)

    def test_environment_then_none(self):
        self.assertEqual(find_fred_key({}, environ={"FRED_API_KEY": "k3"}), ("k3", "environment"))
        self.assertEqual(find_fred_key({"FRED_API_KEY": "  "}, environ={}), (None, "not found"))
        self.assertEqual(find_fred_key(None, environ={}), (None, "not found"))


if __name__ == "__main__":
    unittest.main()
