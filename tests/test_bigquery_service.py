"""
tests/test_bigquery_service.py — credential gate in src/bigquery_service.py.

No GCP calls: the BigQuery client, google.auth and the service-account loader are replaced
with mocks, so the test runs with or without the Google libraries installed.
"""
import sys
import types
import unittest
from unittest import mock

import src.bigquery_service as bq


class TestBigQueryCredentialGate(unittest.TestCase):
    def setUp(self):
        self.fake_bigquery = mock.MagicMock()
        for name, value in (("_BQ_AVAILABLE", True), ("bigquery", self.fake_bigquery),
                            ("_EXPLICIT_CREDENTIALS", None), ("_ADC_FOUND", None)):
            patcher = mock.patch.object(bq, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _patch_google_auth(self, default):
        auth = types.ModuleType("google.auth")
        auth.default = default
        google = sys.modules.get("google") or types.ModuleType("google")
        patcher = mock.patch.dict(sys.modules, {"google": google, "google.auth": auth})
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher2 = mock.patch.object(google, "auth", auth, create=True)
        patcher2.start()
        self.addCleanup(patcher2.stop)

    def test_not_ready_without_library(self):
        with mock.patch.object(bq, "_BQ_AVAILABLE", False):
            self.assertFalse(bq.is_bigquery_ready())

    def test_not_ready_without_credentials(self):
        default = mock.Mock(side_effect=Exception("no ADC"))
        self._patch_google_auth(default)
        self.assertFalse(bq.is_bigquery_ready())
        self.assertFalse(bq.is_bigquery_ready())
        default.assert_called_once()          # the ADC lookup is cached

    def test_ready_with_adc(self):
        self._patch_google_auth(mock.Mock(return_value=(object(), "proj")))
        self.assertTrue(bq.is_bigquery_ready())

    def test_explicit_credentials_used_by_client(self):
        creds = object()
        sa = types.ModuleType("google.oauth2.service_account")
        sa.Credentials = mock.Mock()
        sa.Credentials.from_service_account_info.return_value = creds
        oauth2 = types.ModuleType("google.oauth2")
        oauth2.service_account = sa
        google = sys.modules.get("google") or types.ModuleType("google")
        with mock.patch.dict(sys.modules, {"google": google, "google.oauth2": oauth2,
                                           "google.oauth2.service_account": sa}), \
             mock.patch.object(google, "oauth2", oauth2, create=True):
            self.assertTrue(bq.configure_credentials({"type": "service_account"}))
        self.assertTrue(bq.is_bigquery_ready())
        client, proj, ok = bq.get_client("my-proj")
        self.assertTrue(ok)
        self.fake_bigquery.Client.assert_called_once_with(project="my-proj", credentials=creds)

    def test_empty_secret_is_ignored(self):
        self.assertFalse(bq.configure_credentials(None))
        self.assertIsNone(bq._EXPLICIT_CREDENTIALS)


if __name__ == "__main__":
    unittest.main()
