"""
Google Cloud Storage data-lake service for Macro Pulse (hf-macro-dashboard).

Replaces src/aws_datalake.py (S3). The app writes whole computed dataframes
(macro factors, quant signals) and reads them back whole — no ad-hoc SQL — so
a Parquet object in GCS is the right fit, not BigQuery's query engine. Each
"mart" is a single Parquet object under gs://<bucket>/<prefix>/<name>.parquet,
overwritten in place.

Configuration (all optional — with no credentials the app runs on live
yfinance/local and the data lake reports "Standby"):
    MACROPULSE_GCS_BUCKET   bucket to use, default "macropulse-datalake-510410"
                            (project electoral-hub-510410, us-central1)
    MACROPULSE_GCS_PREFIX   object prefix, default "macropulse"
    GCP_PROJECT / GOOGLE_CLOUD_PROJECT   project, default "electoral-hub-510410"
    MACROPULSE_GCP_SA_JSON  service-account key as a JSON string. This is how
                            Streamlit Community Cloud supplies credentials:
                            put it in Streamlit secrets under the same name
                            (app.py bridges st.secrets into the environment).
                            On Cloud Run / locally, Application Default
                            Credentials are used instead and no secret is needed.
"""

import io
import json
import os
import datetime
from typing import Any, Dict, Optional, Tuple

import pandas as pd

_GCS_AVAILABLE = False
try:
    from google.cloud import storage
    from google.api_core import exceptions as _gcs_exceptions
    _GCS_AVAILABLE = True
except ImportError:  # pragma: no cover
    storage = None  # type: ignore
    _gcs_exceptions = None  # type: ignore

DEFAULT_BUCKET = "macropulse-datalake-510410"
DEFAULT_PROJECT = "electoral-hub-510410"
_PREFIX = os.getenv("MACROPULSE_GCS_PREFIX", "macropulse").strip("/")
_MACRO_KEY = "macro_factors.parquet"
_QUANT_KEY = "quant_signals.parquet"

_client = None  # lazily constructed, reused across calls in this process


def _bucket(bucket: Optional[str] = None) -> str:
    return bucket or os.getenv("MACROPULSE_GCS_BUCKET", DEFAULT_BUCKET)


def _project() -> str:
    return (os.getenv("GCP_PROJECT") or os.getenv("GOOGLE_CLOUD_PROJECT")
            or DEFAULT_PROJECT)


def _key(name: str) -> str:
    return f"{_PREFIX}/{name}" if _PREFIX else name


def _has_credentials() -> bool:
    """Cheap gate: a secret/env credential or a runtime ADC source exists."""
    if os.getenv("MACROPULSE_GCP_SA_JSON") or os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        return True
    if os.getenv("K_SERVICE"):  # Cloud Run: metadata-server ADC
        return True
    adc = os.path.expanduser("~/.config/gcloud/application_default_credentials.json")
    return os.path.exists(adc)


def is_datalake_available() -> bool:
    """True when google-cloud-storage is installed, a bucket is configured,
    and some credential source is present. Real connectivity is checked in
    get_datalake_status(); reads/writes fail soft on missing credentials."""
    return _GCS_AVAILABLE and bool(_bucket()) and _has_credentials()


def _make_client():
    sa_json = os.getenv("MACROPULSE_GCP_SA_JSON")
    if sa_json:
        from google.oauth2 import service_account
        info = json.loads(sa_json)
        creds = service_account.Credentials.from_service_account_info(info)
        return storage.Client(project=info.get("project_id") or _project(),
                              credentials=creds)
    return storage.Client(project=_project())


def get_client(bucket: Optional[str] = None) -> Tuple[Optional[Any], str, bool]:
    """Return (gcs_client, bucket, ok). ok is False if the library, bucket,
    or credentials are missing."""
    global _client
    b = _bucket(bucket)
    if not _GCS_AVAILABLE or not b or not _has_credentials():
        return None, b, False
    try:
        if _client is None:
            _client = _make_client()
        return _client, b, True
    except Exception:
        return None, b, False


def get_datalake_status(bucket: Optional[str] = None, prefix: str = _PREFIX) -> Dict[str, Any]:
    """Check connectivity and list the mart objects under the prefix."""
    client, b, ok = get_client(bucket)
    if not ok or client is None:
        return {"connected": False, "bucket": b, "prefix": prefix, "tables": [],
                "error": "google-cloud-storage missing or no GCP credentials configured"}
    try:
        blobs = client.list_blobs(b, prefix=f"{prefix}/" if prefix else "")
        tables = [os.path.basename(blob.name) for blob in blobs
                  if blob.name.endswith(".parquet")]
        return {"connected": True, "bucket": b, "prefix": prefix, "tables": tables, "error": None}
    except Exception as e:
        return {"connected": False, "bucket": b, "prefix": prefix, "tables": [], "error": str(e)}


def _put_parquet(df: pd.DataFrame, key: str, bucket: Optional[str] = None) -> bool:
    client, b, ok = get_client(bucket)
    if not ok or client is None:
        return False
    try:
        buf = io.BytesIO()
        df.to_parquet(buf, engine="pyarrow", index=False)
        blob = client.bucket(b).blob(key)
        blob.upload_from_string(buf.getvalue(), content_type="application/octet-stream")
        return True
    except Exception as e:
        print(f"[GCS] Failed to write {key}: {e}")
        return False


def _get_parquet(key: str, bucket: Optional[str] = None) -> Optional[pd.DataFrame]:
    client, b, ok = get_client(bucket)
    if not ok or client is None:
        return None
    try:
        blob = client.bucket(b).blob(key)
        data = blob.download_as_bytes()
        df = pd.read_parquet(io.BytesIO(data), engine="pyarrow")
        return df if not df.empty else None
    except Exception as e:
        if _gcs_exceptions is not None and isinstance(e, _gcs_exceptions.NotFound):
            return None
        print(f"[GCS] Failed to read {key}: {e}")
        return None


def save_macro_to_datalake(df: pd.DataFrame, bucket: Optional[str] = None) -> bool:
    """Overwrite the macro-factors mart with df (date stored as a column)."""
    upload = df.copy()
    if "date" not in upload.columns:
        upload = upload.reset_index().rename(columns={"index": "date"})
    upload["date"] = pd.to_datetime(upload["date"]).dt.date
    upload["updated_at"] = datetime.datetime.utcnow()
    for col in upload.columns:
        if upload[col].dtype == "object" and col != "date":
            upload[col] = upload[col].astype(str)
    return _put_parquet(upload, _key(_MACRO_KEY), bucket)


def load_macro_from_datalake(bucket: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Load the macro-factors mart with a DatetimeIndex on `date`."""
    df = _get_parquet(_key(_MACRO_KEY), bucket)
    if df is None:
        return None
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").set_index("date")
    if "updated_at" in df.columns:
        df = df.drop(columns=["updated_at"])
    df.index.name = "date"
    return df


def save_quant_signals_to_datalake(signals_df: pd.DataFrame, bucket: Optional[str] = None) -> bool:
    """Overwrite the quant-signals mart with the latest scan."""
    upload = signals_df.copy()
    upload["scan_date"] = datetime.date.today().isoformat()
    upload["created_at"] = datetime.datetime.utcnow()
    for col in upload.columns:
        if upload[col].dtype == "object":
            upload[col] = upload[col].astype(str)
    return _put_parquet(upload, _key(_QUANT_KEY), bucket)


def load_quant_signals_from_datalake(bucket: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Load the quant-signals mart, highest score first."""
    df = _get_parquet(_key(_QUANT_KEY), bucket)
    if df is None:
        return None
    if "score" in df.columns:
        df = df.sort_values("score", ascending=False)
    return df
