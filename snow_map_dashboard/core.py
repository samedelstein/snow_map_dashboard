"""Shared, Streamlit-free logic for the snow dashboards and pipelines.

Everything in here is pure enough to unit test without a browser, a network
call, or Streamlit. The three Streamlit apps, the static-site export, and
the snapshot job all import from this module so a fix lands in one place
(the duplicated loaders are how the "predictions collapsed to 8 segments"
bug lived in three files at once).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional

import pandas as pd

ARCGIS_QUERY_URL = (
    "https://services6.arcgis.com/bdPqSfflsdgFRVVM/arcgis/rest/services/"
    "Winter_Operations_Snow_Routes/FeatureServer/0/query"
)

SEGMENT_COL = "snowroutesegmentid"
SNAPSHOT_TS_COL = "snapshot_ts"
PROB_COLS = ["p_1h", "p_2h", "p_4h", "p_8h"]

BUCKET_NEVER = "Never plowed (before cutoff)"
BUCKET_UNKNOWN = "Unknown timestamp"
BUCKET_ORDER = [
    BUCKET_NEVER,
    "> 24 hours",
    "12–24 hours",
    "6–12 hours",
    "1–6 hours",
    "< 1 hour",
]
BUCKET_DISPLAY_LABELS = {
    BUCKET_NEVER: "⬜ Never plowed (before cutoff)",
    "> 24 hours": "🟥 > 24 hours",
    "12–24 hours": "🟥 12–24 hours",
    "6–12 hours": "🟧 6–12 hours",
    "1–6 hours": "🟨 1–6 hours",
    "< 1 hour": "🟩 < 1 hour",
    BUCKET_UNKNOWN: "⬛ Unknown timestamp",
}
BUCKET_COLORS = {
    BUCKET_NEVER: [200, 200, 200],
    "> 24 hours": [128, 0, 38],
    "12–24 hours": [227, 26, 28],
    "6–12 hours": [253, 141, 60],
    "1–6 hours": [255, 237, 111],
    "< 1 hour": [44, 162, 95],
    BUCKET_UNKNOWN: [110, 110, 110],
}

# Environment override for the storm/season cutoff, e.g. SNOW_STORM_CUTOFF=2026-12-20
CUTOFF_ENV_VAR = "SNOW_STORM_CUTOFF"


def season_cutoff(now: Optional[datetime] = None) -> pd.Timestamp:
    """Default "this storm/season" cutoff: Nov 1 (UTC) of the current season.

    A Syracuse snow season starts in late fall. From November onward the
    cutoff is Nov 1 of that year; January-October it is Nov 1 of the
    previous year. This replaces the hardcoded 2025-12-01 that silently
    went stale every season. Override with SNOW_STORM_CUTOFF=YYYY-MM-DD
    when a specific storm start matters more than the season start.
    """
    override = os.environ.get(CUTOFF_ENV_VAR, "").strip()
    if override:
        parsed = pd.to_datetime(override, utc=True, errors="coerce")
        if pd.isna(parsed):
            raise ValueError(
                f"{CUTOFF_ENV_VAR}={override!r} is not a parseable date; "
                "use YYYY-MM-DD."
            )
        return parsed
    now = now or datetime.now(timezone.utc)
    year = now.year if now.month >= 11 else now.year - 1
    return pd.Timestamp(year=year, month=11, day=1, tz="UTC")


def default_cutoff_str(now: Optional[datetime] = None) -> str:
    return season_cutoff(now).strftime("%Y-%m-%d")


def parse_timestamp(value: Any) -> pd.Timestamp:
    """Parse one timestamp that may be epoch-ms, epoch-s, ISO text, or a Timestamp.

    ArcGIS returns epoch milliseconds; the prediction CSV stores ISO text.
    Assuming one or the other is how every static-export bucket became
    None (unit="ms" applied to ISO strings parses to NaT).
    """
    if value is None:
        return pd.NaT
    if isinstance(value, pd.Timestamp):
        return value if value.tzinfo else value.tz_localize("UTC")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if pd.isna(value) or value <= 0:
            return pd.NaT
        # Epoch ms for any plausible service date is > 1e11; epoch s is ~1e9.
        unit = "ms" if value > 1e11 else "s"
        return pd.to_datetime(value, unit=unit, utc=True, errors="coerce")
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "nat"}:
        return pd.NaT
    # Numeric strings from CSVs.
    try:
        return parse_timestamp(float(text))
    except ValueError:
        pass
    return pd.to_datetime(text, utc=True, errors="coerce")


def parse_timestamp_series(series: pd.Series) -> pd.Series:
    return series.map(parse_timestamp)


def classify_bucket(
    lastserviced: Any,
    reference_ts: Any,
    cutoff: Optional[pd.Timestamp] = None,
) -> str:
    """Recency bucket for a segment, relative to reference_ts (usually now)."""
    last = parse_timestamp(lastserviced)
    if pd.isna(last):
        return BUCKET_UNKNOWN
    ref = parse_timestamp(reference_ts)
    if pd.isna(ref):
        ref = pd.Timestamp.now(tz="UTC")
    cutoff = cutoff if cutoff is not None else season_cutoff(ref.to_pydatetime())
    if last < cutoff:
        return BUCKET_NEVER
    hours = (ref - last).total_seconds() / 3600.0
    # Clock skew / future timestamps count as just serviced, not negative age.
    if hours < 1:
        return "< 1 hour"
    if hours < 6:
        return "1–6 hours"
    if hours < 12:
        return "6–12 hours"
    if hours < 24:
        return "12–24 hours"
    return "> 24 hours"


def latest_per_segment(
    df: pd.DataFrame,
    segment_col: str = SEGMENT_COL,
    ts_col: str = SNAPSHOT_TS_COL,
) -> pd.DataFrame:
    """Newest row per segment.

    Snapshot/prediction rows are change-only, so snapshot_ts differs per
    segment. Filtering to the global max timestamp keeps only the handful
    of segments that changed in the last poll (the original 8-of-4,468
    bug). Rows with unparseable timestamps sort last and never win over a
    dated row for the same segment.
    """
    if df.empty:
        return df.copy()
    out = df.copy()
    if ts_col in out.columns:
        out[ts_col] = parse_timestamp_series(out[ts_col])
    else:
        out[ts_col] = pd.NaT
    if segment_col not in out.columns:
        if out[ts_col].isna().all():
            return out
        return out[out[ts_col] == out[ts_col].max()].copy()
    out[segment_col] = out[segment_col].astype(str)
    # Stable sort: on exact timestamp ties the later row in the file wins,
    # which matches append-only snapshot order.
    out = out.sort_values(ts_col, kind="mergesort", na_position="first")
    return out.groupby(segment_col, as_index=False, sort=False).tail(1).copy()


def enforce_probability_sanity(df: pd.DataFrame) -> pd.DataFrame:
    """Clip probabilities to [0, 1] and make horizons non-decreasing."""
    out = df.copy()
    for col in PROB_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").clip(0.0, 1.0)
    present = [c for c in PROB_COLS if c in out.columns]
    for prev, cur in zip(present, present[1:]):
        out[cur] = out[[prev, cur]].max(axis=1)
    return out


def validate_predictions(df: pd.DataFrame) -> list[str]:
    """Return human-readable data problems; empty list means usable."""
    problems: list[str] = []
    if df.empty:
        return ["predictions frame is empty"]
    for col in (SEGMENT_COL, SNAPSHOT_TS_COL):
        if col not in df.columns:
            problems.append(f"missing required column: {col}")
    if SEGMENT_COL in df.columns:
        dupes = int(df[SEGMENT_COL].astype(str).duplicated().sum())
        if dupes:
            problems.append(f"{dupes} duplicate segment rows (expected latest-per-segment)")
    for col in PROB_COLS:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            bad = int(((vals < 0) | (vals > 1)).sum())
            if bad:
                problems.append(f"{col} has {bad} values outside [0, 1]")
    if SNAPSHOT_TS_COL in df.columns:
        ts = parse_timestamp_series(df[SNAPSHOT_TS_COL])
        if ts.isna().all():
            problems.append("no parseable snapshot_ts values")
    return problems


def data_age_hours(ts: Any, now: Optional[datetime] = None) -> Optional[float]:
    parsed = parse_timestamp(ts)
    if pd.isna(parsed):
        return None
    now_ts = pd.Timestamp(now) if now else pd.Timestamp.now(tz="UTC")
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    return (now_ts - parsed).total_seconds() / 3600.0


def staleness(
    newest_ts: Any,
    now: Optional[datetime] = None,
    fresh_hours: float = 2.0,
    stale_hours: float = 24.0,
) -> tuple[str, Optional[float]]:
    """('fresh'|'stale'|'old'|'unknown', age_hours) for UI banners."""
    age = data_age_hours(newest_ts, now=now)
    if age is None:
        return "unknown", None
    if age <= fresh_hours:
        return "fresh", age
    if age <= stale_hours:
        return "stale", age
    return "old", age


def format_age(age_hours: Optional[float]) -> str:
    if age_hours is None:
        return "unknown age"
    if age_hours < 1:
        return f"{max(age_hours, 0) * 60:.0f} min old"
    if age_hours < 48:
        return f"{age_hours:.1f} hours old"
    return f"{age_hours / 24:.0f} days old"


class ArcGISFetchError(RuntimeError):
    """ArcGIS returned an error payload (often as HTTP 200) or bad JSON."""


def fetch_arcgis_features(
    url: str = ARCGIS_QUERY_URL,
    page_size: int = 2000,
    get: Optional[Callable[..., Any]] = None,
    timeout: int = 60,
    max_pages: int = 100,
) -> list[dict]:
    """Fetch every feature from an ArcGIS layer with stable offset paging.

    Guards that each cost a real bug somewhere in this repo:
    - HTTP 200 + {"error": ...} payloads raise instead of reading as empty.
    - orderByFields=OBJECTID makes offset paging stable.
    - Offset advances by the actual batch size, not the requested page
      size (a short page with exceededTransferLimit would skip features).
    - An empty batch claiming exceededTransferLimit cannot loop forever.
    """
    if get is None:
        import requests

        get = requests.get
    features: list[dict] = []
    offset = 0
    for _ in range(max_pages):
        params = {
            "f": "json",
            "where": "1=1",
            "outFields": "*",
            "returnGeometry": "true",
            "outSR": 4326,
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "orderByFields": "OBJECTID",
        }
        response = get(url, params=params, timeout=timeout)
        response.raise_for_status()
        try:
            data = response.json()
        except ValueError as exc:
            raise ArcGISFetchError(f"ArcGIS returned non-JSON response: {exc}") from exc
        if isinstance(data, dict) and data.get("error"):
            raise ArcGISFetchError(f"ArcGIS query failed: {data['error']}")
        batch = data.get("features", []) if isinstance(data, dict) else []
        if not batch:
            break
        features.extend(batch)
        if not data.get("exceededTransferLimit", False):
            break
        offset += len(batch)
    else:
        raise ArcGISFetchError(
            f"ArcGIS paging exceeded {max_pages} pages; refusing partial data."
        )
    return features


def esri_paths_to_first_path(paths: Any) -> Optional[list]:
    """First ESRI polyline path as [[lon, lat], ...], skipping bad points."""
    if not isinstance(paths, list) or not paths:
        return None
    first = paths[0]
    if not isinstance(first, list) or not first:
        return None
    points = [
        [pt[0], pt[1]]
        for pt in first
        if isinstance(pt, (list, tuple)) and len(pt) >= 2
    ]
    return points or None


def dedupe_preserving_order(values: Iterable[Any]) -> list:
    seen: set = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out
