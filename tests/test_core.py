from datetime import datetime, timezone

import pandas as pd
import pytest

from snow_map_dashboard.core import (
    BUCKET_NEVER,
    BUCKET_UNKNOWN,
    ArcGISFetchError,
    classify_bucket,
    enforce_probability_sanity,
    fetch_arcgis_features,
    latest_per_segment,
    parse_timestamp,
    season_cutoff,
    staleness,
    validate_predictions,
)


# --- latest-per-segment: the original 8-of-4,468 regression ----------------

def test_latest_per_segment_keeps_every_segment_not_global_max():
    df = pd.DataFrame(
        {
            "snowroutesegmentid": ["A", "B", "C", "A"],
            "snapshot_ts": [
                "2026-01-01T00:00:00Z",
                "2026-01-02T00:00:00Z",
                "2026-01-03T00:00:00Z",  # global max: only C
                "2026-01-01T12:00:00Z",
            ],
            "p_1h": [0.1, 0.2, 0.3, 0.4],
        }
    )
    out = latest_per_segment(df)
    assert sorted(out["snowroutesegmentid"]) == ["A", "B", "C"]
    assert out.set_index("snowroutesegmentid").loc["A", "p_1h"] == 0.4


def test_latest_per_segment_unparseable_ts_never_wins():
    df = pd.DataFrame(
        {
            "snowroutesegmentid": ["A", "A"],
            "snapshot_ts": ["2026-01-01T00:00:00Z", "garbage"],
            "p_1h": [0.1, 0.9],
        }
    )
    out = latest_per_segment(df)
    assert len(out) == 1 and out.iloc[0]["p_1h"] == 0.1


def test_latest_per_segment_empty_and_missing_segment_col():
    assert latest_per_segment(pd.DataFrame()).empty
    df = pd.DataFrame({"snapshot_ts": ["2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"]})
    assert len(latest_per_segment(df)) == 1


# --- timestamp parsing: epoch ms vs ISO text -------------------------------

@pytest.mark.parametrize(
    "value",
    [1775816377000, 1775816377, "1775816377000", "2026-04-10T00:00:00+00:00"],
)
def test_parse_timestamp_accepts_epoch_and_iso(value):
    ts = parse_timestamp(value)
    assert pd.notna(ts) and ts.year == 2026


@pytest.mark.parametrize("value", [None, "", "nan", 0, -5, float("nan")])
def test_parse_timestamp_rejects_junk(value):
    assert pd.isna(parse_timestamp(value))


# --- buckets + season cutoff ------------------------------------------------

def test_classify_bucket_boundaries():
    ref = pd.Timestamp("2026-01-10T12:00:00Z")
    cutoff = pd.Timestamp("2026-01-01T00:00:00Z")
    assert classify_bucket("2025-12-31T23:00:00Z", ref, cutoff) == BUCKET_NEVER
    assert classify_bucket("2026-01-10T11:30:00Z", ref, cutoff) == "< 1 hour"
    assert classify_bucket("2026-01-10T07:00:00Z", ref, cutoff) == "1–6 hours"
    assert classify_bucket("2026-01-10T01:00:00Z", ref, cutoff) == "6–12 hours"
    assert classify_bucket("2026-01-09T20:00:00Z", ref, cutoff) == "12–24 hours"
    assert classify_bucket("2026-01-08T12:00:00Z", ref, cutoff) == "> 24 hours"
    assert classify_bucket(None, ref, cutoff) == BUCKET_UNKNOWN
    # Future timestamp (clock skew) is "just serviced", not negative age.
    assert classify_bucket("2026-01-10T13:00:00Z", ref, cutoff) == "< 1 hour"
    # Epoch-ms input, as ArcGIS returns it.
    assert classify_bucket(1768044600000, ref, cutoff) != BUCKET_UNKNOWN


def test_season_cutoff_rolls_over():
    assert season_cutoff(datetime(2026, 12, 13, tzinfo=timezone.utc)) == pd.Timestamp(
        "2026-11-01T00:00:00Z"
    )
    assert season_cutoff(datetime(2027, 2, 1, tzinfo=timezone.utc)) == pd.Timestamp(
        "2026-11-01T00:00:00Z"
    )
    assert season_cutoff(datetime(2026, 6, 2, tzinfo=timezone.utc)) == pd.Timestamp(
        "2025-11-01T00:00:00Z"
    )


def test_season_cutoff_env_override(monkeypatch):
    monkeypatch.setenv("SNOW_STORM_CUTOFF", "2026-12-20")
    assert season_cutoff() == pd.Timestamp("2026-12-20T00:00:00Z")
    monkeypatch.setenv("SNOW_STORM_CUTOFF", "not-a-date")
    with pytest.raises(ValueError):
        season_cutoff()


# --- probability sanity / validation / staleness ----------------------------

def test_probability_sanity_clips_and_monotonic():
    df = pd.DataFrame({"p_1h": [0.5, 1.4], "p_2h": [0.4, 0.2], "p_4h": [0.9, -0.1]})
    out = enforce_probability_sanity(df)
    assert out.iloc[0].tolist() == [0.5, 0.5, 0.9]
    assert out.iloc[1].tolist() == [1.0, 1.0, 1.0]


def test_validate_predictions_reports_problems():
    good = pd.DataFrame(
        {
            "snowroutesegmentid": ["A"],
            "snapshot_ts": ["2026-01-01T00:00:00Z"],
            "p_1h": [0.5],
        }
    )
    assert validate_predictions(good) == []
    bad = pd.concat([good, good], ignore_index=True)
    bad.loc[0, "p_1h"] = 2.0
    problems = validate_predictions(bad)
    assert any("duplicate" in p for p in problems)
    assert any("outside" in p for p in problems)
    assert validate_predictions(pd.DataFrame()) == ["predictions frame is empty"]


def test_staleness_levels():
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    assert staleness("2026-12-13T11:00:00Z", now=now)[0] == "fresh"
    assert staleness("2026-12-13T00:00:00Z", now=now)[0] == "stale"
    assert staleness("2026-04-10T17:00:00Z", now=now)[0] == "old"
    assert staleness(None, now=now) == ("unknown", None)


# --- ArcGIS paging ------------------------------------------------------------

class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_fetch_arcgis_error_payload_raises_not_empty():
    def get(url, params, timeout):
        return FakeResponse({"error": {"code": 400, "message": "bad where"}})

    with pytest.raises(ArcGISFetchError):
        fetch_arcgis_features(get=get)


def test_fetch_arcgis_paging_advances_by_actual_batch():
    pages = [
        {"features": [{"attributes": {"OBJECTID": i}} for i in range(3)],
         "exceededTransferLimit": True},
        {"features": [{"attributes": {"OBJECTID": 3}}],
         "exceededTransferLimit": False},
    ]
    offsets = []

    def get(url, params, timeout):
        offsets.append(params["resultOffset"])
        assert params["orderByFields"] == "OBJECTID"
        return FakeResponse(pages[len(offsets) - 1])

    feats = fetch_arcgis_features(page_size=2000, get=get)
    assert len(feats) == 4
    assert offsets == [0, 3]  # not [0, 2000]: short page must not skip


def test_fetch_arcgis_empty_batch_with_exceeded_flag_terminates():
    def get(url, params, timeout):
        return FakeResponse({"features": [], "exceededTransferLimit": True})

    assert fetch_arcgis_features(get=get) == []


def test_fetch_arcgis_non_json_raises():
    class Bad(FakeResponse):
        def json(self):
            raise ValueError("no json")

    with pytest.raises(ArcGISFetchError):
        fetch_arcgis_features(get=lambda url, params, timeout: Bad(None))
