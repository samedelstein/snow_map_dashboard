import pandas as pd
import pytest

snow_predict = pytest.importorskip("snow_predict")


def featured_frame():
    return pd.DataFrame(
        {
            "eventid": ["old-event", "new-event", "new-event"],
            "snowroutesegmentid": ["SNW-1", "SNW-1", "SNW-2"],
            "snapshot_ts": pd.to_datetime(
                ["2026-01-01T00:00:00Z", "2026-02-01T00:00:00Z", "2026-02-01T00:00:00Z"]
            ),
            "prediction_status": ["OK"] * 3,
            "lastserviced_changed": [0, 0, 0],
            "bucket_id": ["P1-RRoute1"] * 3,
            "bucket_priority_id": ["P1"] * 3,
            "f1": [1.0, 2.0, 3.0],
        }
    )


def test_predict_latest_one_row_per_segment_across_events():
    """Stale rows from past events must not duplicate segments."""
    out = snow_predict.predict_latest(
        featured_frame(), {}, {}, pd.Series(dtype=float), ["f1"], None
    )
    assert sorted(out["snowroutesegmentid"]) == ["SNW-1", "SNW-2"]
    row = out.set_index("snowroutesegmentid").loc["SNW-1"]
    assert row["eventid"] == "new-event"


def test_load_snapshots_missing_required_column_is_clear(tmp_path):
    path = tmp_path / "snap.csv"
    pd.DataFrame({"snapshot_ts": ["2026-01-01"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        snow_predict.load_snapshots(str(path))


def test_load_snapshots_tolerates_missing_optional_columns(tmp_path):
    path = tmp_path / "snap.csv"
    pd.DataFrame(
        {
            "snapshot_ts": ["2026-01-01T00:00:00Z"],
            "eventid": ["evt"],
            "snowroutesegmentid": ["SNW-1"],
        }
    ).to_csv(path, index=False)
    df = snow_predict.load_snapshots(str(path))
    assert len(df) == 1
    assert df.iloc[0]["routepriority"] == "Unknown"
    assert df.iloc[0]["passes"] == 0


def test_hour_feature_is_syracuse_local_not_utc():
    df = pd.DataFrame(
        {
            "eventid": ["evt"],
            "snowroutesegmentid": ["SNW-1"],
            "snapshot_ts": pd.to_datetime(["2026-01-15T12:00:00Z"]),  # 07:00 EST
            "snowrouteid": ["Route 1"],
            "routepriority": ["Priority 1"],
            "segmentlength": [0.1],
            "passes_event": [1],
            "lastserviced": pd.to_datetime(["2026-01-15T10:00:00Z"]),
        }
    )
    events = pd.DataFrame(
        {
            "eventid": pd.Series(dtype=str),
            "snowroutesegmentid": pd.Series(dtype=str),
            "observed_at": pd.Series(dtype="datetime64[ns, UTC]"),
            "serviced_at": pd.Series(dtype="datetime64[ns, UTC]"),
        }
    )
    out = snow_predict.add_features(df, events, {})
    assert out.iloc[0]["hour"] == 7  # not 12


def test_weather_cache_roundtrip_and_fallback(tmp_path, monkeypatch):
    cache = tmp_path / "weather_hourly_cache.csv"
    hourly = pd.DataFrame(
        {
            "hour_bucket": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T01:00:00Z"]),
            "temp_c": [-5.0, -4.0],
        }
    )
    snow_predict.persist_weather_cache(hourly, path=cache)
    snow_predict.persist_weather_cache(hourly, path=cache)  # dedupe
    loaded = snow_predict.load_weather_cache(cache)
    assert len(loaded) == 2

    # NOAA returns nothing (retention expired): cache covers the window.
    monkeypatch.setattr(snow_predict, "WEATHER_CACHE_PATH", cache)
    monkeypatch.setattr(
        snow_predict, "load_noaa_observations", lambda start, end: pd.DataFrame()
    )
    original_load = snow_predict.load_weather_cache
    monkeypatch.setattr(
        snow_predict, "load_weather_cache", lambda path=cache: original_load(cache)
    )
    df = pd.DataFrame(
        {"snapshot_ts": pd.to_datetime(["2026-01-01T00:30:00Z", "2026-01-01T01:30:00Z"])}
    )
    weather, meta = snow_predict.build_weather_features(df)
    assert len(weather) == 2
    assert meta["observations"]["source"] == "weather_hourly_cache.csv"


def test_main_refuses_empty_snapshots(tmp_path, monkeypatch):
    path = tmp_path / "empty.csv"
    pd.DataFrame(
        columns=["snapshot_ts", "eventid", "snowroutesegmentid"]
    ).to_csv(path, index=False)
    monkeypatch.setattr(
        "sys.argv", ["snow_predict.py", "--snapshot-source", str(path)]
    )
    with pytest.raises(SystemExit, match="No snapshots"):
        snow_predict.main()


def test_main_skips_stale_snapshots_loudly(tmp_path, monkeypatch, capsys):
    path = tmp_path / "old.csv"
    pd.DataFrame(
        {
            "snapshot_ts": ["2020-01-01T00:00:00Z"],
            "eventid": ["evt"],
            "snowroutesegmentid": ["SNW-1"],
        }
    ).to_csv(path, index=False)
    monkeypatch.setattr(
        "sys.argv", ["snow_predict.py", "--snapshot-source", str(path)]
    )
    monkeypatch.delenv("SNOW_PREDICT_FORCE", raising=False)
    snow_predict.main()  # returns without training
    assert "::warning::" in capsys.readouterr().out
