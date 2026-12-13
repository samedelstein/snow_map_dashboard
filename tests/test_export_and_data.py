"""Static export + committed-data regression tests.

The committed CSV/GeoJSON are the production artifacts the dashboard
serves, so their shape is part of the contract: 4,468 prediction
segments, each joining to a snapshot geometry, each with a real bucket.
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

import export_static_site as export
from snow_map_dashboard.core import latest_per_segment, validate_predictions

REPO = Path(__file__).resolve().parents[1]
PREDICTIONS = REPO / "data/artifacts_snow/predictions_latest_prob.csv"
SNAPSHOT_GEOJSON = REPO / "data/snapshot_snow_routes/latest_routes.geojson"


def test_export_buckets_are_not_all_none():
    """Regression: ISO lastserviced parsed with unit='ms' -> NaT -> bucket None."""
    preds = pd.DataFrame(
        {
            "snowroutesegmentid": ["SNW-1"],
            "eventid": ["evt-1"],
            "snapshot_ts": ["2026-01-10T12:00:00+00:00"],
            "lastserviced": ["2026-01-10T11:30:00+00:00"],
            "p_1h": [0.5],
        }
    )
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "MultiLineString", "coordinates": [[[0, 0], [1, 1]]]},
                "properties": {"snowroutesegmentid": "SNW-1", "eventid": "evt-1"},
            }
        ],
    }
    out = export.build_predictions_geojson(geojson, preds)
    assert len(out["features"]) == 1
    assert out["features"][0]["properties"]["bucket"] == "< 1 hour"


def test_export_dedupes_to_latest_per_segment():
    preds = pd.DataFrame(
        {
            "snowroutesegmentid": ["SNW-1", "SNW-1", "SNW-2"],
            "eventid": ["evt-1"] * 3,
            "snapshot_ts": [
                "2026-01-09T00:00:00+00:00",
                "2026-01-10T00:00:00+00:00",
                "2026-01-08T00:00:00+00:00",
            ],
            "lastserviced": ["2026-01-10T00:00:00+00:00"] * 3,
            "p_1h": [0.1, 0.9, 0.2],
        }
    )
    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": None,
                "properties": {"snowroutesegmentid": seg, "eventid": "evt-1"},
            }
            for seg in ("SNW-1", "SNW-2")
        ],
    }
    out = export.build_predictions_geojson(geojson, preds)
    assert len(out["features"]) == 2
    by_seg = {f["properties"]["snowroutesegmentid"]: f for f in out["features"]}
    assert by_seg["SNW-1"]["properties"]["p_1h"] == 0.9


def test_committed_predictions_contract():
    preds = pd.read_csv(PREDICTIONS)
    assert validate_predictions(latest_per_segment(preds)) == []
    assert preds["snowroutesegmentid"].nunique() == len(preds) == 4468
    ok = preds[preds["prediction_status"] == "OK"]
    assert ok[["p_1h", "p_2h", "p_4h", "p_8h"]].notna().all().all()
    assert (ok["p_1h"] <= ok["p_2h"]).all()
    assert (ok["p_2h"] <= ok["p_4h"]).all()
    assert (ok["p_4h"] <= ok["p_8h"]).all()


def test_committed_export_produces_full_map_with_buckets():
    preds = pd.read_csv(PREDICTIONS)
    geojson = json.loads(SNAPSHOT_GEOJSON.read_text())
    out = export.build_predictions_geojson(geojson, preds)
    assert len(out["features"]) == 4468
    buckets = Counter(f["properties"].get("bucket") for f in out["features"])
    assert buckets[None] == 0, buckets
    assert sum(buckets.values()) == 4468
