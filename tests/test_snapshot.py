import csv
import json

import pytest

from snow_map_dashboard import snapshot


def feature(oid=1, **props):
    base = {
        "OBJECTID": oid,
        "snowrouteid": "Route 1",
        "snowroutesegmentid": f"SNW-{oid}",
        "roadname": "MAIN ST",
        "passes": 10,
        "lastserviced": 1768044600000,
        "servicestatus": "Serviced",
        "eventid": "evt-1",
    }
    base.update(props)
    return {"type": "Feature", "properties": base, "geometry": None}


def fc(*feats):
    return {"type": "FeatureCollection", "features": list(feats)}


def test_fingerprint_ignores_int_float_jitter():
    a = {"passes": 116, "lastserviced": 123}
    b = {"passes": 116.0, "lastserviced": 123.0}
    assert snapshot.feature_fingerprint(a) == snapshot.feature_fingerprint(b)
    assert snapshot.feature_fingerprint(a) != snapshot.feature_fingerprint(
        {"passes": 117, "lastserviced": 123}
    )


def test_append_only_changed_and_creates_parent_and_header(tmp_path):
    csv_path = tmp_path / "nested" / "snapshots.csv"
    state = {}
    assert snapshot.append_changed_rows_from_geojson(fc(feature(1), feature(2)), state, csv_path) == 2
    # Second run, nothing changed: no new rows.
    assert snapshot.append_changed_rows_from_geojson(fc(feature(1), feature(2)), state, csv_path) == 0
    # One change: exactly one row.
    assert snapshot.append_changed_rows_from_geojson(
        fc(feature(1, passes=11), feature(2)), state, csv_path
    ) == 1
    rows = list(csv.DictReader(open(csv_path)))
    assert len(rows) == 3
    assert rows[0]["snowroutesegmentid"] == "SNW-1"


def test_append_to_zero_byte_file_writes_header(tmp_path):
    csv_path = tmp_path / "snapshots.csv"
    csv_path.write_text("")
    snapshot.append_changed_rows_from_geojson(fc(feature(1)), {}, csv_path)
    rows = list(csv.DictReader(open(csv_path)))
    assert len(rows) == 1 and rows[0]["OBJECTID"] == "1"


def test_esri_conversion_skips_malformed_geometry():
    esri = [
        {"attributes": {"OBJECTID": 1}, "geometry": {"paths": [[[1, 2], [3, 4]]]}},
        {"attributes": {"OBJECTID": 2}, "geometry": {"paths": [[[1]]]}},
        {"attributes": {"OBJECTID": 3}, "geometry": {}},
        {"attributes": {"OBJECTID": 4}},
    ]
    out = snapshot.esri_features_to_geojson_featurecollection(esri)
    assert [f["properties"]["OBJECTID"] for f in out["features"]] == [1]


def test_load_state_corrupt_raises_clear_error(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{not json")
    with pytest.raises(RuntimeError, match="corrupt"):
        snapshot.load_state(path)


def test_main_refuses_empty_fetch_and_keeps_previous(tmp_path, monkeypatch):
    geojson_path = tmp_path / "latest_routes.geojson"
    geojson_path.write_text('{"type":"FeatureCollection","features":[1]}')
    monkeypatch.setattr(snapshot, "LATEST_GEOJSON_PATH", geojson_path)
    monkeypatch.setattr(snapshot, "fetch_all_features_esrijson", lambda: [])
    with pytest.raises(RuntimeError, match="no features"):
        snapshot.main()
    assert "features" in geojson_path.read_text()  # untouched


def test_main_refuses_drastically_shrunk_fetch(tmp_path, monkeypatch):
    """A partial ArcGIS response must not replace the full snapshot/state."""
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({str(i): "fp" for i in range(5000)}))
    monkeypatch.setattr(snapshot, "STATE_PATH", state_path)
    monkeypatch.setattr(snapshot, "LATEST_GEOJSON_PATH", tmp_path / "latest.geojson")
    monkeypatch.setattr(snapshot, "SNAPSHOTS_CSV_PATH", tmp_path / "snapshots.csv")
    few = [
        {"attributes": {"OBJECTID": i, "snowroutesegmentid": f"SNW-{i}"},
         "geometry": {"paths": [[[0, 0], [1, 1]]]}}
        for i in range(10)
    ]
    monkeypatch.setattr(snapshot, "fetch_all_features_esrijson", lambda: few)
    with pytest.raises(RuntimeError, match="shrunk|partial"):
        snapshot.main()
    assert not (tmp_path / "latest.geojson").exists()


def test_main_happy_path_writes_all_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(snapshot, "LATEST_GEOJSON_PATH", tmp_path / "latest.geojson")
    monkeypatch.setattr(snapshot, "SNAPSHOTS_CSV_PATH", tmp_path / "snapshots.csv")
    feats = [
        {"attributes": {"OBJECTID": i, "snowroutesegmentid": f"SNW-{i}", "passes": i},
         "geometry": {"paths": [[[0, 0], [1, 1]]]}}
        for i in range(3)
    ]
    monkeypatch.setattr(snapshot, "fetch_all_features_esrijson", lambda: feats)
    snapshot.main()
    assert len(json.loads((tmp_path / "latest.geojson").read_text())["features"]) == 3
    assert len(json.loads((tmp_path / "state.json").read_text())) == 3
    assert len(list(csv.DictReader(open(tmp_path / "snapshots.csv")))) == 3
