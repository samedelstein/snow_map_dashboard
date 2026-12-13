import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


try:  # package import (python -m snow_map_dashboard.snapshot)
    from snow_map_dashboard.core import ARCGIS_QUERY_URL, fetch_arcgis_features
except ImportError:  # pragma: no cover - direct script execution
    from core import ARCGIS_QUERY_URL, fetch_arcgis_features  # type: ignore

BASE_QUERY_URL = ARCGIS_QUERY_URL

PAGE_SIZE = 2000  # layer maxRecordCount
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "snapshot_snow_routes"
STATE_PATH = DATA_DIR / "state.json"
LATEST_GEOJSON_PATH = DATA_DIR / "latest_routes.geojson"
SNAPSHOTS_CSV_PATH = DATA_DIR / "snapshots.csv"

# Only changes to these fields create a new historical row.
CHANGE_FIELDS = [
    "lastserviced",
    "lastserviceleft",
    "lastserviceright",
    "passes",
    "passesleft",
    "passesright",
    "servicestatus",
    "eventid",
    "eventphaseid",
]

# What you store in the CSV history (can be more than CHANGE_FIELDS)
CSV_FIELDS = [
    "snapshot_ts",
    "OBJECTID",
    "snowrouteid",
    "snowroutesegmentid",
    "roadname",
    "routepriority",
    "roadclass",
    "segmentlength",
    "servicestatus",
    "lastserviced",
    "lastserviceleft",
    "lastserviceright",
    "passes",
    "passesleft",
    "passesright",
    "eventid",
    "eventphaseid",
]


def fetch_all_features_esrijson(get=None):
    """
    Fetch ALL features with reliable paging using ESRI JSON (f=json).
    Returns a list of ESRI features: {"attributes": {...}, "geometry": {...}}.
    Paging/error-payload guards live in core.fetch_arcgis_features.
    """
    return fetch_arcgis_features(BASE_QUERY_URL, page_size=PAGE_SIZE, get=get)


def esri_features_to_geojson_featurecollection(esri_features):
    """
    Convert ESRI polyline features to GeoJSON FeatureCollection.

    ESRI geometry for polylines uses:
      geometry: { "paths": [ [ [x,y], [x,y], ... ], ... ] }

    GeoJSON equivalent:
      MultiLineString with coordinates: [ [ [lon,lat], ... ], [ ... ] ]
    """
    geo_features = []

    for feat in esri_features:
        props = feat.get("attributes", {}) or {}
        geom = feat.get("geometry", {}) or {}
        paths = geom.get("paths", [])

        # Some rows might be missing geometry; skip safely
        if not paths:
            continue

        coordinates = []
        for path in paths:
            if not isinstance(path, list):
                continue
            points = [
                [pt[0], pt[1]]
                for pt in path
                if isinstance(pt, (list, tuple)) and len(pt) >= 2
            ]
            if points:
                coordinates.append(points)
        if not coordinates:
            continue

        geo_features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": {
                    "type": "MultiLineString",
                    "coordinates": coordinates,
                },
            }
        )

    return {"type": "FeatureCollection", "features": geo_features}


def write_latest_geojson(fc, path=LATEST_GEOJSON_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(fc, f)
    tmp.replace(path)


def load_state(path=STATE_PATH):
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        # Silently resetting to {} would re-append every feature as a
        # "change" and bloat snapshots.csv; fail loudly instead.
        raise RuntimeError(
            f"state file {path} is corrupt ({exc}); refusing to reset it. "
            "Restore it from git or delete it deliberately."
        ) from exc


def save_state(state, path=STATE_PATH):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    tmp.replace(path)


def feature_fingerprint(props: dict) -> str:
    """
    Hash only the fields we care about for "did it change?"
    """
    def normalize(value):
        # ArcGIS flips ints to floats between polls (116 vs 116.0);
        # that jitter must not count as a change.
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return value

    payload = {k: normalize(props.get(k)) for k in CHANGE_FIELDS}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def append_changed_rows_from_geojson(fc, state, csv_path=SNAPSHOTS_CSV_PATH):
    """
    Append a row per *changed* feature (by OBJECTID fingerprint).
    Updates state in-memory; caller must save_state().
    """
    snapshot_ts = datetime.now(timezone.utc).isoformat()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # A zero-byte file (interrupted first run) still needs a header.
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    changed_count = 0

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if not file_exists:
            w.writeheader()

        for feat in fc["features"]:
            props = feat.get("properties", {}) or {}
            objectid = props.get("OBJECTID")
            if objectid is None:
                continue

            oid_key = str(objectid)
            fp = feature_fingerprint(props)
            prev_fp = state.get(oid_key)

            if prev_fp == fp:
                continue  # unchanged

            # changed (or first time) -> append snapshot row
            row = {k: props.get(k) for k in CSV_FIELDS if k != "snapshot_ts"}
            row["snapshot_ts"] = snapshot_ts
            w.writerow(row)

            state[oid_key] = fp
            changed_count += 1

    return changed_count


def main():
    esri_features = fetch_all_features_esrijson()
    print(f"Fetched ESRI features: {len(esri_features)}")
    if not esri_features:
        # Never overwrite the last good snapshot with an empty one.
        raise RuntimeError("ArcGIS returned no features; keeping previous snapshot.")

    fc = esri_features_to_geojson_featurecollection(esri_features)
    print(f"GeoJSON features (with geometry): {len(fc['features'])}")

    # A partial response (truncated paging, layer mid-republish) must not
    # replace the full snapshot or poison state.json. The layer has held
    # ~5,000 features all season; refuse anything under half of what
    # state.json already knows about.
    known = len(load_state(STATE_PATH))
    if known and len(fc["features"]) < known // 2:
        raise RuntimeError(
            f"ArcGIS fetch shrunk to {len(fc['features'])} features vs "
            f"{known} known segments; treating as partial and keeping "
            "the previous snapshot."
        )

    # Always refresh latest for your dashboard
    write_latest_geojson(fc, LATEST_GEOJSON_PATH)

    # Append history only when something changed
    state = load_state(STATE_PATH)
    changed = append_changed_rows_from_geojson(fc, state, SNAPSHOTS_CSV_PATH)
    save_state(state, STATE_PATH)

    print(f"Changed features appended this run: {changed}")


if __name__ == "__main__":
    main()
