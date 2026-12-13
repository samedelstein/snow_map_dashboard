# Snow Map Dashboard

Syracuse snowplow tracking and next-service prediction. A scheduled job
polls the city's ArcGIS Winter Operations Snow Routes layer every
5 minutes and records change-only segment history; an hourly job trains
gradient-boosting models (service probability at 1/2/4/8 hours plus an
ETA regressor, with weather enrichment and bucket-baseline blending);
Streamlit and static-site front ends render live recency and predictions
for ~4,500 road segments.

## Quick start

Python 3.11+ (3.12 is what CI and `runtime.txt` use).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run scripts/snowplow_app.py
```

The Live tab fetches ArcGIS directly. The Predictions tab reads
`data/artifacts_snow/predictions_latest_prob.csv` and shows a banner when
that file is stale, so old probabilities are never presented as current.

## Which app is canonical?

| File | Status | What it is |
|---|---|---|
| `scripts/snowplow_app.py` | **Canonical** | Live status + Predictions tabs. New work goes here. |
| `snow_map_dashboard/streamlit_app.py` | Supported | Storm progress: lane-miles plowed + coverage replay. Unique feature set. |
| `snow_map_dashboard/app.py` | Legacy | Near-duplicate of the canonical app. Kept for reference. |
| `snow_map_dashboard/app_command_center.py` | Legacy | Single-view Live/Predictions mode-toggle variant. |
| `snowplow_map/streamlit_app.py` | Legacy | Per-event segment ranking + cross-event stability. |
| `static_site/` | Supported | Leaflet page over `scripts/export_static_site.py` output. |

Shared logic (recency buckets, season cutoff, ArcGIS paging,
latest-per-segment loading, staleness) lives in
`snow_map_dashboard/core.py` and is imported by every app, the snapshot
job, and the static export. Fix it there, not in an app copy: duplicated
loaders are how the "predictions collapsed to 8 segments" bug once lived
in three files at once.

The storm/season cutoff defaults to November 1 of the current season
(UTC). Override with `SNOW_STORM_CUTOFF=YYYY-MM-DD`.

## Pipelines

### Snapshot job (every 5 minutes)

```bash
python -m snow_map_dashboard.snapshot
```

Polls ArcGIS, writes `data/snapshot_snow_routes/latest_routes.geojson`,
and appends a row to `snapshots.csv` only for segments whose service
fields changed (fingerprints in `state.json`). It refuses empty,
error-payload, or drastically shrunk responses rather than overwriting
the last good snapshot.

Retention: `snapshots.csv` in the repo keeps rows from February 1, 2026
(UTC) onward; older rows live in the git-ignored
`data/snapshot_snow_routes/reduced/`. Note the file still grows in git
every 5 minutes in season; moving history to release assets or object
storage is the known next step (see below).

### Prediction pipeline (hourly)

```bash
python scripts/snow_predict.py            # --use-remote / --snapshot-source to override input
SNOW_PREDICT_FORCE=1 python scripts/snow_predict.py   # train even if snapshots are stale
```

Trains on `snapshots.csv` with a temporal within-event split, calibration
holdout, and monotonic horizons; hour/day features are Syracuse local
time. Outputs in `data/artifacts_snow/`: `predictions_latest_prob.csv`
(one row per segment), `model_metrics_prob.json`,
`weather_data_sources.json`, bucket ladders, and
`weather_hourly_cache.csv` (hourly NOAA weather persisted while fresh,
because `api.weather.gov` only retains recent observations and
retraining over an old window otherwise returns zero weather rows).

If the newest snapshot is more than 72 hours old the job skips training
with a warning instead of retraining hourly on stale data
(`SNOW_PREDICT_MAX_AGE_HOURS` adjusts the threshold).

### Static site export

```bash
python scripts/export_static_site.py
```

Writes `static_site/data/{live_snapshot,predictions_latest}.geojson` and
`meta.json` (feature counts, newest prediction timestamp, staleness).
The page loads those files and warns when predictions are stale. The
`static-site.yml` workflow publishes to GitHub Pages on manual dispatch.

## Automation

- `.github/workflows/snapshot.yml` — every 5 minutes.
- `.github/workflows/predict.yml` — hourly.
- `.github/workflows/ci.yml` — tests + lint on push/PR.
- `.github/workflows/static-site.yml` — manual Pages deploy.

**Known failure mode:** GitHub automatically disables scheduled
workflows in public repositories after 60 days without repository
activity, and bot commits do not reset that clock. That is what stopped
this pipeline on 2026-06-02 (snapshots end 2026-04-10; the ArcGIS layer
itself is alive and rolled to a new season). If runs stop, open
Actions → the workflow and click **Enable workflow**. No code change can
prevent the auto-disable; an external check on data freshness is the
durable guard.

## Tests

```bash
pip install pytest ruff
python -m pytest tests -q
ruff check scripts snow_map_dashboard snowplow_map tests
```

Tests cover latest-per-segment loading (the 8-of-4,468 regression),
mocked ArcGIS paging/error payloads, snapshot guards, prediction
pipeline validation, and the committed-data contract (4,468 prediction
segments, real buckets in the static export).

## Weather data sources

- NOAA/NWS hourly observations: `api.weather.gov/stations/KSYR/observations`
  (nearest-hour join on `snapshot_ts`; snowfall rate, temperature, wind,
  freezing-rain flag), cached to `weather_hourly_cache.csv`.
- NWS alerts: `api.weather.gov/alerts?point=43.0481,-76.1474`, appended
  de-duplicated by `alert_id` to `data/artifacts_snow/nws_alerts_log.csv`
  (`alert_id`, `event`, `start_ts`, `end_ts`, `severity`, `source_url`).

## Known limitations

- `snapshots.csv` (~28 MB) and full-history GeoJSONs grow in git;
  a shallow clone is ~97 MB. Move history out of git before next season.
- Calibration metrics are evaluated on the calibration set itself
  (slightly optimistic); feature medians use full data.
- Root `Untitled*.ipynb` notebooks are exploration, not pipeline code.
