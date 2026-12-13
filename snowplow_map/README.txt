LEGACY ranking app. The canonical dashboard is scripts/snowplow_app.py
(see repo README, "Which app is canonical?").

Files:
- snow_ranking.py: computes per-event ranks and cross-event stability (median/IQR).
- streamlit_app.py: single-page Streamlit UI with search + map hover tooltips + narrative.

How to run locally (from repo root):
  pip install -r requirements.txt
  streamlit run snowplow_map/streamlit_app.py

Paths are repo-relative (data/snapshot_snow_routes/snapshots.csv etc.).
