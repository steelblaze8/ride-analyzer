# Saddle Notes: project status

_Updated 2026-12-14_

## What works
- **Web app** (`app.py`): upload a `.fit`/`.gpx` file, get computed metrics
  and an LLM coaching summary. Rate-limited per IP; model calls have
  per-request timeouts and a ~90 s total budget (below gunicorn's 120 s).
- **Metrics** (`src/ride_parser.py`): moving/elapsed time (pauses longer than
  30 s count as stopped), elevation gain with a 2 m noise threshold, HR
  stats and drift, NP/IF/TSS and best efforts calculated per continuous
  block so pauses neither invent power nor join efforts across a stop.
- **Ride types**: rider picks casual / endurance / training / race / commute,
  or auto-detect (from mid-ride stops, stopped share and IF). The prompt
  tone and the metrics shown to the model follow the type. Distance, speed,
  stops, legs and main climb give the model the ride's shape; averages use
  moving time only; HR drift is withheld when a long stop or climb-then-descent
  makes it misleading.
- **Result page**: route map (OpenStreetMap via Leaflet) with start, finish and
  stops; elevation profile with stops marked, hover/keyboard readout synced to a
  marker on the map; loading indicator while the analysis runs.
- **Share image**: 1080x1920 story card drawn in the browser (route, elevation,
  stats, summary); first/last 300 m of the route hidden by default.
- **Parsing**: GPX via `defusedxml`; malformed values (decimal HR, empty
  `<ele>`, odd timestamps) become None instead of failing the file; FIT
  coordinates converted from semicircles; FIT altitude 0 kept.
- **Tests**: `python -m pytest` (metrics, ride shape, parsers, prompts, app,
  LLM-call timeouts/fallback); GitHub Actions runs them on Python 3.10 and 3.13.

## Known issues
- Elevation gain overcounts on very noisy GPS altitude (several metres of
  jitter per sample beats the 2 m threshold); consider smoothing first.
- OpenStreetMap's public tiles are fine for light use only (see the OSM tile
  usage policy); switch to a tile provider if traffic grows.
- Segment boundaries are inclusive on both ends (a boundary sample counts twice).
- Root `ride_analyzer.py` is an outdated duplicate of `src/ride_analyzer.py`
  (it has no timeouts). Use `python -m src.ride_analyzer`.

## Next steps
1. Add tests with small real sample files from a few devices.
2. Remove the root `ride_analyzer.py` duplicate.
3. Switch `print` to `logging`.
4. Pin dependency versions.
5. Tune the ride-type thresholds (stop lengths, IF cut-offs) against real
   rides; auto-detect without an FTP relies on stops alone.

The background agent pipeline (ingest → analyze → report) was dropped on
2026-12-14: the web app already does the whole flow in one request.
