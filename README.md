# Saddle Notes

Upload a cycling ride file (`.fit` or `.gpx`) and get a short,
coach-style written breakdown of the ride.

All numbers (normalized power, TSS, HR drift, power bests, elevation
gain, moving time and so on) are computed in Python. The language model only
*interprets* those numbers and is never asked to calculate anything, which
avoids the usual failure mode of AI training tools: confident but wrong
math.

## How it works

1. **Parse** (`src/ride_parser.py`): FIT and GPX files are read into a
   common per-sample record format. GPX power/HR/cadence come from vendor
   extensions when present.
2. **Compute metrics** (`compute_metrics`): distance, moving vs. elapsed
   time, average speed, elevation gain, HR stats and drift, and, when power
   is present, NP, IF, TSS and best 5s/1min/5min/20min power. It also maps
   the ride's *shape*: stops (and whether one was at the top of a climb),
   legs split at long stops, and the main climb. From these it guesses the
   kind of ride (casual, endurance, training or unclear). Metrics a file
   can't support are omitted, never guessed.
3. **Summarize** (`src/ride_analyzer.py`): the metrics are sent to an LLM
   with a prompt that depends on the ride type. The rider picks the type
   in the form or leaves it on auto-detect. A coffee ride gets a relaxed
   recap with no training jargon; a workout gets coaching and a "focus for
   next time". Groq is tried first; OpenRouter's free models are the
   fallback.
4. **Show** (`templates/result.html`, `static/`): a route map
   (OpenStreetMap/Leaflet), an elevation profile with stops marked, and a
   downloadable 1080x1920 share image drawn in the browser, with the route's
   start and end hidden by default.

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt        # or: pip install -e ".[dev]"
```

Create a `.env` file in the project root (it is git-ignored):

```
GROQ_API_KEY=...
OPENROUTER_API_KEY=...
```

Either key works on its own; with both set, OpenRouter is the fallback.

## Running

```bash
# Web app (local development)
python app.py                          # http://127.0.0.1:5000

# Command line: analyze one file, optional FTP in watts
python -m src.ride_analyzer path/to/ride.fit 250 casual   # ride type optional

# Command line: sample metrics, no file needed
python -m src.ride_analyzer

# Tests
python -m pytest
```

In production the app runs under gunicorn (see `Procfile`). Each visitor
IP is limited to 10 analyses per hour, and a whole analysis is capped at
about 90 seconds of model API time. The visitor IP is read from `X-Forwarded-For`
through `TRUSTED_PROXY_HOPS` proxies (default `1`, for Render). Set it to `2`
if Cloudflare's proxy sits in front of Render.

## Project layout

```
RideAnalyzer/
├── app.py                    # Flask web app
├── templates/                # index.html (upload form), result.html
├── static/                   # result.js (map + elevation chart), share.js (share image)
├── .github/workflows/        # tests.yml: pytest on every push / PR
├── src/
│   ├── ride_parser.py        # FIT/GPX parsing + metric computation
│   └── ride_analyzer.py      # LLM prompt + Groq/OpenRouter calls (also a CLI)
├── tests/                    # pytest suite
├── status.md                 # Current state and next steps
├── Procfile                  # gunicorn entry for deployment
├── pyproject.toml
└── requirements.txt
```
