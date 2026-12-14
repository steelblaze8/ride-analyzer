"""
Ride file parser — .fit and .gpx
----------------------------------
Parses ride files into a common record format, then computes the metrics
that get fed into the AI coach prompt (ride_analyzer.py).

Key design point: GPX is a location/elevation format. Power, heart rate,
and cadence are NOT part of the core GPX spec — they only exist if the
recording device/app added them as vendor extensions (most commonly
Garmin's TrackPointExtension). So GPX files vary a lot in what data they
actually contain. This parser detects what's available and computes
whatever metrics the data supports, rather than assuming power is always
present.

Dependencies:
    pip install fitparse pandas defusedxml
"""

from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd

# defusedxml rejects entity-expansion ("billion laughs") and external-entity
# tricks, which matters because GPX files come from anonymous uploads.
import defusedxml.ElementTree as ET

try:
    import fitparse
except ImportError:
    fitparse = None

SEMICIRCLES_TO_DEGREES = 180 / 2**31

# ---------------------------------------------------------------------
# FIT parsing
# ---------------------------------------------------------------------

def _first_present(row: dict, *keys):
    """First value that isn't None. Unlike ``a or b``, a valid 0 (sea-level
    altitude, standing still) is kept instead of falling through."""
    for key in keys:
        if row.get(key) is not None:
            return row[key]
    return None


def _fit_degrees(value, units):
    if value is None:
        return None
    return value * SEMICIRCLES_TO_DEGREES if units == "semicircles" else float(value)


def parse_fit(path: str) -> list[dict]:
    """Parse a .fit file into a list of per-sample records."""
    if fitparse is None:
        raise ImportError("fitparse is required for .fit files: pip install fitparse")

    fit = fitparse.FitFile(path)
    records = []
    for msg in fit.get_messages("record"):
        row = {f.name: f.value for f in msg}
        units = {f.name: f.units for f in msg}
        records.append({
            "timestamp": row.get("timestamp"),
            "power": row.get("power"),
            "heart_rate": row.get("heart_rate"),
            "cadence": row.get("cadence"),
            "elevation": _first_present(row, "enhanced_altitude", "altitude"),
            "distance": row.get("distance"),
            "speed": _first_present(row, "enhanced_speed", "speed"),
            "lat": _fit_degrees(row.get("position_lat"), units.get("position_lat")),
            "lon": _fit_degrees(row.get("position_long"), units.get("position_long")),
        })
    return records

# ---------------------------------------------------------------------
# GPX parsing
# ---------------------------------------------------------------------

def _localname(tag: str) -> str:
    """Strip XML namespace from a tag, e.g. '{ns}hr' -> 'hr'."""
    return tag.split("}")[-1] if "}" in tag else tag


def _to_float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _to_int(text):
    """Integer sensor value; tolerates decimals like "142.0"."""
    value = _to_float(text)
    return None if value is None else int(round(value))


def _parse_time(text):
    """ISO 8601 timestamp, or None. Handles a trailing Z and any number of
    fractional-second digits (Python 3.10's fromisoformat does not)."""
    if not text:
        return None
    text = text.strip()
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        parsed = pd.to_datetime(text, utc=True, errors="coerce")
        return None if pd.isna(parsed) else parsed.to_pydatetime()


def parse_gpx(path: str) -> list[dict]:
    """
    Parse a .gpx file into the same record shape as parse_fit().
    Power/HR/cadence are pulled from vendor extensions if present;
    they'll be None if the file doesn't include them. Malformed values
    become None instead of failing the whole file.
    """
    tree = ET.parse(path)
    root = tree.getroot()

    records = []
    for trkpt in root.iter():
        if _localname(trkpt.tag) != "trkpt":
            continue

        ele = hr = cad = power = timestamp = None

        for child in trkpt:
            name = _localname(child.tag)
            if name == "ele":
                ele = _to_float(child.text)
            elif name == "time":
                timestamp = _parse_time(child.text)
            elif name == "extensions":
                # Extensions are nested; search recursively by localname
                for ext in child.iter():
                    ext_name = _localname(ext.tag).lower()
                    if ext_name in ("hr", "heartrate"):
                        hr = _to_int(ext.text) if ext.text else hr
                    elif ext_name in ("cad", "cadence"):
                        cad = _to_int(ext.text) if ext.text else cad
                    elif ext_name == "power":
                        power = _to_int(ext.text) if ext.text else power

        records.append({
            "timestamp": timestamp,
            "power": power,
            "heart_rate": hr,
            "cadence": cad,
            "elevation": ele,
            "distance": None,   # GPX doesn't give cumulative distance directly;
                                 # computed from lat/lon if needed later
            "speed": None,
            "lat": _to_float(trkpt.get("lat")),
            "lon": _to_float(trkpt.get("lon")),
        })

    return records

# ---------------------------------------------------------------------
# Unified loading
# ---------------------------------------------------------------------

def load_ride(path: str) -> list[dict]:
    """Detect file type by extension and parse accordingly."""
    if path.lower().endswith(".fit"):
        return parse_fit(path)
    elif path.lower().endswith(".gpx"):
        return parse_gpx(path)
    else:
        raise ValueError(f"Unsupported file type: {path}. Use .fit or .gpx")

# ---------------------------------------------------------------------
# Metric computation (shared by both file types)
# ---------------------------------------------------------------------

def _haversine_m(lat1, lon1, lat2, lon2):
    import math
    R = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlambda / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))

STOPPED_SPEED_MPS = 0.5  # ~1.8 km/h — below this, treat the rider as stopped

# A gap between samples longer than this is a pause (device auto-pause or
# the recording was stopped), not riding. Smart recording normally logs at
# least every few seconds, so 30 s leaves plenty of headroom.
MAX_RECORDING_GAP_S = 30

# Altitude changes smaller than this are treated as sensor noise. Summing
# every positive sample-to-sample change hugely overstates climbing on
# GPS and barometric data.
ELEVATION_NOISE_M = 2.0

# Ride-shape detection.
STOP_MIN_REPORT_S = 180      # shorter stops (lights, junctions) aren't reported
LEG_SPLIT_STOP_S = 600       # mid-ride stops of 10+ min split the ride into legs
LONG_SOCIAL_STOP_S = 1200    # a 20+ min mid-ride stop is a strong "social ride" sign
CLIMB_MIN_GAIN_M = 50        # smaller rises aren't counted as climbs
CLIMB_DESCENT_TOLERANCE_M = 20  # a dip of this much doesn't end a climb
HIGH_POINT_MIN_RANGE_M = 100    # below this elevation range there's no real "top"
HIGH_POINT_FRACTION = 0.1       # within 10% of the range from the top = "at the top"


def _elevation_change(elev: pd.Series, threshold: float = ELEVATION_NOISE_M) -> tuple[float, float]:
    """Total (climbing, descending) with hysteresis: a change only counts
    once it is at least ``threshold`` away from the last reference point,
    so jitter around a constant altitude adds nothing."""
    gain = loss = 0.0
    ref = None
    for value in elev.dropna():
        if ref is None:
            ref = value
        elif value - ref >= threshold:
            gain += value - ref
            ref = value
        elif ref - value >= threshold:
            loss += ref - value
            ref = value
    return gain, loss


def _elevation_gain(elev: pd.Series, threshold: float = ELEVATION_NOISE_M) -> float:
    return _elevation_change(elev, threshold)[0]


def _continuous_blocks(series: pd.Series) -> list[pd.Series]:
    """Split a time-indexed series at pauses and resample each block to 1 s.

    Interpolating across a pause would invent power for time the rider
    wasn't riding, and rolling windows would join efforts from either side
    of a stop. Short gaps inside a block (smart recording) are still
    interpolated."""
    gaps = series.index.to_series().diff().dt.total_seconds() > MAX_RECORDING_GAP_S
    blocks = []
    for _, chunk in series.groupby(gaps.cumsum().values):
        blocks.append(chunk.resample("1s").mean().interpolate())
    return blocks


def _gps_step_distances(rdf) -> pd.Series | None:
    """Distance (m) from the previous sample, from lat/lon. None without GPS."""
    if not {"lat", "lon"}.issubset(rdf.columns) or not rdf["lat"].notna().any():
        return None
    lat = rdf["lat"].astype(float).values
    lon = rdf["lon"].astype(float).values
    steps = np.zeros(len(rdf))
    for i in range(1, len(rdf)):
        if not np.isnan([lat[i], lon[i], lat[i - 1], lon[i - 1]]).any():
            steps[i] = _haversine_m(lat[i - 1], lon[i - 1], lat[i], lon[i])
    return pd.Series(steps, index=rdf.index)


def _derive_speed_series(rdf, time_deltas, gps_steps):
    """Returns a per-sample speed series (m/s) if derivable, else None.
    Prefers the device's own speed field (FIT); falls back to GPS (GPX)."""
    if "speed" in rdf and rdf["speed"].notna().any():
        return rdf["speed"].astype(float)
    if gps_steps is not None:
        return (gps_steps / time_deltas.where(time_deltas > 0)).fillna(0.0)
    return None


def _cumulative_distance_m(rdf, time_deltas, speed, gps_steps):
    """Per-sample distance from the start (m), or None if underivable."""
    if "distance" in rdf and rdf["distance"].notna().any():
        return rdf["distance"].astype(float).ffill().bfill()  # FIT: cumulative already
    if gps_steps is not None:
        return gps_steps.cumsum()
    if speed is not None:
        steps = (speed.fillna(0) * time_deltas).where(time_deltas <= MAX_RECORDING_GAP_S, 0.0)
        return steps.cumsum()
    return None


def _moving_mask(speed, time_deltas) -> pd.Series:
    """True for samples where the rider was moving. A sample after a
    recording gap (auto-pause) is never moving; without speed data, gaps
    are the only stops we can see."""
    within = time_deltas <= MAX_RECORDING_GAP_S
    if speed is None:
        return within
    return (speed.fillna(0) > STOPPED_SPEED_MPS) & within


def _span_stats(rdf, time_deltas, moving, cum_dist, elev, i0, i1) -> dict:
    """Summary of rows i0..i1 (inclusive): moving time, distance, speed,
    climbing/descending, and HR/power averaged over moving samples."""
    moving_s = time_deltas.iloc[i0 + 1:i1 + 1][moving.iloc[i0 + 1:i1 + 1]].sum()
    out = {"moving_time_min": round(moving_s / 60, 1)}
    if cum_dist is not None:
        dist_m = cum_dist.iloc[i1] - cum_dist.iloc[i0]
        out["distance_km"] = round(dist_m / 1000, 1)
        if moving_s > 0:
            out["avg_speed_kmh"] = round(dist_m / moving_s * 3.6, 1)
    if elev is not None:
        gain, loss = _elevation_change(elev.iloc[i0:i1 + 1])
        out["elevation_gain_m"] = round(gain)
        out["elevation_loss_m"] = round(loss)
    rows = rdf.iloc[i0:i1 + 1]
    row_moving = moving.iloc[i0:i1 + 1]
    for col, key in (("heart_rate", "avg_hr"), ("power", "avg_power_w")):
        if col in rows:
            values = rows[col].astype(float)
            moving_values = values[row_moving].dropna()
            values = moving_values if not moving_values.empty else values.dropna()
            if not values.empty:
                out[key] = round(values.mean())
    return out


def _find_stops(times, time_deltas, moving, cum_dist, elev, coords=None) -> list[dict]:
    """Every stop of STOP_MIN_REPORT_S or longer, in order. Each has private
    ``_begin``/``_end`` row indices (last moving row before, last stopped row)."""
    start = times.iloc[0]
    total_s = (times.iloc[-1] - start).total_seconds() or 1.0
    high_point = None
    if elev is not None and elev.max() - elev.min() >= HIGH_POINT_MIN_RANGE_M:
        high_point = elev.max() - HIGH_POINT_FRACTION * (elev.max() - elev.min())

    stops = []

    def close(first_stopped, last_stopped):
        begin = first_stopped - 1
        duration_s = (times.iloc[last_stopped] - times.iloc[begin]).total_seconds()
        if duration_s < STOP_MIN_REPORT_S:
            return
        t0 = (times.iloc[begin] - start).total_seconds()
        t1 = (times.iloc[last_stopped] - start).total_seconds()
        if t0 / total_s < 0.05:
            position = "start"
        elif t1 / total_s > 0.95:
            position = "end"
        else:
            position = "mid-ride"
        stop = {
            "elapsed_min": round(t0 / 60, 1),
            "duration_min": round(duration_s / 60, 1),
            "position": position,
            "_begin": begin,
            "_end": last_stopped,
        }
        if cum_dist is not None:
            stop["distance_km"] = round((cum_dist.iloc[begin] - cum_dist.iloc[0]) / 1000, 1)
        if elev is not None:
            stop["elevation_m"] = round(elev.iloc[begin])
            stop["at_high_point"] = bool(high_point is not None and elev.iloc[begin] >= high_point)
        if coords is not None and not np.isnan(coords[0][begin]):
            stop["lat"], stop["lon"] = round(coords[0][begin], 5), round(coords[1][begin], 5)
        stops.append(stop)

    run_start = None
    for i in range(1, len(times)):
        if not moving.iloc[i]:
            if run_start is None:
                run_start = i
        elif run_start is not None:
            close(run_start, i - 1)
            run_start = None
    if run_start is not None:
        close(run_start, len(times) - 1)
    return stops


def _public(stop: dict) -> dict:
    return {k: v for k, v in stop.items() if not k.startswith("_")}


def _build_legs(rdf, time_deltas, moving, cum_dist, elev, stops) -> list[dict] | None:
    """Split the ride at long mid-ride stops (e.g. a coffee stop) into legs.
    Returns None unless there are at least two legs."""
    times = rdf["timestamp"]
    start = times.iloc[0]
    splits = [s for s in stops if s["position"] == "mid-ride" and s["duration_min"] * 60 >= LEG_SPLIT_STOP_S]
    if not splits:
        return None

    legs = []
    i0 = 0
    for stop in splits + [None]:
        i1 = stop["_begin"] if stop else len(rdf) - 1
        if i1 > i0:
            leg = {
                "leg": len(legs) + 1,
                "elapsed_range_min": (
                    round((times.iloc[i0] - start).total_seconds() / 60, 1),
                    round((times.iloc[i1] - start).total_seconds() / 60, 1),
                ),
                **_span_stats(rdf, time_deltas, moving, cum_dist, elev, i0, i1),
            }
            if stop:
                leg["stop_after"] = _public(stop)
            legs.append(leg)
        if stop:
            i0 = stop["_end"]
    return legs if len(legs) >= 2 else None


def _find_climbs(elev: np.ndarray) -> list[tuple[int, int]]:
    """(start, top) row indices of each climb gaining CLIMB_MIN_GAIN_M or more.
    A climb ends once the road drops more than a small tolerance below its
    top, so a short dip mid-climb doesn't split it in two."""
    climbs = []
    low = peak = 0
    for i in range(1, len(elev)):
        e = elev[i]
        if e > elev[peak]:
            peak = i
        gain = elev[peak] - elev[low]
        if elev[peak] - e > max(CLIMB_DESCENT_TOLERANCE_M, 0.1 * gain):
            if gain >= CLIMB_MIN_GAIN_M:
                climbs.append((low, peak))
            low = peak = i
        elif e < elev[low]:
            low = peak = i
    if elev[peak] - elev[low] >= CLIMB_MIN_GAIN_M:
        climbs.append((low, peak))
    return climbs


def _main_climb(rdf, time_deltas, moving, cum_dist, elev):
    """(biggest climb summary or None, number of climbs found)."""
    climbs = _find_climbs(elev.values)
    if not climbs:
        return None, 0
    low, top = max(climbs, key=lambda c: elev.iloc[c[1]] - elev.iloc[c[0]])
    gain = elev.iloc[top] - elev.iloc[low]
    stats = _span_stats(rdf, time_deltas, moving, cum_dist, elev, low, top)
    climb = {
        "gain_m": round(gain),
        "start_elapsed_min": round((rdf["timestamp"].iloc[low] - rdf["timestamp"].iloc[0]).total_seconds() / 60, 1),
        "moving_time_min": stats["moving_time_min"],
    }
    if cum_dist is not None:
        length_m = cum_dist.iloc[top] - cum_dist.iloc[low]
        if length_m > 0:
            climb["length_km"] = round(length_m / 1000, 1)
            climb["avg_gradient_pct"] = round(gain / length_m * 100, 1)
    for key in ("avg_hr", "avg_power_w"):
        if key in stats:
            climb[key] = stats[key]
    return climb, len(climbs)


def _hr_drift_blocker(stops, elev, times) -> str | None:
    """Why first-half vs second-half HR would be misleading here, or None."""
    if any(s["position"] == "mid-ride" and s["duration_min"] * 60 >= LEG_SPLIT_STOP_S for s in stops):
        return "the ride has a long mid-ride stop"
    if elev is not None:
        midpoint = times.iloc[0] + (times.iloc[-1] - times.iloc[0]) / 2
        first = _elevation_gain(elev[(times <= midpoint).values])
        second = _elevation_gain(elev[(times > midpoint).values])
        total = first + second
        if total >= 300 and max(first, second) >= 0.75 * total:
            return "most of the climbing is in one half of the ride (e.g. up a climb, then back down)"
    return None


def _classify_ride(metrics: dict, stops: list[dict]) -> dict:
    """Best guess at what kind of ride this was, with the evidence. Only a
    hint: the rider's own choice in the form always wins."""
    casual, training = [], []

    long_mid = [s for s in stops if s["position"] == "mid-ride" and s["duration_min"] * 60 >= LONG_SOCIAL_STOP_S]
    if long_mid:
        longest = max(long_mid, key=lambda s: s["duration_min"])
        where = " at the ride's high point" if longest.get("at_high_point") else ""
        casual.append(f"{round(longest['duration_min'])}-min stop mid-ride{where}")

    # Share of the ride spent stopped, ignoring stops at the very start or end
    # (waiting for friends, forgetting to stop the recording).
    elapsed, moving = metrics.get("elapsed_time_min"), metrics.get("moving_time_min")
    if moving is not None and elapsed:
        edge_stops = sum(s["duration_min"] for s in stops if s["position"] != "mid-ride")
        ride_span = elapsed - edge_stops
        stopped_share = (ride_span - moving) / ride_span if ride_span > 0 else 0
        if stopped_share >= 0.25:
            casual.append(f"stopped for {round(stopped_share * 100)}% of the ride")

    intensity = metrics.get("intensity_factor")
    if intensity is not None:
        if intensity < 0.65:
            casual.append(f"low intensity (IF {intensity})")
        elif intensity >= 0.85:
            training.append(f"hard effort (IF {intensity})")

    if casual and not training:
        guess = "casual"
    elif training and not casual:
        guess = "training"
    elif not casual and not training and intensity is not None:
        guess = "endurance"  # moderate intensity (IF 0.65-0.85), few stops
    else:
        guess = "unclear"
    return {"guess": guess, "reasons": casual + training}


def _build_segments(df, time_deltas, n_segments=4):
    """Splits the ride into n_segments equal time chunks (by elapsed time)
    and summarizes each: elevation change, avg power, avg HR. This gives
    the model positional context — e.g. so a climb in the middle of the
    ride isn't mistaken for the character of the whole ride."""
    if len(df) < n_segments * 2:
        return None

    start, end = df.index[0], df.index[-1]
    total_seconds = (end - start).total_seconds()
    if total_seconds <= 0:
        return None

    edges = [start + pd.Timedelta(seconds=total_seconds * i / n_segments) for i in range(n_segments + 1)]
    segments = []
    for i in range(n_segments):
        chunk = df[(df.index >= edges[i]) & (df.index <= edges[i + 1])]
        if chunk.empty:
            continue
        seg = {
            "segment": f"{i + 1}/{n_segments}",
            "elapsed_range_min": (
                round((edges[i] - start).total_seconds() / 60, 1),
                round((edges[i + 1] - start).total_seconds() / 60, 1),
            ),
        }
        if "elevation" in chunk and chunk["elevation"].notna().any():
            elev = chunk["elevation"].dropna()
            seg["elevation_gain_m"] = round(_elevation_gain(elev), 0)
        if "power" in chunk and chunk["power"].notna().any():
            seg["avg_power_w"] = round(chunk["power"].dropna().mean())
        if "heart_rate" in chunk and chunk["heart_rate"].notna().any():
            seg["avg_hr"] = round(chunk["heart_rate"].dropna().mean())
        segments.append(seg)
    return segments


def _prepare(records: list[dict]):
    """Shared set-up for compute_metrics and build_track: sorted, timestamped
    rows plus per-sample time deltas, speed, moving mask, distance, elevation
    and coordinates (each None when the file can't provide it)."""
    df = pd.DataFrame(records)
    if df.empty or "timestamp" not in df or df["timestamp"].isna().all():
        raise ValueError("No usable timestamped records found in this file.")

    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    df = df.set_index("timestamp")
    rdf = df.reset_index()  # positional rows, with a timestamp column
    time_deltas = df.index.to_series().diff().dt.total_seconds().fillna(0).reset_index(drop=True)
    gps_steps = _gps_step_distances(rdf)
    speed = _derive_speed_series(rdf, time_deltas, gps_steps)
    elev = None
    if "elevation" in rdf and rdf["elevation"].notna().any():
        elev = rdf["elevation"].astype(float).ffill().bfill()
    coords = None
    if {"lat", "lon"}.issubset(rdf.columns) and rdf["lat"].notna().any():
        coords = (rdf["lat"].astype(float).values, rdf["lon"].astype(float).values)
    return SimpleNamespace(
        df=df, rdf=rdf, times=rdf["timestamp"], time_deltas=time_deltas,
        gps_steps=gps_steps, speed=speed, moving=_moving_mask(speed, time_deltas),
        cum_dist=_cumulative_distance_m(rdf, time_deltas, speed, gps_steps),
        elev=elev, coords=coords,
    )


def build_track(records: list[dict], max_points: int = 600) -> dict | None:
    """Downsampled route and elevation profile for the map, chart and share
    image. Each row is [x, elevation_m, lat, lon], where x is km from the
    start (or elapsed minutes if distance can't be derived). Returns None
    when there's nothing to draw."""
    ride = _prepare(records)
    if ride.coords is None and ride.elev is None:
        return None

    n = len(ride.rdf)
    idx = np.unique(np.linspace(0, n - 1, min(n, max_points)).round().astype(int))
    if ride.cum_dist is not None:
        x = (ride.cum_dist - ride.cum_dist.iloc[0]) / 1000
        x_unit = "km"
    else:
        x = (ride.times - ride.times.iloc[0]).dt.total_seconds() / 60
        x_unit = "min"

    def num(value, digits):
        return None if value is None or np.isnan(value) else round(float(value), digits)

    rows = []
    for i in idx:
        rows.append([
            num(x.iloc[i], 3),
            num(ride.elev.iloc[i], 1) if ride.elev is not None else None,
            num(ride.coords[0][i], 5) if ride.coords is not None else None,
            num(ride.coords[1][i], 5) if ride.coords is not None else None,
        ])
    start = ride.times.iloc[0]
    if start.tzinfo is None:  # FIT timestamps are naive UTC
        start = start.tz_localize("UTC")
    return {
        "x_unit": x_unit,
        "rows": rows,
        "has_route": ride.coords is not None,
        "has_elevation": ride.elev is not None,
        "start_time": start.isoformat(),
    }


def compute_metrics(records: list[dict], ftp: int | None = None) -> dict:
    """Turns raw per-sample records into the summary metrics used by the
    AI coach prompt. Any metric whose required data isn't present in
    the file is simply omitted (set to None) rather than guessed."""
    ride = _prepare(records)
    df, rdf, times, time_deltas = ride.df, ride.rdf, ride.times, ride.time_deltas
    speed_series, moving = ride.speed, ride.moving

    elapsed_min = round((df.index[-1] - df.index[0]).total_seconds() / 60, 1)

    # --- Moving vs. elapsed time ---
    moving_s = time_deltas[moving].sum()
    moving_min = round(moving_s / 60, 1) if speed_series is not None else None

    metrics = {
        "elapsed_time_min": elapsed_min,
        "moving_time_min": moving_min,
        "ftp_w": ftp,
        "warnings": [],
    }
    if moving_min is not None and elapsed_min - moving_min > 15:
        metrics["stopped_time_min"] = round(elapsed_min - moving_min, 1)
        metrics["warnings"].append(
            f"Elapsed time ({elapsed_min} min) is significantly longer than moving "
            f"time ({moving_min} min) — the recording likely included stops. "
            f"Analysis should be based on moving time, not elapsed time."
        )
    elif speed_series is None:
        metrics["warnings"].append(
            "Could not determine moving time (no speed or GPS data) — elapsed "
            "time is used as a fallback and may include unrecorded stops."
        )

    # Use moving time as the "duration" for training-load math when we have
    # it; fall back to elapsed time only if moving time couldn't be derived.
    effective_duration_min = moving_min if moving_min is not None else elapsed_min

    # --- Distance and speed ---
    cum_dist = ride.cum_dist
    if cum_dist is not None:
        dist_m = cum_dist.iloc[-1] - cum_dist.iloc[0]
        metrics["distance_km"] = round(dist_m / 1000, 1)
        if moving_s > 0:
            metrics["avg_speed_kmh"] = round(dist_m / moving_s * 3.6, 1)

    # --- Elevation ---
    elev = ride.elev
    if elev is not None:
        metrics["elevation_gain_m"] = round(_elevation_gain(elev), 0)
    else:
        metrics["warnings"].append("No elevation data found.")

    # --- Stops and the main climb (the "shape" of the ride) ---
    stops = _find_stops(times, time_deltas, moving, cum_dist, elev, ride.coords)
    if stops:
        longest = sorted(stops, key=lambda s: s["duration_min"], reverse=True)[:5]
        metrics["stops"] = [_public(s) for s in sorted(longest, key=lambda s: s["elapsed_min"])]
    if elev is not None:
        climb, n_climbs = _main_climb(rdf, time_deltas, moving, cum_dist, elev)
        if climb:
            metrics["main_climb"] = climb
            metrics["climb_count"] = n_climbs

    # --- Heart rate (averaged over moving time, so a coffee stop with the
    # strap still on doesn't drag the average down) ---
    if "heart_rate" in rdf and rdf["heart_rate"].notna().any():
        hr_all = pd.Series(rdf["heart_rate"].astype(float).values, index=times)
        hr = hr_all[moving.values].dropna()
        if hr.empty:
            hr = hr_all.dropna()
        metrics["avg_hr"] = round(hr.mean())
        metrics["max_hr"] = int(hr_all.max())

        blocker = _hr_drift_blocker(stops, elev, times)
        if blocker:
            metrics["warnings"].append(
                f"HR drift not reported: {blocker}, so first-half and second-half "
                f"heart rate aren't comparable."
            )
        else:
            midpoint = hr.index[0] + (hr.index[-1] - hr.index[0]) / 2
            first_half = hr[hr.index <= midpoint]
            second_half = hr[hr.index > midpoint]
            if len(first_half) > 0 and len(second_half) > 0 and first_half.mean() > 0:
                drift = (second_half.mean() - first_half.mean()) / first_half.mean() * 100
                metrics["hr_drift_pct"] = round(drift, 1)
    else:
        metrics["warnings"].append("No heart rate data found.")

    # --- Power (only present in most FIT files, and GPX files that
    # explicitly include a power meter extension) ---
    if "power" in rdf and rdf["power"].notna().any():
        power_all = pd.Series(rdf["power"].astype(float).values, index=times)
        # Moving samples only: zeros logged while standing at a café are
        # not part of the ride's effort.
        power = power_all[moving.values].dropna()
        if power.empty:
            power = power_all.dropna()
        # 1-second blocks of continuous riding, split at pauses, so rolling
        # windows are meaningful with irregular recording intervals and
        # never span a stop.
        blocks = _continuous_blocks(power)

        metrics["avg_power_w"] = round(power.mean())
        # Normalized Power: 30s rolling avg, raised to 4th power, mean, 4th root
        rolling_30s = pd.concat([b.rolling(30, min_periods=1).mean() for b in blocks])
        np_val = (rolling_30s ** 4).mean() ** 0.25
        metrics["normalized_power_w"] = round(np_val)

        if ftp:
            intensity_factor = np_val / ftp
            metrics["intensity_factor"] = round(intensity_factor, 2)
            # Use effective (moving) duration, not raw elapsed time, so long
            # stops don't inflate TSS.
            tss = (effective_duration_min / 60) * intensity_factor**2 * 100
            metrics["tss"] = round(tss)

        for label, window_s in [("best_5s_w", 5), ("best_1min_w", 60),
                                ("best_5min_w", 300), ("best_20min_w", 1200)]:
            long_enough = [b for b in blocks if len(b) >= window_s]
            if long_enough:
                metrics[label] = round(max(b.rolling(window_s).mean().max() for b in long_enough))
    else:
        metrics["warnings"].append(
            "No power data found — this is common for GPX files without a "
            "power meter extension. Power-based metrics (NP, IF, TSS, power "
            "curve) will be unavailable for this ride."
        )

    # --- Timeline: legs split at long stops (e.g. up to the café, then home),
    # or equal time segments for a ride without a long stop ---
    legs = _build_legs(rdf, time_deltas, moving, cum_dist, elev, stops)
    if legs:
        metrics["legs"] = legs
    else:
        segments = _build_segments(df, time_deltas)
        if segments:
            metrics["segments"] = segments

    metrics["ride_character"] = _classify_ride(metrics, stops)
    return metrics


if __name__ == "__main__":
    # Example usage — replace with a real file path
    file_path = "example_ride.fit"  # or "example_ride.gpx"
    ftp = 250  # set to the rider's known FTP, or None if unknown

    records = load_ride(file_path)
    metrics = compute_metrics(records, ftp=ftp)

    for warning in metrics.pop("warnings"):
        print(f"Note: {warning}")
    print(metrics)
