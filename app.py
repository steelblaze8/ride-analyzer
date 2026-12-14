# Update app to use src package
from src.ride_parser import build_track, compute_metrics, load_ride
from src.ride_analyzer import RIDE_TYPES, analyze_ride, resolve_ride_type

import os
import tempfile
import traceback

from flask import Flask, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.middleware.proxy_fix import ProxyFix

app = Flask(__name__)

# Render (and any CDN in front of it) proxies every request, so without this
# request.remote_addr is the proxy's address and ALL visitors share one rate
# limit. ProxyFix takes the client IP from X-Forwarded-For, trusting only the
# entries our own proxies appended (the rightmost N), so a client can't spoof
# it by sending the header itself. Render adds 1 hop; set TRUSTED_PROXY_HOPS=2
# if you put Cloudflare's proxy (orange cloud) in front. Set it to 0 when
# running with no proxy at all.
TRUSTED_PROXY_HOPS = int(os.environ.get("TRUSTED_PROXY_HOPS", "1"))
if TRUSTED_PROXY_HOPS > 0:
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=TRUSTED_PROXY_HOPS, x_proto=TRUSTED_PROXY_HOPS)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload cap

# Basic abuse protection: since this uses YOUR OpenRouter key for every
# visitor, an unlimited endpoint means anyone could burn through your
# free‑tier rate limits (or run up costs if you ever switch to paid
# models). This caps each visitor's IP to a modest number of analyses.
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",  # fine for a single small instance; not for multi-instance scaling
)

ALLOWED_EXTENSIONS = {".fit", ".gpx"}


def render_index(error=None, ride_type="auto"):
    return render_template("index.html", error=error, ride_types=RIDE_TYPES, selected_ride_type=ride_type)


@app.route("/", methods=["GET"])
def index():
    return render_index()


@app.route("/analyze", methods=["POST"])
@limiter.limit("10 per hour")
def analyze():
    uploaded_file = request.files.get("ride_file")
    ftp_raw = request.form.get("ftp", "").strip()
    ftp = int(ftp_raw) if ftp_raw.isdigit() else None
    ride_type = request.form.get("ride_type", "auto")
    if ride_type not in RIDE_TYPES:
        ride_type = "auto"

    if not uploaded_file or uploaded_file.filename == "":
        return render_index("Please choose a .fit or .gpx file.", ride_type)

    ext = os.path.splitext(uploaded_file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return render_index(f"Unsupported file type '{ext}'. Use .fit or .gpx.", ride_type)

    # Save to a temp file — the parser reads from a filesystem path.
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        uploaded_file.save(tmp.name)
        tmp_path = tmp.name

    try:
        records = load_ride(tmp_path)
        metrics = compute_metrics(records, ftp=ftp)
        warnings = metrics.pop("warnings", [])
        style, source = resolve_ride_type(ride_type, metrics)
        summary = analyze_ride(metrics, ride_type)
        ride_type_label = RIDE_TYPES.get(style, "Not sure — described without assuming a purpose")
        # Everything the map, elevation chart and share image draw, handed
        # to static/result.js as one JSON blob.
        ride_data = {
            "track": build_track(records),
            "stops": metrics.get("stops", []),
            "summary": summary,
            "ride_type": ride_type_label if style != "neutral" else None,
            "stats": {k: metrics.get(k) for k in (
                "distance_km", "elevation_gain_m", "moving_time_min", "avg_speed_kmh", "avg_hr", "avg_power_w",
            )},
        }
        return render_template(
            "result.html",
            summary=summary,
            metrics=metrics,
            warnings=warnings,
            filename=uploaded_file.filename,
            ride_type_label=ride_type_label,
            ride_type_source=source,
            ride_data=ride_data,
        )
    except Exception:
        # Log the real error server‑side for debugging, but show visitors
        # a generic message — a raw traceback/exception can leak file
        # paths, library versions, or other internals.
        traceback.print_exc()
        return render_index(
            "Something went wrong processing that file. Double-check it's a valid .fit or .gpx export and try again.",
            ride_type,
        )
    finally:
        os.unlink(tmp_path)


if __name__ == "__main__":
    # For local testing only. In production, a WSGI server (gunicorn)
    # runs this instead — see Procfile — so debug mode never runs on the host.
    app.run(debug=True)
