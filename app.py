# Update app to use src package
from src.ride_parser import load_ride, compute_metrics
from src.ride_analyzer import RIDE_TYPES, analyze_ride, resolve_ride_type

import os
import tempfile
import traceback

from flask import Flask, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

app = Flask(__name__)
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
        return render_template(
            "result.html",
            summary=summary,
            metrics=metrics,
            warnings=warnings,
            filename=uploaded_file.filename,
            ride_type_label=RIDE_TYPES.get(style, "Not sure — described without assuming a purpose"),
            ride_type_source=source,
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
