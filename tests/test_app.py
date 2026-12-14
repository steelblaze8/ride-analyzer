"""Web app: ride-type choice flows from the form to the analysis and page.
The LLM call is stubbed out, so these tests make no network requests."""
import io
from datetime import timedelta

import pytest

import app as app_module
from tests.conftest import START

M_PER_DEG_LAT = 111_195


def coffee_ride_gpx() -> bytes:
    """GPX sampled every 5 s: 60 min climbing 600 m at 3 m/s, 40 min stopped
    at the top, 20 min descending at 9 m/s."""
    points, t, lat, ele = [], START, 46.0, 400.0

    def add(hr):
        points.append(
            f'<trkpt lat="{lat:.6f}" lon="7.000000"><ele>{ele:.1f}</ele>'
            f'<time>{t.strftime("%Y-%m-%dT%H:%M:%SZ")}</time>'
            f"<extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>{hr}</gpxtpx:hr>"
            f"</gpxtpx:TrackPointExtension></extensions></trkpt>"
        )

    for phase_s, speed, climb_m, hr in ((3600, 3.0, 600, 140), (2400, 0.0, 0, 85), (1200, 9.0, -600, 105)):
        for _ in range(phase_s // 5):
            t += timedelta(seconds=5)
            lat += speed * 5 / M_PER_DEG_LAT
            ele += climb_m / (phase_s / 5)
            add(hr)

    return (
        '<?xml version="1.0"?><gpx version="1.1" creator="test" '
        'xmlns="http://www.topografix.com/GPX/1/1" '
        'xmlns:gpxtpx="http://www.garmin.com/xmlschemas/TrackPointExtension/v1">'
        "<trk><trkseg>" + "".join(points) + "</trkseg></trk></gpx>"
    ).encode()


@pytest.fixture
def client(monkeypatch):
    calls = []

    def fake_analyze(metrics, ride_type="auto"):
        calls.append(ride_type)
        return "Lovely coffee ride."

    monkeypatch.setattr(app_module, "analyze_ride", fake_analyze)
    app_module.limiter.enabled = False
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        c.analyze_calls = calls
        yield c
    app_module.limiter.enabled = True


def post_ride(client, **form):
    data = {"ride_file": (io.BytesIO(coffee_ride_gpx()), "coffee.gpx"), **form}
    return client.post("/analyze", data=data, content_type="multipart/form-data")


def test_form_offers_ride_types(client):
    html = client.get("/").get_data(as_text=True)
    assert 'name="ride_type"' in html
    assert "Casual / social" in html


def test_auto_detects_coffee_ride(client):
    html = post_ride(client, ride_type="auto").get_data(as_text=True)
    assert client.analyze_calls == ["auto"]
    assert "Lovely coffee ride." in html
    assert "Casual / social" in html and "auto-detected" in html
    assert "at the top" in html  # ride-shape section shows the summit stop


def test_rider_choice_is_passed_through(client):
    html = post_ride(client, ride_type="training").get_data(as_text=True)
    assert client.analyze_calls == ["training"]
    assert "Training / workout" in html
    assert "auto-detected" not in html


def test_unknown_ride_type_falls_back_to_auto(client):
    post_ride(client, ride_type="<script>")
    assert client.analyze_calls == ["auto"]
