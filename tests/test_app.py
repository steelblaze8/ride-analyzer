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


def test_index_has_loading_indicator(client):
    html = client.get("/").get_data(as_text=True)
    assert 'id="loading"' in html and "Analyzing your ride" in html


def test_result_page_has_map_profile_and_share_data(client):
    import json
    import re
    html = post_ride(client, ride_type="auto").get_data(as_text=True)
    assert 'id="map"' in html and 'id="profile"' in html and 'id="share-canvas"' in html
    assert 'integrity="sha256-' in html  # Leaflet pinned with SRI
    blob = re.search(r'<script type="application/json" id="ride-data">(.*?)</script>', html, re.S).group(1)
    data = json.loads(blob)
    assert data["track"]["has_route"] and data["track"]["x_unit"] == "km"
    assert data["summary"] == "Lovely coffee ride."
    [stop] = [s for s in data["stops"] if s["position"] == "mid-ride"]
    assert stop["at_high_point"] and stop["lat"] is not None


def test_static_scripts_are_served(client):
    for name in ("result.js", "share.js"):
        assert client.get(f"/static/{name}").status_code == 200


def test_rate_limit_is_per_visitor_behind_proxy(client):
    """Behind Render's proxy every request arrives from the proxy's address;
    the limit must follow X-Forwarded-For, or one visitor blocks everyone."""
    app_module.limiter.enabled = True
    app_module.limiter.reset()
    proxy = {"REMOTE_ADDR": "10.0.0.1"}

    def post_from(ip):
        return client.post("/analyze", data={}, environ_base=proxy,
                           headers={"X-Forwarded-For": ip}).status_code

    try:
        assert [post_from("203.0.113.5") for _ in range(10)] == [200] * 10
        assert post_from("203.0.113.5") == 429          # same visitor: limited
        assert post_from("198.51.100.7") == 200         # someone else: unaffected
        # A spoofed left-hand entry doesn't help: the proxy-appended one counts.
        assert post_from("1.2.3.4, 203.0.113.5") == 429
    finally:
        app_module.limiter.reset()
