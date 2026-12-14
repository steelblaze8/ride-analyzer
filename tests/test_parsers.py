"""GPX/FIT parsing robustness and the route/profile track for the map."""
from datetime import timezone
from types import SimpleNamespace

import pytest

import src.ride_parser as rp
from tests.conftest import make_records

GPX_HEAD = ('<?xml version="1.0"?><gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1" '
            'xmlns:gpxtpx="http://www.garmin.com/xmlschemas/TrackPointExtension/v1"><trk><trkseg>')
GPX_TAIL = "</trkseg></trk></gpx>"


def write_gpx(tmp_path, points: str, head=GPX_HEAD):
    path = tmp_path / "ride.gpx"
    path.write_text(head + points + GPX_TAIL, encoding="utf-8")
    return str(path)


def trkpt(time="2026-06-01T08:00:00Z", ele="100", hr="140", lat="46.0", lon="7.0"):
    ele_tag = f"<ele>{ele}</ele>" if ele is not None else ""
    time_tag = f"<time>{time}</time>" if time is not None else ""
    ext = (f"<extensions><gpxtpx:TrackPointExtension><gpxtpx:hr>{hr}</gpxtpx:hr>"
           f"</gpxtpx:TrackPointExtension></extensions>") if hr is not None else ""
    return f'<trkpt lat="{lat}" lon="{lon}">{ele_tag}{time_tag}{ext}</trkpt>'


# --- GPX ------------------------------------------------------------------

def test_gpx_decimal_sensor_values(tmp_path):
    [rec] = rp.parse_gpx(write_gpx(tmp_path, trkpt(hr="142.0")))
    assert rec["heart_rate"] == 142


def test_gpx_empty_and_garbage_values_become_none(tmp_path):
    recs = rp.parse_gpx(write_gpx(tmp_path, trkpt(ele="") + trkpt(ele="n/a", hr="abc", lat="x")))
    assert [r["elevation"] for r in recs] == [None, None]
    assert recs[1]["heart_rate"] is None
    assert recs[1]["lat"] is None


def test_gpx_timestamp_formats(tmp_path):
    recs = rp.parse_gpx(write_gpx(tmp_path, "".join([
        trkpt(time="2026-06-01T08:00:00Z"),
        trkpt(time="2026-06-01T08:00:01.5Z"),           # 1 fractional digit
        trkpt(time="2026-06-01T08:00:02.123456789Z"),   # 9 fractional digits
        trkpt(time="not a time"),
        trkpt(time=None),
    ])))
    times = [r["timestamp"] for r in recs]
    assert times[0].tzinfo is not None
    assert times[1].astimezone(timezone.utc).microsecond == 500_000
    assert times[2].second == 2
    assert times[3] is None and times[4] is None


def test_gpx_entity_expansion_is_rejected(tmp_path):
    bomb_head = ('<?xml version="1.0"?><!DOCTYPE gpx [<!ENTITY a "aaaaaaaaaa">'
                 '<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>' + GPX_HEAD.split("?>", 1)[1])
    with pytest.raises(Exception):
        rp.parse_gpx(write_gpx(tmp_path, trkpt(ele="&b;"), head=bomb_head))


# --- FIT ------------------------------------------------------------------

class FakeFit:
    def __init__(self, rows):
        self.rows = rows

    def get_messages(self, name):
        assert name == "record"
        return [[SimpleNamespace(name=k, value=v, units=u) for k, (v, u) in row.items()] for row in self.rows]


def test_fit_altitude_zero_and_semicircles(monkeypatch):
    row = {
        "timestamp": ("2026-06-01T08:00:00", None),
        "altitude": (0.0, "m"),              # sea level must not fall through
        "speed": (0.0, "m/s"),
        "position_lat": (2**30, "semicircles"),    # 90 deg
        "position_long": (-2**29, "semicircles"),  # -45 deg
    }
    monkeypatch.setattr(rp, "fitparse", SimpleNamespace(FitFile=lambda path: FakeFit([row])))
    [rec] = rp.parse_fit("ride.fit")
    assert rec["elevation"] == 0.0
    assert rec["speed"] == 0.0
    assert rec["lat"] == pytest.approx(90.0)
    assert rec["lon"] == pytest.approx(-45.0)


def test_fit_prefers_enhanced_fields(monkeypatch):
    row = {
        "timestamp": ("2026-06-01T08:00:00", None),
        "altitude": (None, "m"),
        "enhanced_altitude": (812.4, "m"),
        "enhanced_speed": (8.5, "m/s"),
        "speed": (8.0, "m/s"),
    }
    monkeypatch.setattr(rp, "fitparse", SimpleNamespace(FitFile=lambda path: FakeFit([row])))
    [rec] = rp.parse_fit("ride.fit")
    assert rec["elevation"] == 812.4
    assert rec["speed"] == 8.5
    assert rec["lat"] is None


# --- Track for the map / chart / share image -------------------------------

def test_build_track_downsamples_and_uses_km():
    ride = make_records(3600, elevation=lambda i: 100 + i / 36)
    for i, r in enumerate(ride):
        r["lat"], r["lon"] = 46.0 + i * 0.00005, 7.0
    track = rp.build_track(ride, max_points=200)
    assert track["x_unit"] == "km"
    assert track["has_route"] and track["has_elevation"]
    assert len(track["rows"]) <= 200
    xs = [r[0] for r in track["rows"]]
    assert xs == sorted(xs) and xs[0] == 0
    assert xs[-1] == pytest.approx(20.0, abs=0.1)  # GPS: 0.00005 deg/s ~ 5.56 m/s for an hour
    assert track["rows"][-1][1] == pytest.approx(200, abs=0.1)
    assert track["start_time"].startswith("2026-06-01T08:00:00")


def test_build_track_without_route_or_elevation_is_none():
    assert rp.build_track(make_records(60)) is None


def test_stops_carry_coordinates():
    from datetime import timedelta
    from tests.conftest import START
    ride = make_records(600) + make_records(900, start=START + timedelta(seconds=600), speed=0.0) \
        + make_records(600, start=START + timedelta(seconds=1500))
    for i, r in enumerate(ride):
        r["lat"], r["lon"] = 46.0 + min(i, 600) * 0.0001, 7.0
    [stop] = rp.compute_metrics(ride)["stops"]
    assert stop["lat"] == pytest.approx(46.0599, abs=1e-4)
    assert stop["lon"] == 7.0
