"""Ride-shape metrics: distance, stops, legs, main climb, ride-type guess."""
from datetime import timedelta

import pytest

from src.ride_parser import compute_metrics
from tests.conftest import START, make_records

CLIMB_S, STOP_S, DESCENT_S = 70 * 60, 45 * 60, 25 * 60


def coffee_ride(auto_pause: bool):
    """Up a 800 m climb at 3 m/s, 45 min at the summit café, back down at
    8.4 m/s. With auto_pause the device logs nothing during the stop;
    otherwise it keeps recording at 0 km/h with HR still on."""
    climb = make_records(CLIMB_S, speed=3.0, hr=140, power=150,
                         elevation=lambda i: 100 + i * 800 / CLIMB_S)
    stop_start = START + timedelta(seconds=CLIMB_S)
    stop = [] if auto_pause else make_records(STOP_S, start=stop_start, speed=0.0, hr=80, power=0, elevation=900)
    descent = make_records(DESCENT_S, start=stop_start + timedelta(seconds=STOP_S), speed=8.4, hr=100, power=20,
                           elevation=lambda i: 900 - i * 800 / DESCENT_S)
    return climb + stop + descent


@pytest.fixture(params=[False, True], ids=["recording-through-stop", "auto-pause"])
def coffee(request):
    return compute_metrics(coffee_ride(auto_pause=request.param), ftp=250)


def test_coffee_ride_distance_and_speed(coffee):
    assert coffee["distance_km"] == pytest.approx(25.2, abs=0.1)
    assert coffee["moving_time_min"] == pytest.approx(95, abs=0.2)
    assert coffee["avg_speed_kmh"] == pytest.approx(15.9, abs=0.1)


def test_coffee_stop_is_found_at_the_summit(coffee):
    [stop] = coffee["stops"]
    assert stop["duration_min"] == pytest.approx(45, abs=0.1)
    assert stop["position"] == "mid-ride"
    assert stop["at_high_point"] is True
    assert stop["distance_km"] == pytest.approx(12.6, abs=0.1)


def test_coffee_ride_is_split_into_legs(coffee):
    up, down = coffee["legs"]
    assert up["elevation_gain_m"] == pytest.approx(800, abs=5)
    assert down["elevation_loss_m"] == pytest.approx(800, abs=5)
    assert up["stop_after"]["duration_min"] == pytest.approx(45, abs=0.1)
    assert "stop_after" not in down
    assert "segments" not in coffee  # legs replace equal-time segments


def test_coffee_ride_main_climb(coffee):
    climb = coffee["main_climb"]
    assert climb["gain_m"] == pytest.approx(800, abs=5)
    assert climb["length_km"] == pytest.approx(12.6, abs=0.1)
    assert climb["avg_gradient_pct"] == pytest.approx(6.35, abs=0.1)  # 800 m / 12.6 km
    assert climb["moving_time_min"] == pytest.approx(70, abs=0.2)
    assert climb["avg_hr"] == 140


def test_coffee_stop_does_not_drag_down_averages(coffee):
    # Moving samples only: (70 min @ 140 + 25 min @ 100) / 95 min
    assert coffee["avg_hr"] == pytest.approx(129.5, abs=0.6)
    assert coffee["avg_power_w"] == pytest.approx(116, abs=1)


def test_hr_drift_is_withheld_on_coffee_ride(coffee):
    assert "hr_drift_pct" not in coffee
    assert any(w.startswith("HR drift not reported") for w in coffee["warnings"])


def test_coffee_ride_is_classified_casual(coffee):
    character = coffee["ride_character"]
    assert character["guess"] == "casual"
    assert any("stop mid-ride at the ride's high point" in r for r in character["reasons"])


# --- Other ride shapes ------------------------------------------------------

def test_hard_steady_ride_is_classified_training():
    m = compute_metrics(make_records(3600, power=230, hr=160), ftp=250)
    assert m["ride_character"]["guess"] == "training"
    assert "hr_drift_pct" in m
    assert "segments" in m and "legs" not in m


def test_moderate_ride_without_stops_is_endurance():
    m = compute_metrics(make_records(3600, power=180), ftp=250)  # IF 0.72
    assert m["ride_character"]["guess"] == "endurance"


def test_no_ftp_and_no_stops_is_unclear():
    m = compute_metrics(make_records(3600, power=180))
    assert m["ride_character"]["guess"] == "unclear"


def test_recording_left_on_at_the_end_is_not_a_social_stop():
    ride = make_records(3600, power=180)
    ride += make_records(1200, start=START + timedelta(seconds=3600), speed=0.0, power=0)
    m = compute_metrics(ride, ftp=250)
    [stop] = m["stops"]
    assert stop["position"] == "end"
    assert m["ride_character"]["guess"] == "endurance"
    assert "legs" not in m


def test_traffic_light_stops_are_not_reported():
    ride = make_records(1800, power=180)
    ride += make_records(60, start=START + timedelta(seconds=1800), speed=0.0)
    ride += make_records(1800, start=START + timedelta(seconds=1860), power=180)
    assert "stops" not in compute_metrics(ride)


def test_distance_from_gps_when_no_speed_field():
    ride = make_records(600, speed=None)
    for i, r in enumerate(ride):
        r["lat"], r["lon"] = 46.0 + i * 0.0001, 7.0  # ~11.1 m north per second
    m = compute_metrics(ride)
    assert m["distance_km"] == pytest.approx(6.67, abs=0.05)
    assert m["avg_speed_kmh"] == pytest.approx(40, abs=0.5)


def test_fit_distance_field_is_preferred():
    ride = make_records(600, speed=8.0)
    for i, r in enumerate(ride):
        r["distance"] = i * 5.0
    assert compute_metrics(ride)["distance_km"] == pytest.approx(3.0, abs=0.01)


def test_rolling_hills_count_separate_climbs():
    # Three 100 m hills with 100 m descents between them.
    def elevation(i):
        phase = (i // 600) % 2
        offset = i % 600
        return 100 + (offset / 6 if phase == 0 else 100 - offset / 6)
    m = compute_metrics(make_records(3600, elevation=elevation))
    assert m["climb_count"] == 3
    assert m["main_climb"]["gain_m"] == pytest.approx(100, abs=2)
