from datetime import timedelta

import pytest

from src.ride_parser import compute_metrics
from tests.conftest import START, make_records

PAUSE = timedelta(minutes=20)


def two_blocks_with_pause(first_s, second_s, **channels_by_block):
    """Two recording blocks separated by a 20-minute auto-pause gap (no
    records at all during the pause, as Garmin auto-pause produces)."""
    first = make_records(first_s, **{k: v[0] for k, v in channels_by_block.items()})
    second_start = START + timedelta(seconds=first_s) + PAUSE
    second = make_records(second_s, start=second_start, **{k: v[1] for k, v in channels_by_block.items()})
    return first + second


# --- Basics ---------------------------------------------------------------

def test_constant_power_ride():
    m = compute_metrics(make_records(3600, power=200, hr=140), ftp=250)
    assert m["elapsed_time_min"] == 60.0
    assert m["moving_time_min"] == 60.0
    assert m["avg_power_w"] == 200
    assert m["normalized_power_w"] == 200
    assert m["intensity_factor"] == 0.8
    assert m["tss"] == 64
    assert m["best_5s_w"] == m["best_20min_w"] == 200
    assert m["avg_hr"] == 140


def test_no_power_ride_omits_power_metrics_and_warns():
    m = compute_metrics(make_records(600, hr=130), ftp=250)
    for key in ("avg_power_w", "normalized_power_w", "intensity_factor", "tss", "best_5s_w"):
        assert key not in m
    assert any("No power data" in w for w in m["warnings"])


def test_no_timestamps_raises():
    records = make_records(10, power=200)
    for r in records:
        r["timestamp"] = None
    with pytest.raises(ValueError):
        compute_metrics(records)


def test_hr_drift():
    m = compute_metrics(make_records(3600, hr=lambda i: 140 if i < 1800 else 154))
    assert m["hr_drift_pct"] == pytest.approx(10.0, abs=0.1)


def test_segments_cover_the_ride():
    m = compute_metrics(make_records(3600, power=200, hr=140, elevation=100))
    assert [s["segment"] for s in m["segments"]] == ["1/4", "2/4", "3/4", "4/4"]


# --- Auto-pause gaps ------------------------------------------------------

def test_auto_pause_gap_is_not_moving_time():
    records = two_blocks_with_pause(1800, 1800, power=(200, 200))
    m = compute_metrics(records, ftp=250)
    assert m["elapsed_time_min"] == pytest.approx(80, abs=0.1)
    assert m["moving_time_min"] == pytest.approx(60, abs=0.1)
    # TSS uses moving time, so the pause must not inflate it.
    assert m["tss"] == 64


def test_normalized_power_ignores_pauses():
    records = two_blocks_with_pause(1800, 1800, power=(100, 300))
    m = compute_metrics(records)
    expected_np = ((100**4 + 300**4) / 2) ** 0.25  # ≈ 253 W
    assert m["normalized_power_w"] == pytest.approx(expected_np, abs=1)


def test_best_efforts_do_not_bridge_a_pause():
    # Two 15-minute efforts separated by a stop: there is no continuous
    # 20-minute effort, so best_20min must not be reported.
    records = two_blocks_with_pause(900, 900, power=(300, 300))
    m = compute_metrics(records)
    assert m["best_5min_w"] == 300
    assert "best_20min_w" not in m


# --- Elevation ------------------------------------------------------------

def test_elevation_noise_is_not_counted_as_climbing():
    # Flat ride with ±0.5 m altimeter jitter on every sample.
    m = compute_metrics(make_records(3600, elevation=lambda i: 100 + (0.5 if i % 2 else -0.5)))
    assert m["elevation_gain_m"] <= 5


def test_steady_climb_is_counted():
    m = compute_metrics(make_records(3600, elevation=lambda i: i / 12))  # 0 -> 300 m
    assert m["elevation_gain_m"] == pytest.approx(300, abs=3)
