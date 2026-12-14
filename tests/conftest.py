from datetime import datetime, timedelta, timezone

import pytest

START = datetime(2026, 6, 1, 8, 0, 0, tzinfo=timezone.utc)


def make_records(seconds, start=START, *, power=None, hr=None, speed=8.0, elevation=None):
    """Build 1 Hz ride records like parse_fit() returns.

    ``power``, ``hr`` and ``elevation`` may each be a constant or a
    function of the sample index; ``None`` leaves the channel empty.
    """
    def value(spec, i):
        return spec(i) if callable(spec) else spec

    return [
        {
            "timestamp": start + timedelta(seconds=i),
            "power": value(power, i),
            "heart_rate": value(hr, i),
            "cadence": None,
            "elevation": value(elevation, i),
            "distance": None,
            "speed": value(speed, i),
        }
        for i in range(seconds)
    ]


@pytest.fixture
def records_factory():
    return make_records
