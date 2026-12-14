import pytest
import requests

import src.ride_analyzer as ra

METRICS = {"moving_time_min": 60, "avg_power_w": 200}


class FakeResponse:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self.ok = status < 400
        self._body = body if body is not None else {
            "model": "fake", "choices": [{"message": {"content": "Nice ride."}}],
        }
        self.text = str(self._body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(self.status_code)


@pytest.fixture
def calls(monkeypatch):
    """Record every requests.post call; tests set ``calls.responder``."""
    class CallLog(list):
        responder = None

    log = CallLog()

    def fake_post(url, **kwargs):
        log.append((url, kwargs))
        return log.responder(url)

    log.responder = lambda url: FakeResponse()
    monkeypatch.setattr(ra.requests, "post", fake_post)
    monkeypatch.setattr(ra.time, "sleep", lambda s: None)
    monkeypatch.setattr(ra, "GROQ_API_KEY", "test-key")
    return log


def test_every_request_has_a_timeout(calls):
    assert ra.analyze_ride(METRICS) == "Nice ride."
    assert calls
    for _, kwargs in calls:
        assert 0 < kwargs["timeout"] <= ra.REQUEST_TIMEOUT_S


def test_groq_timeouts_fall_back_to_openrouter(calls):
    def responder(url):
        if url == ra.GROQ_URL:
            raise requests.Timeout("too slow")
        return FakeResponse()

    calls.responder = responder
    assert ra.analyze_ride(METRICS) == "Nice ride."
    assert calls[-1][0] == ra.OPENROUTER_URL


def test_spent_budget_stops_instead_of_hanging(calls, monkeypatch):
    monkeypatch.setattr(ra, "TOTAL_BUDGET_S", 0)
    monkeypatch.setattr(ra, "GROQ_BUDGET_S", 0)
    with pytest.raises(TimeoutError):
        ra.analyze_ride(METRICS)
    assert calls == []


# --- Ride-type prompts ------------------------------------------------------

from src.ride_parser import compute_metrics  # noqa: E402
from tests.test_ride_shape import coffee_ride  # noqa: E402

COFFEE = compute_metrics(coffee_ride(auto_pause=False), ftp=250)


def test_auto_uses_parser_guess_and_rider_choice_wins():
    assert ra.resolve_ride_type("auto", COFFEE) == ("casual", "auto")
    assert ra.resolve_ride_type("race", COFFEE) == ("race", "rider")
    assert ra.resolve_ride_type("auto", {"ride_character": {"guess": "unclear"}}) == ("neutral", "auto")
    assert ra.resolve_ride_type("bogus", {}) == ("neutral", "auto")


def flat(text):
    return " ".join(text.split())


def test_casual_prompt_has_no_training_framing_or_jargon():
    system, user = (m["content"] for m in ra.build_messages(COFFEE, "casual"))
    assert '"focus for next time" suggestion' not in flat(system)
    assert "give no training advice" in flat(system)
    for jargon in ("TSS", "Intensity Factor", "Normalized power", "FTP on file"):
        assert jargon not in user
    assert "Distance: 25.2 km" in user
    assert "stop at the ride's high point" in user


def test_training_prompt_keeps_coaching_and_load_metrics():
    system, user = (m["content"] for m in ra.build_messages(COFFEE, "training"))
    assert '"focus for next time" suggestion' in flat(system)
    assert "TSS:" in user and "Intensity Factor:" in user
    assert "chosen by the rider" in user


def test_unclear_ride_gets_neutral_framing():
    system, user = (m["content"] for m in ra.build_messages({"ride_character": {"guess": "unclear"}}, "auto"))
    assert "purpose you don't know" in flat(system)
    assert "without assuming its purpose" in user


def test_analyze_ride_sends_the_ride_type_prompt(calls):
    ra.analyze_ride(COFFEE, "casual")
    sent = calls[0][1]["data"]
    assert "a friend who rides" in sent
