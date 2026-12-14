# -*- coding: utf-8 -*-
""" Original *ride_analyzer.py* moved into the src package.

The full implementation is retained verbatim, with only import paths
adjusted for the new package layout.
"""
import requests
import json
import time
import os
from dotenv import load_dotenv

load_dotenv()  # reads .env in the current directory and loads it into os.environ

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# Per-request timeout, and an overall budget for one analyze_ride() call
# across every model/retry. The budget must stay below gunicorn's
# --timeout (120s, see Procfile) or the worker is killed mid-request.
REQUEST_TIMEOUT_S = 30
TOTAL_BUDGET_S = 90
GROQ_BUDGET_S = 50  # Groq's share, so the OpenRouter fallback always gets time too

if not GROQ_API_KEY:
    print("WARNING: GROQ_API_KEY environment variable is not set.")
if not OPENROUTER_API_KEY:
    print("WARNING: OPENROUTER_API_KEY environment variable is not set.")

# --- Ride types -------------------------------------------------------------
# What the rider can pick in the form. "auto" uses the parser's guess
# (metrics["ride_character"]); if that guess is unclear, the "neutral"
# style describes the ride without assuming it was a workout.
RIDE_TYPES = {
    "auto": "Auto-detect",
    "casual": "Casual / social (e.g. coffee ride)",
    "endurance": "Endurance / long steady ride",
    "training": "Training / workout",
    "race": "Race",
    "commute": "Commute",
}

STYLES = {
    "training": """You are an experienced cycling coach reviewing a training ride.
Write for an intermediate/advanced cyclist who understands FTP, normalized
power and TSS; don't over-explain basics. If the data suggests something
notable (big HR drift, a new best effort, clear fatigue in the back half),
say so plainly. Keep it to 3-5 sentences plus one clear "focus for next
time" suggestion.""",

    "race": """You are an experienced cycling coach reviewing a race. Comment on
pacing and where the hardest efforts happened, and whether the rider held
up or faded late, using the segment or leg breakdown. The rider
understands FTP, normalized power and TSS. Keep it to 3-5 sentences plus
one takeaway for the next race.""",

    "endurance": """You are a cycling coach reviewing an endurance ride, where a steady,
controlled aerobic effort is the goal. Comment on how steady the effort
was and how the rider handled the distance and climbing. Never criticize
low intensity: easy is the point. Keep it to 3-4 sentences; add a
suggestion only if the data clearly supports one.""",

    "casual": """You are a friend who rides, chatting with the rider after a relaxed,
social ride, such as a coffee ride. Tell the story of the ride in order:
where they climbed, where they stopped, how they got home. Lead with
distance, climbing and time on the bike. A long stop, especially at the
top of a climb, is the point of the ride (coffee, a view, friends), not a
break in effort. Keep training jargon (FTP, NP, IF, TSS, zones) out of it
and give no training advice or "focus for next time". Describe effort in
plain terms only (e.g. "heart rate stayed relaxed on the climb"). Keep it
to 3-4 warm, relaxed sentences.""",

    "commute": """You are writing a quick note about a commute by bike. Mention time,
distance and anything notable, like a big hill or a long stop. No
training advice. Keep it to 2-3 sentences.""",

    "neutral": """You are an experienced cyclist reviewing a ride whose purpose you
don't know. Describe what happened: distance, climbing, time, stops and
effort. Don't assume it was a workout or that the rider was trying to go
hard, and don't treat easy riding or stops as weaknesses. Give a training
suggestion only if the data clearly shows a hard, structured effort.
Keep it to 3-5 sentences.""",
}

SHARED_RULES = """Rules:
- Never invent numbers. Only reference the metrics given to you.
- CRITICAL: If a metric (e.g. heart rate, power) is not present in the
  data provided, do NOT mention it, estimate it, or state any number for
  it — not even a plausible-sounding one. Inventing a number that isn't
  in the data is a serious error, worse than saying nothing about it.
- Be specific: reference actual numbers from the data, not vague praise.
- Avoid generic filler like "great job" or "keep up the good work" unless
  the data specifically supports it.
- If the ride is broken into legs or segments, use them to understand its
  shape (where the climbing, stops and hard efforts happened). Never
  assume the whole ride matches one part of it.
- Base effort and duration on moving time, not elapsed time. Stops are a
  normal part of riding: never describe them as lost time or a weakness.
- Respond in plain text only. Do not wrap your response in JSON, a code
  block, markdown formatting, or quotation marks. Write it exactly as
  you'd send a text message — plain sentences, nothing else.
"""

# Training-load numbers kept out of casual and commute prompts: if the
# model never sees them, it can't fill a coffee-ride note with jargon.
TRAINING_LOAD_FIELDS = {
    "normalized_power_w", "ftp_w", "intensity_factor", "tss", "hr_drift_pct",
    "best_5s_w", "best_1min_w", "best_5min_w", "best_20min_w",
}


def resolve_ride_type(choice: str | None, metrics: dict) -> tuple[str, str]:
    """Return (style, source): the prompt style to use and whether it came
    from the rider ("rider") or from auto-detection ("auto")."""
    if choice in STYLES:
        return choice, "rider"
    guess = metrics.get("ride_character", {}).get("guess")
    return (guess if guess in STYLES else "neutral"), "auto"


def build_system_prompt(style: str) -> str:
    return STYLES[style] + "\n\n" + SHARED_RULES


def _fmt_stop(stop: dict) -> str:
    where = " at the ride's high point" if stop.get("at_high_point") else ""
    at_km = f", km {stop['distance_km']}" if stop.get("distance_km") is not None else ""
    return f"{stop['duration_min']} min stop{where} (minute {stop['elapsed_min']}{at_km})"


def _fmt_span(d: dict) -> list[str]:
    """Shared fields of a leg or climb summary."""
    parts = []
    if d.get("distance_km") is not None:
        parts.append(f"{d['distance_km']} km")
    if d.get("elevation_gain_m") is not None:
        parts.append(f"+{d['elevation_gain_m']} m / -{d.get('elevation_loss_m', 0)} m")
    if d.get("moving_time_min") is not None:
        parts.append(f"{d['moving_time_min']} min moving")
    if d.get("avg_speed_kmh") is not None:
        parts.append(f"avg {d['avg_speed_kmh']} km/h")
    if d.get("avg_hr") is not None:
        parts.append(f"avg HR {d['avg_hr']} bpm")
    if d.get("avg_power_w") is not None:
        parts.append(f"avg power {d['avg_power_w']} W")
    return parts


def build_user_prompt(metrics: dict, style: str = "neutral", source: str = "auto") -> str:
    lines = []

    # --- What kind of ride this was ---
    if source == "rider":
        lines.append(f"Ride type (chosen by the rider): {RIDE_TYPES.get(style, style)}")
    elif style != "neutral":
        reasons = "; ".join(metrics.get("ride_character", {}).get("reasons", []))
        lines.append(f"Ride type (auto-detected, likely): {RIDE_TYPES.get(style, style)}"
                     + (f" — {reasons}" if reasons else ""))
    else:
        lines.append("Ride type: unknown — describe the ride without assuming its purpose.")

    # Prefer moving time as the headline duration — it's what actually
    # reflects effort. Elapsed time is only mentioned if it differs
    # meaningfully, so the model doesn't confuse "on the bike" time with
    # "recording was running" time.
    moving_min = metrics.get("moving_time_min")
    elapsed_min = metrics.get("elapsed_time_min")
    if moving_min is not None:
        lines.append(f"Moving time: {moving_min} min")
        if elapsed_min is not None and (elapsed_min - moving_min) > 15:
            lines.append(
                f"Elapsed time: {elapsed_min} min (includes "
                f"{round(elapsed_min - moving_min, 1)} min stopped — "
                f"base your analysis on moving time, not elapsed time)"
            )
    elif elapsed_min is not None:
        lines.append(f"Duration: {elapsed_min} min")

    # (field key, label, unit) — only included if the value is present, so
    # GPX rides without power never show "None"; training-load fields are
    # left out of casual/commute prompts entirely.
    hidden = TRAINING_LOAD_FIELDS if style in ("casual", "commute") else set()
    optional_fields = [
        ("distance_km", "Distance", "km"),
        ("avg_speed_kmh", "Average moving speed", "km/h"),
        ("elevation_gain_m", "Elevation gain", "m"),
        ("avg_power_w", "Average power", "W"),
        ("normalized_power_w", "Normalized power", "W"),
        ("ftp_w", "FTP on file", "W"),
        ("intensity_factor", "Intensity Factor", ""),
        ("tss", "TSS", ""),
        ("avg_hr", "Average HR (while moving)", "bpm"),
        ("max_hr", "Max HR", "bpm"),
        ("hr_drift_pct", "HR drift (1st half to 2nd half)", "%"),
        ("best_5s_w", "Best 5s power", "W"),
        ("best_1min_w", "Best 1min power", "W"),
        ("best_5min_w", "Best 5min power", "W"),
        ("best_20min_w", "Best 20min power", "W"),
    ]
    for key, label, unit in optional_fields:
        value = metrics.get(key)
        if value is not None and key not in hidden:
            lines.append(f"{label}: {value}{(' ' + unit) if unit else ''}")

    climb = metrics.get("main_climb")
    if climb:
        parts = [f"+{climb['gain_m']} m"]
        if climb.get("length_km") is not None:
            parts.append(f"over {climb['length_km']} km ({climb['avg_gradient_pct']}% average)")
        parts.append(f"{climb['moving_time_min']} min moving, starting at minute {climb['start_elapsed_min']}")
        if climb.get("avg_hr") is not None:
            parts.append(f"avg HR {climb['avg_hr']} bpm")
        if climb.get("avg_power_w") is not None:
            parts.append(f"avg power {climb['avg_power_w']} W")
        count = metrics.get("climb_count", 1)
        lines.append("Main climb: " + ", ".join(parts)
                     + (f" (one of {count} climbs over 50 m)" if count > 1 else ""))

    # Timeline: legs split at long stops, or equal time segments. This gives
    # positional context — without it, a climb in the middle followed by a
    # descent looks identical, in aggregate stats, to a ride that's uphill
    # the whole way, and a café stop looks like fading.
    legs = metrics.get("legs")
    segments = metrics.get("segments")
    if legs:
        lines.append("\nThe ride in order, split at its longer stops:")
        for leg in legs:
            start, end = leg["elapsed_range_min"]
            lines.append(f"  - Leg {leg['leg']} (minute {start}-{end}): " + ", ".join(_fmt_span(leg)))
            if leg.get("stop_after"):
                lines.append(f"  - Then a {_fmt_stop(leg['stop_after'])}")
    elif segments:
        lines.append("\nRide broken into equal time segments (use this to "
                     "understand the shape of the ride, e.g. where climbing "
                     "or hard efforts occurred — do not assume the whole "
                     "ride matches any single segment):")
        for seg in segments:
            parts = [f"Segment {seg['segment']} ({seg['elapsed_range_min'][0]}-{seg['elapsed_range_min'][1]} min)"]
            if seg.get("elevation_gain_m") is not None:
                parts.append(f"elevation gain {seg['elevation_gain_m']}m")
            if seg.get("avg_power_w") is not None:
                parts.append(f"avg power {seg['avg_power_w']}W")
            if seg.get("avg_hr") is not None:
                parts.append(f"avg HR {seg['avg_hr']}bpm")
            lines.append("  - " + ", ".join(parts))
    if not legs and metrics.get("stops"):
        lines.append("Stops: " + "; ".join(_fmt_stop(s) for s in metrics["stops"]))

    # Tell the model explicitly what's missing and why, so it doesn't
    # comment on the absence of power data as if something went wrong.
    if metrics.get("avg_power_w") is None:
        lines.append(
            "Note: No power meter data available for this ride (likely a "
            "GPS-only GPX file). Base the analysis on HR, speed, distance and "
            "elevation instead — do not mention power or ask for a power meter."
        )

    return "Here is the ride data:\n\n" + "\n".join(lines) + "\n\nWrite the summary now."


def build_messages(metrics: dict, ride_type: str = "auto") -> list[dict]:
    style, source = resolve_ride_type(ride_type, metrics)
    return [
        {"role": "system", "content": build_system_prompt(style)},
        {"role": "user", "content": build_user_prompt(metrics, style, source)},
    ]


class _Deadline:
    """Tracks the remaining time budget for one analyze_ride() call."""

    def __init__(self, seconds: float):
        self._end = time.monotonic() + seconds

    def remaining(self) -> float:
        return self._end - time.monotonic()

    def request_timeout(self) -> float:
        """Timeout for the next HTTP request; raises if the budget is spent."""
        remaining = self.remaining()
        if remaining <= 1:
            raise TimeoutError("Ran out of time waiting for the model APIs.")
        return min(REQUEST_TIMEOUT_S, remaining)

    def sleep(self, seconds: float) -> None:
        """Back off, but never past the deadline."""
        time.sleep(max(0.0, min(seconds, self.remaining() - 1)))


def analyze_ride(metrics: dict, ride_type: str = "auto", groq_models: list = None,
                 openrouter_models: list = None) -> str:
    """ride_type: a key of RIDE_TYPES; "auto" uses the parser's guess."""
    deadline = _Deadline(TOTAL_BUDGET_S)
    messages = build_messages(metrics, ride_type)
    if GROQ_API_KEY:
        try:
            return _call_groq(messages, groq_models, _Deadline(GROQ_BUDGET_S))
        except Exception as e:
            print(f"Groq failed, falling back to OpenRouter: {e}")
    else:
        print("No GROQ_API_KEY set — skipping Groq, using OpenRouter directly.")

    return _call_openrouter(messages, openrouter_models, deadline)

def _call_groq(messages: list[dict], models: list = None, deadline: "_Deadline | None" = None) -> str:
    deadline = deadline or _Deadline(TOTAL_BUDGET_S)
    if models is None:
        models = [
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
            "llama-3.3-70b-versatile",
        ]

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    last_error = None
    for model in models:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 1200,
        }
        if "gpt-oss" in model:
            payload["reasoning_format"] = "hidden"
        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = requests.post(GROQ_URL, headers=headers, data=json.dumps(payload),
                                     timeout=deadline.request_timeout())
            except requests.RequestException as e:
                last_error = f"{model} -> {type(e).__name__}: {e}"
                print(f"Groq error: {last_error}")
                break  # timeout/connection problem: try the next model
            if resp.status_code == 429:
                wait = 2 ** attempt
                print(f"Groq rate limited on {model} (attempt {attempt + 1}/{max_retries}). Waiting {wait}s...")
                deadline.sleep(wait)
                continue
            if not resp.ok:
                last_error = f"{model} -> {resp.status_code}: {resp.text}"
                print(f"Groq error: {last_error}")
                break
            result = resp.json()
            if "choices" not in result or not result["choices"]:
                last_error = f"{model} -> no choices in response: {result}"
                print(f"Groq error: {last_error}")
                break
            print(f"(answered by: groq/{model})")
            content = result["choices"][0]["message"]["content"]
            return _clean_response_text(content)
        else:
            last_error = f"{model} -> still rate-limited after retries"
    raise RuntimeError(f"All Groq models failed. Last error: {last_error}")

def _call_openrouter(messages: list[dict], models: list = None, deadline: "_Deadline | None" = None) -> str:
    deadline = deadline or _Deadline(TOTAL_BUDGET_S)
    if models is None:
        models = [
            "nvidia/nemotron-3.5-lightning:free",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
            "openrouter/free",
        ]
    payload = {
        "models": models,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 1200,
        "reasoning": {"exclude": True},
    }
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    max_retries = 4
    for attempt in range(max_retries):
        resp = requests.post(OPENROUTER_URL, headers=headers, data=json.dumps(payload),
                             timeout=deadline.request_timeout())
        if resp.status_code == 429:
            wait = 2 ** attempt
            print(f"Rate limited (attempt {attempt + 1}/{max_retries}). Waiting {wait}s...")
            deadline.sleep(wait)
            continue
        if not resp.ok:
            print(f"Error {resp.status_code}: {resp.text}")
        resp.raise_for_status()
        result = resp.json()
        if "choices" not in result or not result["choices"]:
            error_info = result.get("error", result)
            print(f"Unexpected response with no choices: {error_info}")
            raise RuntimeError(f"No usable response from any model in the fallback list: {error_info}")
        used_model = result.get("model", "unknown")
        print(f"(answered by: {used_model})")
        content = result["choices"][0]["message"]["content"]
        return _clean_response_text(content)
    raise RuntimeError("Still rate-limited after retries. Try again shortly, or switch models.")

def _clean_response_text(content: str) -> str:
    text = content.strip()
    if text.startswith("{") and text.endswith("}"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                for key in ("feedback", "summary", "response", "text", "message"):
                    if key in parsed and isinstance(parsed[key], str):
                        text = parsed[key]
                        break
                else:
                    string_values = [v for v in parsed.values() if isinstance(v, str)]
                    if string_values:
                        text = string_values[0]
        except json.JSONDecodeError:
            pass
    text = text.replace("\\n\\n", "\n\n").replace("\\n", "\n")
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    return text.strip()

if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 2:
        from src.ride_parser import load_ride, compute_metrics
        file_path = sys.argv[1]
        ftp = int(sys.argv[2]) if len(sys.argv) >= 3 else None
        ride_type = sys.argv[3] if len(sys.argv) >= 4 else "auto"
        records = load_ride(file_path)
        metrics = compute_metrics(records, ftp=ftp)
        for warning in metrics.pop("warnings", []):
            print(f"Note: {warning}")
        print(analyze_ride(metrics, ride_type))
        sys.exit(0)
    sample_metrics = {
        "duration_min": 92,
        "ride_type": "endurance",
        "avg_power_w": 187,
        "normalized_power_w": 204,
        "ftp_w": 250,
        "intensity_factor": 0.82,
        "tss": 103,
        "avg_hr": 148,
        "max_hr": 171,
        "hr_drift_pct": 6.2,
        "best_5s_w": 890,
        "best_1min_w": 410,
        "best_5min_w": 295,
        "best_20min_w": 232,
        "elevation_gain_m": 620,
    }
    print(analyze_ride(sample_metrics))
