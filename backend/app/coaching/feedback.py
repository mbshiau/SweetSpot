"""Coaching feedback: Claude explains the validated facts; the server checks every claim it makes.

The model gets only the output of `build_facts`. Its reply has to fit a JSON schema, may only cite measurements
that exist, and may only quote numbers that appear in the facts. Timestamps are never written by the model: the
server attaches them from the measurements each observation cites.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable

from app.coaching.facts import allowed_numbers, build_facts

log = logging.getLogger(__name__)

MAX_OBSERVATIONS = 4

SYSTEM_PROMPT = """You are a tennis coach writing feedback for a recreational player about their serve. The \
feedback appears in SweetSpot, an app that measured the serve from a single phone video with 2D pose estimation.

You receive the measurements as JSON facts. They are the only thing you know about this player's serve: you have \
not seen the video. Work strictly from them:

- Only discuss measurements whose usable_for_coaching is true. A measurement with a limitation must be described \
within that limitation: if it says the research range does not apply, do not compare it with a range or call it \
too high or too low; talk about consistency between the player's own serves instead.
- Compare with a reference range only when the measurement has a reference object, and say the range comes from \
studies of competitive players, so it is a guide rather than a rule.
- Quote only numbers that appear in the facts (values, medians, ranges, differences, serve numbers). Never \
estimate or compute new numbers. Do not write timestamps; the app attaches them.
- Two-dimensional measurements from one camera are estimates. Say "appears" or "about" for anything that is not \
clear-cut, and set certainty to "tentative" when the evidence is a single serve, low confidence, or affected by \
a limitation.
- Do not diagnose problems the facts do not show. Silence about a part of the serve is better than a guess.

Write at most four observations, ordered by how much they would help this player, and mix in what the player \
already does well. Each one needs a specific suggestion; add a short drill when one fits naturally, otherwise \
leave drill empty. When an important part of the serve cannot be judged from this camera view, add one \
observation of type "recording" explaining how to film the next session so it can be measured. Keep the \
language plain and encouraging, address the player as "you", and keep each field to one or two sentences.

In metric_keys list the measurements each observation is based on (empty for a pure recording tip). In \
serve_numbers list the serves that best show the point: the stand-out serves for a consistency point, or one or \
two typical serves otherwise. In limitations, list in plain words what this analysis cannot tell the player."""


def _schema(metric_keys: list[str], serve_numbers: list[int]) -> dict:
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "Two sentences: the overall picture of this serve."},
            "observations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {"type": "string", "enum": ["strength", "improvement", "consistency", "recording"]},
                        "title": {"type": "string"},
                        "observation": {"type": "string"},
                        "why_it_matters": {"type": "string"},
                        "suggestion": {"type": "string"},
                        "drill": {"type": "string"},
                        "certainty": {"type": "string", "enum": ["measured", "tentative"]},
                        "metric_keys": {"type": "array", "items": {"type": "string", "enum": metric_keys}},
                        "serve_numbers": {"type": "array", "items": {"type": "integer", "enum": serve_numbers}},
                    },
                    "required": ["type", "title", "observation", "why_it_matters", "suggestion", "drill",
                                 "certainty", "metric_keys", "serve_numbers"],
                    "additionalProperties": False,
                },
            },
            "limitations": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["summary", "observations", "limitations"],
        "additionalProperties": False,
    }


class FeedbackError(Exception):
    """A failure with a message that can be shown to the player."""


# (system, user message, schema) -> the model's JSON reply as text, plus the model id that answered.
Generator = Callable[[str, str, dict], tuple[str, str]]


def claude_generator(model: str, api_key: str | None = None) -> Generator:
    import anthropic

    def generate(system: str, user: str, schema: dict) -> tuple[str, str]:
        try:
            # With no key the SDK uses ANTHROPIC_API_KEY or an `ant auth login` profile.
            client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
            response = client.beta.messages.create(
                model=model,
                max_tokens=16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                thinking={"type": "adaptive"},
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
                # If a safety classifier declines this (benign) request, retry it on Anthropic's recommended model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as exc:
            raise FeedbackError(
                "SweetSpot could not sign in to the Claude API. Set ANTHROPIC_API_KEY in backend/.env (or run "
                "`ant auth login`) and restart the backend."
            ) from exc
        except anthropic.RateLimitError as exc:
            raise FeedbackError("The Claude API is busy right now. Try again in a minute.") from exc
        except anthropic.APIConnectionError as exc:
            raise FeedbackError("Could not reach the Claude API. Check the internet connection.") from exc
        except anthropic.APIStatusError as exc:
            log.warning("Claude API error %s: %s", exc.status_code, exc.message)
            raise FeedbackError(f"The Claude API returned an error ({exc.status_code}). Try again later.") from exc
        except TypeError as exc:
            # The SDK raises this before sending anything when it finds no credentials at all.
            if "authentication" not in str(exc):
                raise
            raise FeedbackError(
                "No Claude API credentials are set up. Set ANTHROPIC_API_KEY in backend/.env (or run "
                "`ant auth login`) and restart the backend."
            ) from exc

        if response.stop_reason != "end_turn":
            log.warning("Feedback generation stopped with %s", response.stop_reason)
            raise FeedbackError("The feedback could not be generated this time. Try again.")
        text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
        return text, response.model

    return generate


# A number followed by a measurement unit: 23°, 1.07 s, 1.2×, 15 degrees, 0.3 seconds.
_QUANTITY = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(°|degrees?\b|deg\b|seconds?\b|secs?\b|s\b|×|x\b|%)")


def _unsupported_numbers(text: str, allowed: list[float]) -> list[str]:
    bad = []
    for match in _QUANTITY.finditer(text):
        value = float(match.group(1))
        tolerance = 0.6 if match.group(2) in ("°", "degree", "degrees", "deg") or "." not in match.group(1) else 0.015
        if not any(abs(value - a) <= tolerance for a in allowed):
            bad.append(match.group(0))
    return bad


def _evidence(result: dict, keys: list[str], serve_numbers: list[int]) -> list[dict]:
    serves = {s["number"]: s for s in result.get("serves") or []}
    chosen = [n for n in serve_numbers if n in serves] or list(serves)[:1]
    evidence = []
    for key in keys:
        for number in chosen:
            m = next((m for m in serves[number]["metrics"] if m["key"] == key), None)
            if m:
                evidence.append({"serve": number, "metric_key": key, "label": m["label"], "value": m["value"],
                                 "unit": m["unit"], "time": m["time"], "confidence": m["confidence"]["level"]})
    return evidence


def generate_feedback(result: dict, generator: Generator) -> dict:
    """Ask the model for coaching and keep only what checks out against the facts."""
    facts = build_facts(result)
    if not result.get("serves"):
        raise FeedbackError("There are no measured serves to give feedback on.")

    metric_keys = [m["key"] for m in facts["metrics"]]
    serve_numbers = [s["number"] for s in result["serves"]]
    usable = {m["key"] for m in facts["metrics"] if m["usable_for_coaching"]}
    allowed = allowed_numbers(facts)

    user = "Here are the facts for this serve analysis:\n\n" + json.dumps(facts, indent=1)
    text, model = generator(SYSTEM_PROMPT, user, _schema(metric_keys, serve_numbers))
    try:
        reply = json.loads(text)
    except json.JSONDecodeError as exc:
        raise FeedbackError("The feedback could not be generated this time. Try again.") from exc

    observations, rejected = [], []
    for item in reply.get("observations", [])[:MAX_OBSERVATIONS + 2]:
        keys = [k for k in dict.fromkeys(item.get("metric_keys", [])) if k in metric_keys]
        problem = None
        if any(k not in usable for k in keys):
            problem = "cites a measurement that cannot be used from this recording"
        elif item.get("type") != "recording" and not keys:
            problem = "cites no measurement"
        else:
            numbers = _unsupported_numbers(" ".join([item["observation"], item["why_it_matters"]]), allowed)
            if numbers:
                problem = f"quotes numbers that are not in the analysis: {', '.join(numbers)}"
        if problem:
            rejected.append({"title": item.get("title"), "reason": problem})
            continue
        observations.append({
            **{k: item[k] for k in ("type", "title", "observation", "why_it_matters", "suggestion", "drill",
                                    "certainty")},
            "evidence": _evidence(result, keys, item.get("serve_numbers", [])),
        })
    observations = observations[:MAX_OBSERVATIONS]
    if rejected:
        log.info("Dropped %d feedback observations: %s", len(rejected), rejected)
    if not observations:
        raise FeedbackError("The feedback did not pass SweetSpot's accuracy checks. Try generating it again.")

    summary = reply.get("summary", "")
    if _unsupported_numbers(summary, allowed):
        summary = ""
    return {
        "summary": summary,
        "observations": observations,
        "limitations": reply.get("limitations", []),
        "model": model,
        "facts_version": facts["facts_version"],
        "dropped": len(rejected),
    }
