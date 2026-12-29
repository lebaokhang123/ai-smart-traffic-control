"""Mock adapter demonstrating safe translation from AI Engine v1.0 JSON to Backend /api/ai/count.

Design guarantees:
- Does NOT modify AI Engine v1.0 schema.
- Maps A/B directions strictly via explicit config.
- NEVER converts null, unavailable, invalid, or stale observations into 0.
- NEVER silently clamps counts > max_cars (40) down to 40.
- Pure function: never calls network or ESP8266.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


VALID_DIRECTIONS = ("north", "east", "south", "west")


@dataclass(frozen=True)
class AdapterConfig:
    intersection_id: str
    direction_a: str
    direction_b: str
    max_cars: int = 40
    max_staleness_seconds: float = 3.0
    allow_uncalibrated: bool = False

    def validate(self) -> None:
        if self.direction_a not in VALID_DIRECTIONS or self.direction_b not in VALID_DIRECTIONS:
            raise ValueError("Directions must be one of north/east/south/west.")
        if self.direction_a == self.direction_b:
            raise ValueError("direction_a and direction_b must be distinct.")
        if self.max_cars <= 0:
            raise ValueError("max_cars must be positive.")


def parse_rfc3339_utc(ts: str) -> datetime:
    if not isinstance(ts, str) or not ts.endswith("Z"):
        raise ValueError(f"observed_at must be UTC RFC 3339 ending with 'Z': {ts!r}")
    return datetime.fromisoformat(ts[:-1] + "+00:00").astimezone(timezone.utc)


def adapt_observation_for_backend(
    obs: dict[str, Any],
    cfg: AdapterConfig,
    now_utc: datetime,
) -> dict[str, Any]:
    """Translate an AI Engine v1.0 observation into either a forwardable payload or an explicit skip/error result."""
    cfg.validate()

    if not isinstance(obs, dict) or "directions" not in obs or "observed_at" not in obs:
        return {"forward": False, "reason": "INVALID_OBSERVATION_SCHEMA"}

    if obs.get("intersection_id") != cfg.intersection_id:
        return {"forward": False, "reason": "INTERSECTION_MISMATCH"}

    try:
        observed_at = parse_rfc3339_utc(obs["observed_at"])
    except ValueError as exc:
        return {"forward": False, "reason": "INVALID_TIMESTAMP", "detail": str(exc)}

    age_s = (now_utc.astimezone(timezone.utc) - observed_at).total_seconds()
    if age_s > cfg.max_staleness_seconds:
        return {"forward": False, "reason": "STALE_OBSERVATION", "age_seconds": round(age_s, 3)}
    if age_s < -cfg.max_staleness_seconds:
        return {"forward": False, "reason": "FUTURE_TIMESTAMP", "age_seconds": round(age_s, 3)}

    directions = obs.get("directions")
    if not isinstance(directions, dict):
        return {"forward": False, "reason": "INVALID_DIRECTIONS"}

    counts: dict[str, int] = {}
    for key, dir_name in (("a", cfg.direction_a), ("b", cfg.direction_b)):
        entry = directions.get(dir_name)
        if not isinstance(entry, dict):
            return {"forward": False, "reason": "MISSING_DIRECTION", "direction": dir_name}

        status = entry.get("status")
        count = entry.get("count")

        if status == "unavailable" or count is None:
            return {"forward": False, "reason": "MISSING_OBSERVATION", "direction": dir_name, "status": status}
        if status == "uncalibrated" and not cfg.allow_uncalibrated:
            return {"forward": False, "reason": "UNCALIBRATED_DIRECTION", "direction": dir_name}
        if status not in ("ok", "uncalibrated"):
            return {"forward": False, "reason": "UNKNOWN_STATUS", "direction": dir_name, "status": status}
        if type(count) is not int or count < 0:
            return {"forward": False, "reason": "INVALID_COUNT", "direction": dir_name, "count": count}
        if count > cfg.max_cars:
            return {
                "forward": False,
                "reason": "COUNT_OVER_BACKEND_LIMIT",
                "direction": dir_name,
                "count": count,
                "max_cars": cfg.max_cars,
            }
        counts[key] = count

    return {
        "forward": True,
        "endpoint": "/api/ai/count",
        "payload": {"a": counts["a"], "b": counts["b"]},
        "meta": {
            "source_schema_version": obs.get("schema_version"),
            "direction_mapping": {"a": cfg.direction_a, "b": cfg.direction_b},
            "age_seconds": round(age_s, 3),
        },
    }
