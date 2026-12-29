from __future__ import annotations

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mock_backend_adapter import AdapterConfig, adapt_observation_for_backend


def make_obs(
    north_count: int | None = 8,
    east_count: int | None = 0,
    north_status: str = "ok",
    east_status: str = "ok",
    observed_at: str = "2026-12-29T08:00:00Z",
) -> dict:
    return {
        "schema_version": "1.0",
        "intersection_id": "INT_01",
        "camera_id": "CAM_01",
        "stream_id": "demo_01",
        "frame_id": 1,
        "observed_at": observed_at,
        "model_version": "mock-v1",
        "roi_version": "demo-r1",
        "processing_ms": 120,
        "directions": {
            "north": {"status": north_status, "count": north_count, "capacity": 10, "density_ratio": 0.8, "density": "high"},
            "east": {"status": east_status, "count": east_count, "capacity": 8, "density_ratio": 0.0, "density": "low"},
            "south": {"status": "unavailable", "count": None, "capacity": None, "density_ratio": None, "density": None},
            "west": {"status": "unavailable", "count": None, "capacity": None, "density_ratio": None, "density": None},
        },
    }


class TestBackendAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = AdapterConfig(intersection_id="INT_01", direction_a="north", direction_b="east", max_cars=40)
        self.now = datetime(2026, 12, 29, 8, 0, 1, tzinfo=timezone.utc)

    def test_valid_zero_is_distinct_and_forwarded(self) -> None:
        res = adapt_observation_for_backend(make_obs(north_count=8, east_count=0), self.cfg, self.now)
        self.assertTrue(res["forward"])
        self.assertEqual(res["payload"], {"a": 8, "b": 0})

    def test_unavailable_is_never_turned_into_zero(self) -> None:
        cfg = AdapterConfig(intersection_id="INT_01", direction_a="north", direction_b="south")
        res = adapt_observation_for_backend(make_obs(), cfg, self.now)
        self.assertFalse(res["forward"])
        self.assertEqual(res["reason"], "MISSING_OBSERVATION")

    def test_null_count_is_rejected(self) -> None:
        res = adapt_observation_for_backend(make_obs(north_count=None, north_status="ok"), self.cfg, self.now)
        self.assertFalse(res["forward"])
        self.assertEqual(res["reason"], "MISSING_OBSERVATION")

    def test_stale_observation_is_rejected(self) -> None:
        late_now = datetime(2026, 12, 29, 8, 0, 5, tzinfo=timezone.utc)
        res = adapt_observation_for_backend(make_obs(), self.cfg, late_now)
        self.assertFalse(res["forward"])
        self.assertEqual(res["reason"], "STALE_OBSERVATION")

    def test_over_max_cars_is_not_clamped(self) -> None:
        res = adapt_observation_for_backend(make_obs(north_count=45, east_count=2), self.cfg, self.now)
        self.assertFalse(res["forward"])
        self.assertEqual(res["reason"], "COUNT_OVER_BACKEND_LIMIT")
        self.assertEqual(res["count"], 45)
        self.assertEqual(res["max_cars"], 40)

    def test_uncalibrated_blocked_by_default(self) -> None:
        res = adapt_observation_for_backend(make_obs(north_count=5, north_status="uncalibrated"), self.cfg, self.now)
        self.assertFalse(res["forward"])
        self.assertEqual(res["reason"], "UNCALIBRATED_DIRECTION")

    def test_uncalibrated_allowed_when_configured(self) -> None:
        cfg = AdapterConfig(intersection_id="INT_01", direction_a="north", direction_b="east", allow_uncalibrated=True)
        res = adapt_observation_for_backend(make_obs(north_count=5, north_status="uncalibrated"), cfg, self.now)
        self.assertTrue(res["forward"])
        self.assertEqual(res["payload"], {"a": 5, "b": 0})


if __name__ == "__main__":
    unittest.main()
