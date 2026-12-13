"""Prometheus metrics, exposed at GET /metrics (scrape with Prometheus, chart in Grafana)."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

_LAT_BUCKETS = (100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1250, 1500, 2000, 3000, 5000)

CALLS_TOTAL = Counter("vaani_calls_total", "Calls handled", ["outcome"])
ACTIVE_CALLS = Gauge("vaani_active_calls", "Calls in progress")
VOICE_TO_VOICE_MS = Histogram("vaani_voice_to_voice_ms", "User speech end -> first reply audio", buckets=_LAT_BUCKETS)
STAGE_MS = Histogram("vaani_stage_ms", "Latency per pipeline stage", ["stage"], buckets=_LAT_BUCKETS)
INTERRUPTIONS = Counter("vaani_interruptions_total", "Caller barge-ins", ["reason"])
BACKCHANNELS_IGNORED = Counter("vaani_backchannels_ignored_total", "Talk-over that was NOT treated as interruption")
TOOL_CALLS = Counter("vaani_tool_calls_total", "Tool invocations", ["tool", "ok"])
CALL_COST_INR = Histogram("vaani_call_cost_inr", "Cost per call (INR)", buckets=(0.5, 1, 2, 3, 5, 8, 12, 20, 40))
ERRORS = Counter("vaani_errors_total", "Pipeline errors", ["component"])
