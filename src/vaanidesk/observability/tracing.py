"""Call traces: one JSON document per call (transcript, latency per turn, tools, cost).

Written to runs/calls/<call_id>.json. `scripts/latency_report.py` aggregates these
into the p50/p95 table and chart used in the README. Phone numbers are masked.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from vaanidesk.utils.logging import mask_pii

log = logging.getLogger(__name__)


def write_call_trace(runs_dir: str | Path, call_id: str, trace: dict) -> Path:
    out_dir = Path(runs_dir) / "calls"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(c for c in call_id if c.isalnum() or c in "-_") or "call"
    path = out_dir / f"{safe_id}.json"
    text = mask_pii(json.dumps(trace, ensure_ascii=False, indent=2, default=str))
    path.write_text(text, encoding="utf-8")
    log.info("call trace written: %s", path)
    return path
