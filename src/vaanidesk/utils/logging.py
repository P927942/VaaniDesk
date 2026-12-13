"""Structured JSON logging with PII masking."""

from __future__ import annotations

import json
import logging
import re
import sys

_PHONE_RE = re.compile(r"(?<![\d.])(\+?\d[\d\s-]{8,}\d)(?![\d.])")  # 10+ digit runs


def mask_pii(text: str) -> str:
    """Mask phone-number-like sequences, keeping the last 3 digits for debugging."""

    def _mask(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(1))
        return "*" * max(len(digits) - 3, 0) + digits[-3:]

    return _PHONE_RE.sub(_mask, text)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": mask_pii(record.getMessage()),
        }
        for key in ("call_id", "turn", "event"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "websockets", "openai", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
