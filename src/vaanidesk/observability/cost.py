"""Per-call cost model (STT minutes + LLM tokens + TTS characters + telephony minutes)."""

from __future__ import annotations

from dataclasses import dataclass

from vaanidesk.config import CostCfg


@dataclass
class CallCost:
    stt_usd: float
    llm_usd: float
    tts_usd: float
    telephony_usd: float
    usd_to_inr: float

    @property
    def total_usd(self) -> float:
        return self.stt_usd + self.llm_usd + self.tts_usd + self.telephony_usd

    @property
    def total_inr(self) -> float:
        return self.total_usd * self.usd_to_inr

    def as_dict(self, duration_s: float) -> dict:
        mins = max(duration_s / 60.0, 1e-9)
        return {
            "stt_usd": round(self.stt_usd, 5), "llm_usd": round(self.llm_usd, 5),
            "tts_usd": round(self.tts_usd, 5), "telephony_usd": round(self.telephony_usd, 5),
            "total_usd": round(self.total_usd, 4), "total_inr": round(self.total_inr, 2),
            "inr_per_min": round(self.total_inr / mins, 2),
        }


def estimate_cost(cfg: CostCfg, *, stt_seconds: float, prompt_tokens: int, completion_tokens: int,
                  tts_chars: int, call_seconds: float) -> CallCost:
    return CallCost(
        stt_usd=stt_seconds / 60.0 * cfg.stt_per_min,
        llm_usd=prompt_tokens / 1e6 * cfg.llm_input_per_1m + completion_tokens / 1e6 * cfg.llm_output_per_1m,
        tts_usd=tts_chars / 1000.0 * cfg.tts_per_1k_chars,
        telephony_usd=call_seconds / 60.0 * cfg.telephony_per_min,
        usd_to_inr=cfg.usd_to_inr,
    )
