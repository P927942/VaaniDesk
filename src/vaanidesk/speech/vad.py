"""Voice activity detection.

Two layers:
  * a frame scorer (energy with adaptive noise floor, or Silero neural VAD) that says
    "is this 20 ms frame speech?"
  * a hysteresis state machine that turns noisy per-frame decisions into clean
    SPEECH_START / SPEECH_END events.

Local VAD is what makes barge-in fast: it reacts in ~120 ms, long before the STT
provider returns any transcript.
"""

from __future__ import annotations

import numpy as np

from vaanidesk.config import VADCfg
from vaanidesk.pipeline.events import VADEvent, VADKind
from vaanidesk.transport.audio_codec import pcm16_to_float, rms_dbfs


class VADStateMachine:
    def __init__(self, start_ms: int, stop_ms: int):
        self.start_ms = start_ms
        self.stop_ms = stop_ms
        self.speaking = False
        self._run_ms = 0.0  # length of the current run that contradicts the state

    def update(self, is_speech: bool, frame_ms: float, ts: float) -> VADEvent | None:
        if is_speech != self.speaking:
            self._run_ms += frame_ms
        else:
            self._run_ms = 0.0

        if not self.speaking and self._run_ms >= self.start_ms:
            self.speaking = True
            onset = ts - self._run_ms
            self._run_ms = 0.0
            return VADEvent(kind=VADKind.SPEECH_START, ts=onset)
        if self.speaking and self._run_ms >= self.stop_ms:
            self.speaking = False
            # Report when the silence actually began - this is the true end of speech,
            # which is the honest start point for voice-to-voice latency.
            end = ts - self._run_ms
            self._run_ms = 0.0
            return VADEvent(kind=VADKind.SPEECH_END, ts=end)
        return None


class EnergyScorer:
    """RMS energy against max(fixed threshold, adaptive noise floor + margin)."""

    def __init__(self, threshold_db: float, margin_db: float = 12.0):
        self.threshold_db = threshold_db
        self.margin_db = margin_db
        self.noise_floor_db = -60.0

    def is_speech(self, pcm16: bytes, sample_rate: int) -> bool:
        level = rms_dbfs(pcm16)
        speech = level > max(self.threshold_db, self.noise_floor_db + self.margin_db)
        if not speech:  # track background noise slowly
            self.noise_floor_db = 0.95 * self.noise_floor_db + 0.05 * level
        return speech


class SileroScorer:
    """Silero VAD v5 (needs `pip install -e .[vad]`). Expects 256-sample chunks at 8 kHz."""

    def __init__(self, threshold: float):
        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        self.model = load_silero_vad()
        self.threshold = threshold
        self._buf = np.zeros(0, dtype=np.float32)
        self._last = False

    def is_speech(self, pcm16: bytes, sample_rate: int) -> bool:
        chunk = 512 if sample_rate == 16000 else 256
        self._buf = np.concatenate([self._buf, pcm16_to_float(pcm16)])
        probs = []
        while len(self._buf) >= chunk:
            piece, self._buf = self._buf[:chunk], self._buf[chunk:]
            with self._torch.no_grad():
                probs.append(float(self.model(self._torch.from_numpy(piece), sample_rate).item()))
        if probs:
            self._last = max(probs) >= self.threshold
        return self._last


class VoiceActivityDetector:
    def __init__(self, cfg: VADCfg, sample_rate: int = 8000):
        self.sample_rate = sample_rate
        self.scorer = SileroScorer(cfg.silero_threshold) if cfg.backend == "silero" else EnergyScorer(
            cfg.energy_threshold_db
        )
        self.state = VADStateMachine(cfg.start_ms, cfg.stop_ms)

    @property
    def speaking(self) -> bool:
        return self.state.speaking

    def process(self, pcm16: bytes, ts: float) -> VADEvent | None:
        frame_ms = (len(pcm16) / 2) * 1000.0 / self.sample_rate
        return self.state.update(self.scorer.is_speech(pcm16, self.sample_rate), frame_ms, ts)
