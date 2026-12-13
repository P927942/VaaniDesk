"""G.711 mu-law <-> PCM16 codec and resampling, in pure numpy.

`audioop` was removed in Python 3.13, so we implement the ITU-T G.711 mu-law
transform directly (vectorised, table-based decode).
"""

from __future__ import annotations

import numpy as np

_BIAS = 0x84
_CLIP = 32635


def _build_decode_table() -> np.ndarray:
    table = np.zeros(256, dtype=np.int16)
    for i in range(256):
        u = ~i & 0xFF
        sign = u & 0x80
        exponent = (u >> 4) & 0x07
        mantissa = u & 0x0F
        sample = ((mantissa << 3) + _BIAS) << exponent
        sample -= _BIAS
        table[i] = -sample if sign else sample
    return table


_DECODE = _build_decode_table()


def ulaw_to_pcm16(data: bytes) -> bytes:
    """mu-law bytes -> little-endian int16 PCM bytes."""
    if not data:
        return b""
    return _DECODE[np.frombuffer(data, dtype=np.uint8)].astype("<i2").tobytes()


def pcm16_to_ulaw(data: bytes) -> bytes:
    """Little-endian int16 PCM bytes -> mu-law bytes."""
    if not data:
        return b""
    s = np.frombuffer(data, dtype="<i2").astype(np.int32)
    sign = np.where(s < 0, 0x80, 0)
    mag = np.minimum(np.abs(s), _CLIP) + _BIAS
    # exponent = position of highest set bit above bit 7, clamped to 0..7
    exponent = np.clip(np.floor(np.log2(mag)).astype(np.int32) - 7, 0, 7)
    mantissa = (mag >> (exponent + 3)) & 0x0F
    u = ~(sign | (exponent << 4) | mantissa) & 0xFF
    return u.astype(np.uint8).tobytes()


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def resample(x: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resampler (adequate for telephony-band speech)."""
    if src_rate == dst_rate or len(x) == 0:
        return x.astype(np.float32, copy=False)
    n_out = int(round(len(x) * dst_rate / src_rate))
    src_t = np.arange(len(x)) / src_rate
    dst_t = np.arange(n_out) / dst_rate
    return np.interp(dst_t, src_t, x).astype(np.float32)


def rms_dbfs(pcm: bytes) -> float:
    """Root-mean-square level of a PCM16 frame in dBFS."""
    x = pcm16_to_float(pcm)
    if len(x) == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(x * x)))
    return 20.0 * np.log10(max(rms, 1e-6))


def ulaw_duration_ms(num_bytes: int, sample_rate: int = 8000) -> float:
    """mu-law is 1 byte per sample."""
    return num_bytes * 1000.0 / sample_rate
