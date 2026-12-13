import numpy as np

from vaanidesk.transport.audio_codec import (
    float_to_pcm16,
    pcm16_to_float,
    pcm16_to_ulaw,
    resample,
    rms_dbfs,
    ulaw_duration_ms,
    ulaw_to_pcm16,
)


def test_ulaw_roundtrip_error_is_small():
    t = np.arange(8000) / 8000
    x = 0.5 * np.sin(2 * np.pi * 440 * t)
    pcm = float_to_pcm16(x)
    back = pcm16_to_float(ulaw_to_pcm16(pcm16_to_ulaw(pcm)))
    # mu-law is ~8-bit log-companded: relative error a few percent
    assert np.max(np.abs(back - pcm16_to_float(pcm))) < 0.02


def test_ulaw_silence_and_known_values():
    assert pcm16_to_ulaw(b"\x00\x00") == b"\xff"  # G.711: zero encodes to 0xFF
    assert ulaw_to_pcm16(b"\xff") == b"\x00\x00"
    assert len(pcm16_to_ulaw(b"\x00\x00" * 160)) == 160


def test_ulaw_full_decode_table_is_monotonic_per_sign():
    codes = bytes(range(128, 256))  # positive half (after inversion)
    vals = np.frombuffer(ulaw_to_pcm16(codes), dtype="<i2")
    assert np.all(np.diff(vals.astype(int)) <= 0)


def test_resample_length_and_levels():
    x = np.ones(8000, dtype=np.float32) * 0.3
    y = resample(x, 8000, 16000)
    assert len(y) == 16000 and np.allclose(y, 0.3)


def test_rms_and_duration():
    assert rms_dbfs(b"\x00\x00" * 160) < -100
    loud = float_to_pcm16(np.ones(160) * 0.5)
    assert -7 < rms_dbfs(loud) < -5
    assert ulaw_duration_ms(8000) == 1000
