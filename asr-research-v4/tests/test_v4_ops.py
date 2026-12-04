"""Unit tests for Qwen3-ASR v4 CPU signal processing, safeguards, and module integrity."""
from __future__ import annotations

import py_compile
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adaptive_asr_v4 import (
    AdaptiveASRv4Config,
    build_speed_views,
    guard_redecode,
    preprocess_hp_rms,
    resample_speed,
)
from src.audio_ops import extract_acoustic_features, resample_slow, wsola_time_stretch


def test_resample_speed_ratios_and_peak_guard():
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    wav = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)

    # 0.92x slow-down (up=25, down=23) -> ~8.7% longer
    slow = resample_speed(wav, 25, 23)
    assert slow.dtype == np.float32 and slow.flags["C_CONTIGUOUS"]
    expected_len = int(round(len(wav) * 25 / 23))
    assert abs(len(slow) - expected_len) <= 2

    # 1.067x speed-up (up=15, down=16) -> 6.25% shorter
    fast = resample_speed(wav, 15, 16)
    assert abs(len(fast) - int(round(len(wav) * 15 / 16))) <= 2

    # Identity & empty
    same = resample_speed(wav, 1, 1)
    assert np.array_equal(same, wav)
    empty = resample_speed(np.array([], dtype=np.float32), 25, 23)
    assert empty.size == 0

    # Peak clipping guard
    loud = np.ones(1600, dtype=np.float32) * 1.5
    guarded = resample_speed(loud, 25, 23)
    assert float(np.max(np.abs(guarded))) <= 0.9901

    # Consistency with src.audio_ops.resample_slow
    assert np.allclose(slow, resample_slow(wav, 25, 23), atol=1e-6)


def test_preprocess_hp_rms():
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Mix strong 30Hz rumble + weak 1kHz speech tone + DC offset
    rumble = 0.20 * np.sin(2 * np.pi * 30.0 * t)
    tone = 0.01 * np.sin(2 * np.pi * 1000.0 * t)
    wav = (0.05 + rumble + tone).astype(np.float32)

    out = preprocess_hp_rms(wav, sr=sr, hp_hz=80.0, target_dbfs=-20.0)
    assert out.dtype == np.float32 and out.flags["C_CONTIGUOUS"]
    assert len(out) == len(wav)
    # DC removed
    assert abs(float(np.mean(out))) < 1e-3
    # Target RMS around -20 dBFS (= 0.10) unless peak-limited
    rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
    assert 0.08 <= rms <= 0.11, f"Unexpected RMS: {rms}"
    assert float(np.max(np.abs(out))) <= 0.9801

    # Short clip (<0.1s) should not crash
    short = np.zeros(400, dtype=np.float32)
    assert preprocess_hp_rms(short).shape == (400,)

    # Verify spectral attenuation: 1kHz energy >> 30Hz energy after HP
    fft = np.abs(np.fft.rfft(out))
    freqs = np.fft.rfftfreq(len(out), 1.0 / sr)
    e_30 = float(fft[np.argmin(np.abs(freqs - 30.0))])
    e_1k = float(fft[np.argmin(np.abs(freqs - 1000.0))])
    assert e_1k > e_30 * 2.0, f"High-pass did not attenuate 30Hz rumble enough: e_1k={e_1k}, e_30={e_30}"


def test_guard_redecode():
    # Normal minor correction accepted
    txt, fb = guard_redecode("公司本次承销金额为十亿元", "公司本次陈销金额为十亿元", hit_max_tokens=False)
    assert not fb and txt == "公司本次承销金额为十亿元"

    # Premature-EOS truncation caught (real Wave 1D failure case: 103 -> 26 chars)
    base_103 = "甲" * 103
    trunc_26 = "甲" * 26
    txt, fb = guard_redecode(trunc_26, base_103, hit_max_tokens=False)
    assert fb and txt == base_103

    # Repetition explosion caught
    loop_180 = "甲" * 180
    txt, fb = guard_redecode(loop_180, base_103, hit_max_tokens=False)
    assert fb and txt == base_103

    # hit_max_tokens caught even if length ratio looks OK
    txt, fb = guard_redecode("甲" * 100, base_103, hit_max_tokens=True)
    assert fb and txt == base_103

    # Empty output caught
    txt, fb = guard_redecode("", base_103, hit_max_tokens=False)
    assert fb and txt == base_103


def test_build_speed_views_modes():
    wav = np.random.default_rng(42).normal(0, 0.05, size=32000).astype(np.float32)
    for mode, expected_k in (
        ("g1", 1),
        ("fast", 1),
        ("balanced", 2),
        ("max_accuracy", 2),
        ("conversational", 2),
        ("rms_universal", 2),
    ):
        cfg = AdaptiveASRv4Config(mode=mode)
        views = build_speed_views(wav, cfg)
        assert len(views) == expected_k, f"Mode {mode}: expected {expected_k}, got {len(views)}"
        for v in views:
            assert v.dtype == np.float32 and v.size > 0


def test_audio_ops_helpers():
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    # 4.5 Hz syllable-envelope modulated carrier
    env = 0.5 * (1.0 + np.sin(2 * np.pi * 4.5 * t))
    sig = (0.1 * env * np.sin(2 * np.pi * 500.0 * t)).astype(np.float32)
    feats = extract_acoustic_features(sig, sr=sr)
    assert 2.5 <= feats["syllable_rate_total_hz"] <= 6.5, f"Unexpected speech rate: {feats}"
    assert feats["duration_s"] == 3.0

    stretched = wsola_time_stretch(sig, rate=0.92, sr=sr)
    assert abs(len(stretched) - int(round(len(sig) / 0.92))) <= 10
    assert stretched.dtype == np.float32


def test_all_python_files_compile():
    py_files = [p for p in ROOT.rglob("*.py") if ".venv" not in p.parts and "jobs" not in p.parts]
    assert len(py_files) >= 10
    for p in py_files:
        py_compile.compile(str(p), doraise=True)


if __name__ == "__main__":
    tests = [
        test_resample_speed_ratios_and_peak_guard,
        test_preprocess_hp_rms,
        test_guard_redecode,
        test_build_speed_views_modes,
        test_audio_ops_helpers,
        test_all_python_files_compile,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(tests)} UNIT TESTS PASSED.")
