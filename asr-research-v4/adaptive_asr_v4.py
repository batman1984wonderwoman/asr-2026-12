"""
Qwen3-ASR v4 Production Inference Module (Drop-in Upgrade over G1).

Zero-training, zero-external-model inference-time algorithms verified on:
- Full 996-sample v2 multi-scenario benchmark (SpeechIO+MUSAN, FIN-CH short/long, AISHELL-4)
- 84 completely unseen independent MagicData natural dialogue recordings

Supported `mode` presets:
- "g1":             Frozen v2 baseline (<=35s native, >35s Silero VAD + rolling context).
- "fast":           Single-pass 0.92x polyphase resample (inside G1 segments for >35s).
                    Faster than G1 (1.80s vs 1.89s), -56 edits on 996, -9 on 84 unseen.
- "balanced":       [RECOMMENDED DEFAULT] Batched 2-view MSLE [1.00x, 0.92x] with 80Hz HP +
                    RMS -20dBFS (msle_hp_100_092). Full 996: 3.329% (-65, CI [-0.208, -0.044]),
                    lower P95 than G1 (6.15s vs 6.30s), improves every bucket & noise level.
- "max_accuracy":   msle_hp_100_092 + Zero-LLM Bidirectional Back-Context on >35s Segment 0.
                    Full 996: 3.325% (-67, CI [-0.216, -0.047]), FIN-CH Long B-CER 4.36% -> 3.33%.
- "conversational": Bidirectional raw MSLE [0.92x, 1.067x] + Back-Context (msle_092_106_backctx).
                    Best on clean natural dialogue: -21 edits (CI [-0.484, -0.023]) on 84 unseen.
- "rms_universal":  RMS -20dBFS only (no 80Hz HP) MSLE [1.00x, 0.92x] + Back-Context.
                    Strictly significant on BOTH 996 (-42, CI [-0.168, -0.004]) and 84 unseen (-16).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

AudioInput = Union[str, Path, np.ndarray, Tuple[np.ndarray, int]]


@dataclass
class AdaptiveASRv4Config:
    model_id: str = "Qwen/Qwen3-ASR-1.7B"
    language: Optional[str] = "Chinese"
    # Mode: "g1" | "fast" | "balanced" | "max_accuracy" | "conversational" | "rms_universal"
    mode: str = "balanced"
    # G1 segmentation parameters (frozen)
    split_threshold_sec: float = 35.0
    target_min_sec: float = 15.0
    target_max_sec: float = 25.0
    hard_max_sec: float = 28.0
    min_tail_sec: float = 5.0
    vad_min_silence_ms: int = 250
    max_ctx_chars: int = 120
    full_max_new_tokens: int = 768
    seg_max_new_tokens: int = 512
    # Frontend & speed parameters
    use_hp_rms: bool = True
    hp_hz: float = 80.0
    target_dbfs: float = -20.0
    # Zero-reference length guard for back-context / LLM-context re-decoding
    guard_min_ratio: float = 0.85
    guard_max_ratio: float = 1.15


def resample_speed(wav: np.ndarray, up: int, down: int) -> np.ndarray:
    """Artifact-free polyphase speed resampling (effective speed = down / up)."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0 or up == down:
        return x.copy()
    y = resample_poly(x, up, down).astype(np.float32, copy=False)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y = y * (0.99 / peak)
    return np.ascontiguousarray(y, dtype=np.float32)


def preprocess_hp_rms(
    wav: np.ndarray,
    sr: int = 16000,
    hp_hz: float = 80.0,
    target_dbfs: float = -20.0,
    peak_limit: float = 0.98,
) -> np.ndarray:
    """Zero-phase 80Hz high-pass filter + RMS -20dBFS normalization (~0.6ms per clip)."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size < sr // 10:
        return x.copy()
    sos = butter(2, hp_hz / (sr / 2.0), btype="highpass", output="sos")
    y = sosfiltfilt(sos, x).astype(np.float32)
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12))
    if rms > 1e-6:
        y = y * (10.0 ** (target_dbfs / 20.0) / rms)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > peak_limit:
        y = y * (peak_limit / peak)
    return np.ascontiguousarray(y, dtype=np.float32)


def preprocess_rms_only(
    wav: np.ndarray,
    target_dbfs: float = -20.0,
    peak_limit: float = 0.98,
) -> np.ndarray:
    """RMS -20dBFS normalization without high-pass filtering (soft peak guard)."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return x.copy()
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))
    y = x * (10.0 ** (target_dbfs / 20.0) / rms) if rms > 1e-6 else x.copy()
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > peak_limit:
        y = y * (peak_limit / peak)
    return np.ascontiguousarray(y, dtype=np.float32)


def guard_redecode(
    new_text: str,
    base_text: str,
    hit_max_tokens: bool,
    min_ratio: float = 0.85,
    max_ratio: float = 1.15,
) -> Tuple[str, bool]:
    """Zero-reference safeguard against premature-EOS truncation or repetition loops."""
    if not new_text or hit_max_tokens:
        return base_text, True
    if base_text:
        ratio = len(new_text) / max(len(base_text), 1)
        if ratio < min_ratio or ratio > max_ratio:
            return base_text, True
    return new_text, False


def build_speed_views(seg_wav: np.ndarray, cfg: AdaptiveASRv4Config) -> List[np.ndarray]:
    """Construct the acoustic view(s) for a segment according to `cfg.mode`."""
    if cfg.mode == "g1":
        return [seg_wav]
    if cfg.mode == "fast":
        return [resample_speed(seg_wav, 25, 23)]
    if cfg.mode in ("balanced", "max_accuracy"):
        base = preprocess_hp_rms(seg_wav, hp_hz=cfg.hp_hz, target_dbfs=cfg.target_dbfs) if cfg.use_hp_rms else seg_wav
        return [base, resample_speed(base, 25, 23)]
    if cfg.mode == "rms_universal":
        base = preprocess_rms_only(seg_wav, target_dbfs=cfg.target_dbfs)
        return [base, resample_speed(base, 25, 23)]
    if cfg.mode == "conversational":
        return [resample_speed(seg_wav, 25, 23), resample_speed(seg_wav, 15, 16)]
    raise ValueError(f"Unknown mode: {cfg.mode}")


def transcribe_v4(
    audio: AudioInput,
    cfg: AdaptiveASRv4Config = AdaptiveASRv4Config(),
    asr_model: Any = None,
    vad: Any = None,
    domain_context: str = "",
) -> Dict[str, Any]:
    """Production entry point for Qwen3-ASR v4 inference.

    Args:
        audio: File path, 16kHz float32 ndarray, or (ndarray, sr) tuple.
        cfg: AdaptiveASRv4Config specifying preset `mode` and G1 thresholds.
        asr_model: Pre-loaded Qwen3ASRModel (loaded once via g1_adaptive.load_model).
        vad: Pre-loaded Silero VAD (loaded once via g1_adaptive.load_vad).
        domain_context: Optional domain/hotword context string (e.g. from LLM prompter or static glossary).

    Returns:
        Dict with keys: `text`, `mode`, `n_segments`, `model_calls`, `fallbacks`,
        `latency_seconds`, `rtf`, `duration_s`, `events`.
    """
    import torch
    from src.g1_adaptive import AdaptiveASRConfig, load_audio_16k, load_model, load_vad, segment_audio, transcribe_plain
    from src.logit_algorithms import MultiViewLogitFusionProcessor, transcribe_batched_processor

    model = asr_model if asr_model is not None else load_model(model_id=cfg.model_id, max_new_tokens=cfg.full_max_new_tokens)
    _vad = vad if vad is not None else load_vad()
    g1_cfg = AdaptiveASRConfig(
        model_id=cfg.model_id, language=cfg.language,
        split_threshold_sec=cfg.split_threshold_sec, target_min_sec=cfg.target_min_sec,
        target_max_sec=cfg.target_max_sec, hard_max_sec=cfg.hard_max_sec,
        min_tail_sec=cfg.min_tail_sec, vad_min_silence_ms=cfg.vad_min_silence_ms,
        max_ctx_chars=cfg.max_ctx_chars, full_max_new_tokens=cfg.full_max_new_tokens,
        seg_max_new_tokens=cfg.seg_max_new_tokens,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    wav = load_audio_16k(audio)
    dur = len(wav) / 16000.0
    segs = segment_audio(wav, cfg=g1_cfg, vad=_vad)

    seg_views = [build_speed_views(s["audio"], cfg) for s in segs]
    seg_texts: List[str] = []
    events: List[Dict[str, Any]] = []
    prev_text = ""
    model_calls = 0
    fallbacks = 0

    def _decode_views(views: List[np.ndarray], ctx: str, max_tok: int) -> Dict[str, Any]:
        nonlocal model_calls
        model_calls += 1
        if len(views) == 1:
            return transcribe_plain(views[0], context=ctx, language=cfg.language, max_new_tokens=max_tok, asr_model=model)
        proc = MultiViewLogitFusionProcessor("equal")
        return transcribe_batched_processor(views, proc, model, context=ctx, language=cfg.language, max_new_tokens=max_tok)

    for si, views in enumerate(seg_views):
        rolling = prev_text[-cfg.max_ctx_chars :] if prev_text else ""
        if domain_context and rolling:
            ctx = f"{domain_context}\n{rolling}"
        elif domain_context:
            ctx = domain_context
        else:
            ctx = rolling
        max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
        res = _decode_views(views, ctx, max_tok)
        txt = res["text"].strip()
        hit_max = bool(res["hit_max_tokens"])
        if hit_max:
            events.append({"seg": si, "type": "hit_max_tokens"})
        if not txt:
            events.append({"seg": si, "type": "empty_output"})
        seg_texts.append(txt)
        prev_text = txt if (txt and not hit_max) else ""

    # Optional Zero-LLM Bidirectional Back-Context for cold-start Segment 0 on >35s audio
    if cfg.mode in ("max_accuracy", "conversational", "rms_universal") and len(segs) >= 2:
        rest_ctx = "".join(seg_texts[1:])[: cfg.max_ctx_chars]
        ctx0 = f"{domain_context}\n{rest_ctx}" if domain_context else rest_ctx
        r0 = _decode_views(seg_views[0], ctx0, cfg.seg_max_new_tokens)
        s0_new, fb = guard_redecode(
            r0["text"].strip(), seg_texts[0], bool(r0["hit_max_tokens"]),
            min_ratio=cfg.guard_min_ratio, max_ratio=cfg.guard_max_ratio,
        )
        if fb:
            fallbacks += 1
        seg_texts[0] = s0_new

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat = time.perf_counter() - t0
    return {
        "text": "".join(seg_texts),
        "mode": cfg.mode,
        "n_segments": len(segs),
        "model_calls": model_calls,
        "fallbacks": fallbacks,
        "latency_seconds": round(lat, 4),
        "rtf": round(lat / max(dur, 0.05), 4),
        "duration_s": round(dur, 4),
        "events": events,
    }
