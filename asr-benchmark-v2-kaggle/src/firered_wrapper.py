"""Strict 1:1 sample_id aligned wrapper around official FireRedAsr2 (AED FP32)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch


def load_firered_aed(
    firered_repo_dir: Path,
    firered_model_dir: Path,
    use_gpu: bool = True,
    use_half: bool = False,
) -> Any:
    """Load official FireRedAsr2-AED with recommended FP32 decoding config."""
    if str(firered_repo_dir) not in sys.path:
        sys.path.insert(0, str(firered_repo_dir))
    from fireredasr2s.fireredasr2.asr import FireRedAsr2, FireRedAsr2Config

    cfg = FireRedAsr2Config(
        use_gpu=use_gpu,
        use_half=use_half,
        beam_size=3,
        nbest=1,
        decode_max_len=0,
        softmax_smoothing=1.25,
        aed_length_penalty=0.6,
        eos_penalty=1.0,
        return_timestamp=False,
        elm_weight=0.0,
    )
    model = FireRedAsr2.from_pretrained("aed", str(firered_model_dir), cfg)

    # Attach non-invasive spy on decoder.batch_beam_search to observe exact Ti vs yseq_len
    orig_beam_search = model.model.decoder.batch_beam_search
    model._last_decode_stats = []

    def _spied_beam_search(encoder_outputs, src_masks, *args, **kwargs):
        N, Ti, _ = encoder_outputs.size()
        nbest_hyps = orig_beam_search(encoder_outputs, src_masks, *args, **kwargs)
        stats = []
        for n in range(len(nbest_hyps)):
            yseq = nbest_hyps[n][0]["yseq"] if nbest_hyps[n] else []
            ylen = int(len(yseq))
            stats.append({"enc_len": int(Ti), "yseq_len": ylen, "hit_maxlen": ylen >= int(Ti)})
        model._last_decode_stats = stats
        return nbest_hyps

    model.model.decoder.batch_beam_search = _spied_beam_search
    return model


def read_wav_int16(wav_path: Union[str, Path]) -> Tuple[int, np.ndarray]:
    """Read 16-bit PCM WAV as (16000, int16 ndarray) matching kaldiio.load_mat scale."""
    arr, sr = sf.read(str(wav_path), dtype="int16")
    if arr.ndim > 1:
        arr = arr[:, 0]
    assert sr == 16000, f"Expected 16000 Hz, got {sr} for {wav_path}"
    return sr, np.ascontiguousarray(arr, dtype=np.int16)


def float32_to_int16(wav_f32: np.ndarray) -> np.ndarray:
    """Convert float32 [-1.0, 1.0] waveform to int16 [-32768, 32767] scale for FireRed."""
    clipped = np.clip(np.asarray(wav_f32, dtype=np.float32), -1.0, 1.0)
    return np.ascontiguousarray(np.round(clipped * 32767.0).astype(np.int16))


def transcribe_firered_batch(
    model: Any,
    sample_ids: List[str],
    inputs: Union[List[str], List[Tuple[int, np.ndarray]]],
) -> List[Dict[str, Any]]:
    """
    Run FireRedAsr2.transcribe with strict 1:1 sample_id alignment and explicit anomaly flags:
    - missing_output: official API returned fewer items (e.g., []) or omitted sample_id
    - empty_output: returned text is empty/whitespace
    - truncation: decoder hit encoder frame limit Ti
    - exception: unexpected error caught and recorded
    """
    assert len(sample_ids) == len(inputs) and len(sample_ids) > 0
    model._last_decode_stats = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    exc_msg: Optional[str] = None
    raw_results: List[Dict[str, Any]] = []
    try:
        raw_results = model.transcribe(sample_ids, inputs)
    except Exception as e:
        exc_msg = f"{type(e).__name__}: {e}"
        raw_results = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    batch_elapsed_s = time.perf_counter() - t0

    by_uttid: Dict[str, Dict[str, Any]] = {}
    for idx, item in enumerate(raw_results or []):
        uid = str(item.get("uttid", ""))
        dstat = model._last_decode_stats[idx] if idx < len(model._last_decode_stats) else {}
        by_uttid[uid] = {**item, **dstat}

    aligned: List[Dict[str, Any]] = []
    per_item_latency = batch_elapsed_s / len(sample_ids)

    for sid in sample_ids:
        item = by_uttid.get(sid)
        events: List[str] = []
        if exc_msg is not None:
            events.append("exception")
        if item is None:
            events.append("missing_output")
            aligned.append(
                {
                    "sample_id": sid,
                    "text": "",
                    "confidence": None,
                    "latency_seconds": round(per_item_latency, 4),
                    "batch_elapsed_s": round(batch_elapsed_s, 4),
                    "enc_len": None,
                    "yseq_len": None,
                    "missing_output": True,
                    "empty_output": True,
                    "truncation": False,
                    "exception": exc_msg,
                    "events": events,
                }
            )
            continue

        txt = str(item.get("text", "")).strip()
        is_empty = len(txt) == 0
        is_trunc = bool(item.get("hit_maxlen", False))
        if is_empty:
            events.append("empty_output")
        if is_trunc:
            events.append("truncation")

        aligned.append(
            {
                "sample_id": sid,
                "text": txt,
                "confidence": item.get("confidence"),
                "latency_seconds": round(per_item_latency, 4),
                "batch_elapsed_s": round(batch_elapsed_s, 4),
                "enc_len": item.get("enc_len"),
                "yseq_len": item.get("yseq_len"),
                "missing_output": False,
                "empty_output": is_empty,
                "truncation": is_trunc,
                "exception": exc_msg,
                "events": events,
            }
        )
    return aligned
