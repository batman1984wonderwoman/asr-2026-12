"""
Qwen3-ASR Duration-Adaptive Rolling Context ASR (G1).

面向真实部署的轻量级长语音增强推理模块：
- <= 35s 音频：直接单遍整段识别（跳过 VAD，零额外开销，保护短中语音原生精度）；
- >  35s 音频：仅在候选切分窗口局部运行 Silero VAD 寻找自然停顿，切分为连续、无重叠、
  100% 覆盖原始输入 [0, T] 的 15–25s 片段（硬上限 28s），顺序将上一段末尾 <= 120 字
  通过 Qwen3-ASR 原生 system context 传给下一段；零重复推理。
"""

from __future__ import annotations

import math
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from jiwer import process_characters
from qwen_asr import Qwen3ASRModel
from qwen_asr.inference.utils import parse_asr_output
from silero_vad import get_speech_timestamps, load_silero_vad

AudioInput = Union[str, Path, np.ndarray, Tuple[np.ndarray, int]]

_DEFAULT_MODEL: Optional[Qwen3ASRModel] = None
_DEFAULT_VAD: Any = None


@dataclass
class AdaptiveASRConfig:
    model_id: str = "Qwen/Qwen3-ASR-1.7B"
    language: Optional[str] = "Chinese"
    # 锁定 G1 参数
    split_threshold_sec: float = 35.0
    target_min_sec: float = 15.0
    target_max_sec: float = 25.0
    hard_max_sec: float = 28.0
    min_tail_sec: float = 5.0
    vad_min_silence_ms: int = 250
    max_ctx_chars: int = 120
    full_max_new_tokens: int = 768
    seg_max_new_tokens: int = 512


def load_model(
    model_id: str = "Qwen/Qwen3-ASR-1.7B",
    device_map: str = "cuda:0",
    max_new_tokens: int = 768,
    dtype: Optional[torch.dtype] = None,
) -> Qwen3ASRModel:
    """加载 Qwen3-ASR 模型（全局缓存，只加载一次）。"""
    global _DEFAULT_MODEL
    if _DEFAULT_MODEL is not None:
        return _DEFAULT_MODEL
    if dtype is None:
        if torch.cuda.is_available():
            use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            dtype = torch.bfloat16 if use_bf16 else torch.float16
        else:
            dtype = torch.float32
    _DEFAULT_MODEL = Qwen3ASRModel.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device_map,
        max_inference_batch_size=8,
        max_new_tokens=max_new_tokens,
    )
    return _DEFAULT_MODEL


def load_vad():
    """加载 Silero VAD（全局缓存，只加载一次）。"""
    global _DEFAULT_VAD
    if _DEFAULT_VAD is None:
        _DEFAULT_VAD = load_silero_vad()
    return _DEFAULT_VAD


def load_audio_16k(audio: AudioInput) -> np.ndarray:
    """统一读取为 16kHz 单声道 float32 连续数组。"""
    if isinstance(audio, (str, Path)):
        arr, sr = sf.read(str(audio), dtype="float32")
    elif isinstance(audio, tuple) and len(audio) == 2:
        arr, sr = audio
        arr = np.asarray(arr, dtype=np.float32)
    else:
        arr, sr = np.asarray(audio, dtype=np.float32), 16000

    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        arr = AF.resample(torch.from_numpy(arr), sr, 16000).numpy()
    return np.ascontiguousarray(arr, dtype=np.float32)


def normalize_zh(text: str) -> str:
    """统一中文评测标准化：NFKC、小写、去空白与标点，保留数字与英文词原样。"""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return "".join(
        c for c in text
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def compute_cer_detail(ref: str, hyp: str) -> Dict[str, Any]:
    ref_n = normalize_zh(ref)
    hyp_n = normalize_zh(hyp)
    if not ref_n:
        return {"ref_len": 0, "sub": 0, "del": 0, "ins": len(hyp_n), "edits": len(hyp_n), "cer": 0.0}
    res = process_characters(ref_n, hyp_n)
    edits = res.substitutions + res.deletions + res.insertions
    return {
        "ref_len": len(ref_n),
        "sub": res.substitutions,
        "del": res.deletions,
        "ins": res.insertions,
        "edits": edits,
        "cer": edits / len(ref_n),
    }


def _is_punct_or_space(tok_str: str) -> bool:
    s = tok_str.strip()
    if not s:
        return True
    return all(unicodedata.category(c).startswith("P") or c.isspace() for c in s)


def _find_energy_valley(wav: np.ndarray, start_s: float, end_s: float, sr: int = 16000) -> float:
    """无停顿超长讲话兜底：在窗口内寻找 50ms 短时能量最低谷作为切分点。"""
    s_idx = max(0, int(start_s * sr))
    e_idx = min(len(wav), int(end_s * sr))
    frame, hop = int(0.05 * sr), int(0.02 * sr)
    if e_idx - s_idx <= frame:
        return 0.5 * (start_s + end_s)
    best_pos = (s_idx + e_idx) // 2
    best_e = float("inf")
    for pos in range(s_idx, e_idx - frame, hop):
        seg = wav[pos : pos + frame]
        energy = float(np.mean(seg * seg))
        if energy < best_e:
            best_e = energy
            best_pos = pos + frame // 2
    return best_pos / sr


def segment_audio(
    audio: AudioInput,
    cfg: AdaptiveASRConfig = AdaptiveASRConfig(),
    vad: Any = None,
) -> List[Dict[str, Any]]:
    """
    时长自适应 + 局部窗口 Silero VAD 切分：
    - <= split_threshold_sec：直接返回整段，跳过 VAD；
    - >  split_threshold_sec：仅在候选边界窗口运行 VAD，输出连续、无重叠、完整覆盖 [0, T] 的分段。
    """
    wav = load_audio_16k(audio)
    sr = 16000
    total_samples = len(wav)
    total_dur = total_samples / sr

    if total_dur <= cfg.split_threshold_sec:
        return [{
            "index": 0,
            "start_s": 0.0,
            "end_s": round(total_dur, 4),
            "duration_s": round(total_dur, 4),
            "start_sample": 0,
            "end_sample": total_samples,
            "split_reason": "direct_short_or_mid",
            "audio": wav,
        }]

    _vad = vad if vad is not None else load_vad()
    boundaries = [0.0]
    reasons: List[str] = []
    cur = 0.0
    ideal_len = 0.5 * (cfg.target_min_sec + cfg.target_max_sec)

    while True:
        rem = total_dur - cur
        if rem <= cfg.target_max_sec:
            boundaries.append(total_dur)
            reasons.append("end")
            break
        if rem <= cfg.hard_max_sec and rem < cfg.target_min_sec + cfg.min_tail_sec:
            boundaries.append(total_dur)
            reasons.append("end_keep_tail")
            break
        max_allowed = min(cur + cfg.hard_max_sec, total_dur - cfg.min_tail_sec)
        if max_allowed <= cur + 1.0:
            boundaries.append(total_dur)
            reasons.append("end_fallback")
            break

        win_start = max(cur + 10.0, cur + cfg.target_min_sec - 3.0)
        win_end = min(total_dur, max_allowed + 1.0)
        sub_wav = wav[int(win_start * sr) : int(win_end * sr)]
        raw_ts = get_speech_timestamps(
            torch.from_numpy(sub_wav),
            _vad,
            sampling_rate=sr,
            min_silence_duration_ms=cfg.vad_min_silence_ms,
        )
        pause_cands: List[Tuple[float, float]] = []
        for k in range(len(raw_ts) - 1):
            e_prev = win_start + raw_ts[k]["end"] / sr
            s_next = win_start + raw_ts[k + 1]["start"] / sr
            gap = s_next - e_prev
            if gap > 0.02:
                pause_cands.append((0.5 * (e_prev + s_next), gap))

        win_lo = cur + cfg.target_min_sec
        win_hi = min(cur + cfg.target_max_sec, max_allowed)
        in_primary = [(t, g) for (t, g) in pause_cands if win_lo <= t <= win_hi]
        if in_primary:
            split_t, _ = max(in_primary, key=lambda x: min(x[1], 1.0) - 0.03 * abs((x[0] - cur) - ideal_len))
            reasons.append("win_vad_primary")
        else:
            in_wide = [(t, g) for (t, g) in pause_cands if (cur + 12.0) <= t <= max_allowed]
            if in_wide:
                split_t, _ = max(in_wide, key=lambda x: min(x[1], 1.0) - 0.02 * abs((x[0] - cur) - ideal_len))
                reasons.append("win_vad_wide")
            else:
                split_t = _find_energy_valley(wav, max(cur + 12.0, min(win_lo, max_allowed - 0.5)), max_allowed, sr=sr)
                reasons.append("energy_valley")

        boundaries.append(split_t)
        cur = split_t

    sample_bounds = [0] + [int(round(t * sr)) for t in boundaries[1:-1]] + [total_samples]
    segs = []
    for i in range(len(sample_bounds) - 1):
        s_smp, e_smp = sample_bounds[i], sample_bounds[i + 1]
        if e_smp <= s_smp:
            continue
        segs.append({
            "index": len(segs),
            "start_s": round(s_smp / sr, 4),
            "end_s": round(e_smp / sr, 4),
            "duration_s": round((e_smp - s_smp) / sr, 4),
            "start_sample": s_smp,
            "end_sample": e_smp,
            "split_reason": reasons[i] if i < len(reasons) else "end",
            "audio": wav[s_smp:e_smp],
        })
    return segs


@torch.no_grad()
def transcribe_plain(
    audio: AudioInput,
    context: str = "",
    language: Optional[str] = "Chinese",
    max_new_tokens: int = 512,
    asr_model: Optional[Qwen3ASRModel] = None,
) -> Dict[str, Any]:
    """生产级纯推理接口（不返回 scores、不计算逐 token 置信度）。"""
    _model = asr_model if asr_model is not None else load_model()
    tokenizer = _model.processor.tokenizer
    wav = load_audio_16k(audio)
    dur = len(wav) / 16000.0

    prompt = _model._build_text_prompt(context=context or "", force_language=language)
    inputs = _model.processor(text=[prompt], audio=[wav], return_tensors="pt", padding=True)
    inputs = inputs.to(_model.model.device).to(_model.model.dtype)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = _model.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = out.sequences[0, prompt_len:]
    raw_str = tokenizer.decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    parsed_lang, text = parse_asr_output(raw_str, user_language=language)
    return {
        "language": parsed_lang,
        "text": text,
        "duration_s": round(dur, 4),
        "elapsed_s": round(elapsed_s, 4),
        "hit_max_tokens": len(gen_ids) >= max_new_tokens,
    }


@torch.no_grad()
def transcribe_with_confidence(
    audio: AudioInput,
    context: str = "",
    language: Optional[str] = "Chinese",
    max_new_tokens: int = 512,
    asr_model: Optional[Qwen3ASRModel] = None,
) -> Dict[str, Any]:
    """可选诊断接口：向量化极速提取过滤标点后的 Bottom 10% Token 概率。"""
    _model = asr_model if asr_model is not None else load_model()
    tokenizer = _model.processor.tokenizer
    asr_tag_id = tokenizer.convert_tokens_to_ids("<asr_text>")
    eos_ids = {151643, 151645, tokenizer.eos_token_id}

    wav = load_audio_16k(audio)
    dur = len(wav) / 16000.0

    prompt = _model._build_text_prompt(context=context or "", force_language=language)
    inputs = _model.processor(text=[prompt], audio=[wav], return_tensors="pt", padding=True)
    inputs = inputs.to(_model.model.device).to(_model.model.dtype)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = _model.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        output_scores=True,
        pad_token_id=tokenizer.eos_token_id,
    )

    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = out.sequences[0, prompt_len:]
    raw_str = tokenizer.decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    parsed_lang, text = parse_asr_output(raw_str, user_language=language)

    if language is not None:
        start_idx = 0
    else:
        tag_pos = (gen_ids == asr_tag_id).nonzero(as_tuple=True)[0]
        start_idx = int(tag_pos[0].item()) + 1 if len(tag_pos) > 0 else 0

    end_idx = len(gen_ids)
    while end_idx > start_idx and int(gen_ids[end_idx - 1].item()) in eos_ids:
        end_idx -= 1

    if end_idx > start_idx:
        step_logits = torch.stack([out.scores[t][0] for t in range(start_idx, end_idx)], dim=0).float()
        target_ids = gen_ids[start_idx:end_idx]
        chosen_logits = step_logits.gather(1, target_ids.unsqueeze(1)).squeeze(1)
        log_probs_t = (chosen_logits - torch.logsumexp(step_logits, dim=-1)).cpu().numpy()
        probs_t = np.exp(log_probs_t)
        tok_strs = [tokenizer.decode([tid], skip_special_tokens=True) for tid in target_ids.cpu().tolist()]
        nop_mask = np.array([not _is_punct_or_space(ts) for ts in tok_strs], dtype=bool)
        use_probs = probs_t[nop_mask] if nop_mask.any() else probs_t
        k = max(1, int(math.floor(0.1 * len(use_probs))))
        b10_nop = float(np.sort(use_probs)[:k].mean())
        mean_lp_nop = float((log_probs_t[nop_mask] if nop_mask.any() else log_probs_t).mean())
    else:
        b10_nop, mean_lp_nop = 0.0, -10.0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    return {
        "language": parsed_lang,
        "text": text,
        "duration_s": round(dur, 4),
        "elapsed_s": round(elapsed_s, 4),
        "hit_max_tokens": len(gen_ids) >= max_new_tokens,
        "bottom_10pct_prob_nopunct": b10_nop,
        "mean_logprob_nopunct": mean_lp_nop,
    }


def transcribe_baseline(
    audio: AudioInput,
    cfg: AdaptiveASRConfig = AdaptiveASRConfig(),
    asr_model: Optional[Qwen3ASRModel] = None,
) -> Dict[str, Any]:
    """Baseline A：整段音频直接调用 Qwen3-ASR。"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    wav = load_audio_16k(audio)
    dur = len(wav) / 16000.0
    res = transcribe_plain(
        wav, context="", language=cfg.language, max_new_tokens=cfg.full_max_new_tokens, asr_model=asr_model
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat = time.perf_counter() - t0
    return {
        "text": res["text"],
        "segments": [],
        "model_calls": 1,
        "retry_count": 0,
        "latency_seconds": round(lat, 4),
        "rtf": round(lat / max(dur, 0.05), 4),
        "duration_s": round(dur, 4),
        "events": [{"seg": 0, "type": "hit_max_tokens"}] if res["hit_max_tokens"] else [],
    }


def transcribe_enhanced(
    audio: AudioInput,
    cfg: AdaptiveASRConfig = AdaptiveASRConfig(),
    asr_model: Optional[Qwen3ASRModel] = None,
    vad: Any = None,
) -> Dict[str, Any]:
    """
    主推部署算法 G1（时长自适应分段 + 单遍滚动 Context）：
    可直接替代普通 ASR 推理函数：
        result = transcribe_enhanced(audio="test.wav")
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    wav = load_audio_16k(audio)
    dur = len(wav) / 16000.0

    segs = segment_audio(wav, cfg=cfg, vad=vad)
    texts: List[str] = []
    seg_meta: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []
    prev_text = ""
    model_calls = 0

    for seg in segs:
        ctx = prev_text[-cfg.max_ctx_chars :] if prev_text else ""
        max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
        model_calls += 1
        try:
            res = transcribe_plain(
                seg["audio"],
                context=ctx,
                language=cfg.language,
                max_new_tokens=max_tok,
                asr_model=asr_model,
            )
            t_out = res["text"].strip()
            hit_max = bool(res["hit_max_tokens"])
            if hit_max:
                events.append({"seg": seg["index"], "type": "hit_max_tokens"})
            if not t_out:
                events.append({"seg": seg["index"], "type": "empty_output"})
            texts.append(t_out)
            seg_meta.append({
                "index": seg["index"],
                "start_s": seg["start_s"],
                "end_s": seg["end_s"],
                "duration_s": seg["duration_s"],
                "split_reason": seg["split_reason"],
                "context": ctx,
                "text": t_out,
                "hit_max_tokens": hit_max,
            })
            # 若当前片段为空或触及生成上限，清空 prev_text，避免传递过期上下文
            prev_text = t_out if (t_out and not hit_max) else ""
        except Exception as e:
            events.append({"seg": seg["index"], "type": f"exception:{type(e).__name__}"})
            seg_meta.append({
                "index": seg["index"],
                "start_s": seg["start_s"],
                "end_s": seg["end_s"],
                "duration_s": seg["duration_s"],
                "split_reason": seg["split_reason"],
                "context": ctx,
                "text": "",
                "hit_max_tokens": False,
                "error": str(e),
            })
            prev_text = ""

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat = time.perf_counter() - t0
    return {
        "text": "".join(texts),
        "segments": seg_meta,
        "model_calls": model_calls,
        "retry_count": 0,
        "latency_seconds": round(lat, 4),
        "rtf": round(lat / max(dur, 0.05), 4),
        "duration_s": round(dur, 4),
        "events": events,
    }


def evaluate_benchmark(
    manifest_rows: List[Dict[str, Any]],
    cfg: AdaptiveASRConfig = AdaptiveASRConfig(),
    asr_model: Optional[Qwen3ASRModel] = None,
    vad: Any = None,
) -> Dict[str, Any]:
    """交替运行 Baseline A 与 G1，返回汇总指标与逐条明细。"""
    _model = asr_model if asr_model is not None else load_model(cfg.model_id)
    _vad = vad if vad is not None else load_vad()
    if manifest_rows:
        _ = transcribe_plain(manifest_rows[0]["audio_path"], max_new_tokens=64, asr_model=_model)

    results: Dict[str, List[Dict[str, Any]]] = {"baseline_a": [], "enhanced_g1": []}
    for i, row in enumerate(manifest_rows):
        order = (
            [("baseline_a", transcribe_baseline), ("enhanced_g1", transcribe_enhanced)]
            if i % 2 == 0
            else [("enhanced_g1", transcribe_enhanced), ("baseline_a", transcribe_baseline)]
        )
        for key, fn in order:
            out = fn(row["audio_path"], cfg=cfg, asr_model=_model) if key == "baseline_a" else fn(row["audio_path"], cfg=cfg, asr_model=_model, vad=_vad)
            cer_d = compute_cer_detail(row["reference"], out["text"])
            results[key].append({"sample_id": row["sample_id"], **out, **cer_d})

    summary = {}
    for key, items in results.items():
        tot_ref = sum(x["ref_len"] for x in items)
        tot_ed = sum(x["edits"] for x in items)
        tot_dur = sum(x["duration_s"] for x in items)
        lats = [x["latency_seconds"] for x in items]
        summary[key] = {
            "micro_cer": round(tot_ed / max(1, tot_ref), 6),
            "total_edits": tot_ed,
            "total_ref_chars": tot_ref,
            "mean_latency_s": round(float(np.mean(lats)), 4),
            "p95_latency_s": round(float(np.quantile(lats, 0.95)), 4),
            "rtf": round(sum(lats) / max(tot_dur, 0.05), 4),
            "model_calls": sum(x["model_calls"] for x in items),
            "retry_count": sum(x["retry_count"] for x in items),
        }
    return {"summary": summary, "details": results}
