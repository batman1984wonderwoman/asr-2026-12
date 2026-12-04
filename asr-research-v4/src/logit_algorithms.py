"""Wave 2 Novel Inference-Time Algorithms for Qwen3-ASR (Zero Training, Zero External Models).

1. Batched Multi-Speed Logit-Level Ensemble (Equal & Token-Level Entropy-Weighted, 2-view & 3-view)
2. Entropy-Gated Step-Level Acoustic Contrastive Decoding (EG-ACD, plausibility-constrained)
3. Acoustic Frontend Polish (80Hz high-pass + RMS -20 dBFS) & Bidirectional Speed Perturbation (1.06x)
"""
from __future__ import annotations

import time
from typing import Callable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from transformers import LogitsProcessor, LogitsProcessorList


def rms_highpass(wav: np.ndarray, sr: int = 16000, target_dbfs: float = -20.0, hp_hz: float = 80.0) -> np.ndarray:
    """Zero-phase 80Hz high-pass filter + RMS -20 dBFS normalization with soft peak guard."""
    x = np.asarray(wav, dtype=np.float32)
    if x.size < sr // 10:
        return x.copy()
    sos = butter(2, hp_hz / (sr / 2.0), btype="highpass", output="sos")
    y = sosfiltfilt(sos, x).astype(np.float32)
    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12))
    if rms > 1e-6:
        y = y * (10.0 ** (target_dbfs / 20.0) / rms)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.98:
        y = y * (0.98 / peak)
    return np.ascontiguousarray(y, dtype=np.float32)


def make_muffled_null(wav: np.ndarray, sr: int = 16000, block_ms: float = 240.0) -> np.ndarray:
    """Create equal-length acoustically unintelligible control (240ms local block reversal)."""
    x = np.asarray(wav, dtype=np.float32).copy()
    blk = max(1, int(round(sr * block_ms / 1000.0)))
    for i in range(0, len(x), blk):
        x[i : i + blk] = x[i : i + blk][::-1]
    return x


class MultiViewLogitFusionProcessor(LogitsProcessor):
    """Synchronizes a batch of K acoustic views of the SAME utterance at every decoding step.

    All K views share the exact same generated token sequence (via broadcasting the fused
    log-probability distribution back across all K batch rows), keeping KV-caches 100% aligned.

    Modes:
    - 'equal': fixed weights across views (default uniform, or custom `weights`)
    - 'entropy': per-token inverse-entropy dynamic weighting w_k(t) = softmax(-gamma * H_k(t))
    """

    def __init__(
        self,
        mode: str = "entropy",
        gamma: float = 2.0,
        weights: Optional[Sequence[float]] = None,
    ):
        self.mode = mode
        self.gamma = float(gamma)
        self.weights = list(weights) if weights is not None else None
        self.step_count = 0
        self.view_weight_sums: Optional[np.ndarray] = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # scores: (K, vocab_size)
        k = scores.shape[0]
        if k <= 1:
            return scores
        log_p = F.log_softmax(scores.float(), dim=-1)  # (K, V)
        if self.mode == "entropy":
            p = log_p.exp()
            # Safe Shannon entropy per view (avoids 0 * -inf = NaN on masked logits)
            term = torch.where(p > 1e-12, -p * log_p, torch.zeros_like(p))
            entropy = term.sum(dim=-1).clamp(min=0.0)
            w = torch.softmax(-self.gamma * entropy, dim=0)  # (K,)
            if self.weights is not None:
                prior = torch.tensor(self.weights, device=scores.device, dtype=torch.float32)
                w = w * prior
                w = w / w.sum().clamp(min=1e-8)
        else:
            if self.weights is not None:
                w = torch.tensor(self.weights, device=scores.device, dtype=torch.float32)
                w = w / w.sum().clamp(min=1e-8)
            else:
                w = torch.full((k,), 1.0 / k, device=scores.device, dtype=torch.float32)

        self.step_count += 1
        w_np = w.detach().cpu().numpy()
        if self.view_weight_sums is None:
            self.view_weight_sums = w_np.copy()
        else:
            self.view_weight_sums += w_np

        fused = (w.unsqueeze(1) * log_p).sum(dim=0)  # (V,)
        return fused.to(scores.dtype).unsqueeze(0).expand_as(scores)

    def mean_weights(self) -> list[float]:
        if self.view_weight_sums is None or self.step_count == 0:
            return []
        return [round(float(x / self.step_count), 4) for x in self.view_weight_sums]


class EntropyGatedACDProcessor(LogitsProcessor):
    """Entropy-Gated Plausibility-Constrained Acoustic Contrastive Decoding (EG-ACD).

    Expects batch_size == 2: row 0 = real audio, row 1 = acoustically degraded/null audio.
    Only activates contrastive subtraction when H(P_real) >= entropy_thr, and restricts
    candidates to the plausibility head {v : P_real(v) >= beta * max(P_real)}.
    """

    def __init__(self, alpha: float = 0.30, beta: float = 0.10, entropy_thr: float = 0.30):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.entropy_thr = float(entropy_thr)
        self.total_steps = 0
        self.active_steps = 0
        self.flips = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if scores.shape[0] != 2:
            return scores
        self.total_steps += 1
        lp_real = F.log_softmax(scores[0].float(), dim=-1)
        p_real = lp_real.exp()
        entropy = float(torch.where(p_real > 1e-12, -p_real * lp_real, torch.zeros_like(p_real)).sum().clamp(min=0.0).item())

        if entropy < self.entropy_thr:
            fused = lp_real
        else:
            self.active_steps += 1
            lp_null = F.log_softmax(scores[1].float(), dim=-1)
            max_p = p_real.max()
            mask = p_real >= (self.beta * max_p)
            cd = (1.0 + self.alpha) * lp_real - self.alpha * lp_null
            fused = torch.where(mask, cd, torch.full_like(cd, -1e9))
            if int(fused.argmax().item()) != int(lp_real.argmax().item()):
                self.flips += 1

        return fused.to(scores.dtype).unsqueeze(0).expand_as(scores)


def _ensure_left_padded(inputs: dict, pad_token_id: int) -> dict:
    """If processor right-padded input_ids/attention_mask, left-shift each row so prompts end flush-right."""
    ids = inputs["input_ids"]
    mask = inputs.get("attention_mask")
    if ids.shape[0] <= 1 or mask is None:
        return inputs
    if bool(torch.all(mask[:, -1] == 1).item()):
        return inputs  # Already left-padded (or equal length)
    new_ids = torch.full_like(ids, pad_token_id)
    new_mask = torch.zeros_like(mask)
    seq_len = ids.shape[1]
    for b in range(ids.shape[0]):
        valid = mask[b].bool()
        n_valid = int(valid.sum().item())
        if n_valid > 0:
            new_ids[b, seq_len - n_valid :] = ids[b, valid]
            new_mask[b, seq_len - n_valid :] = 1
    inputs["input_ids"] = new_ids
    inputs["attention_mask"] = new_mask
    return inputs


@torch.no_grad()
def transcribe_batched_processor(
    views: List[np.ndarray],
    processor_obj: LogitsProcessor,
    asr_model,
    context: str = "",
    language: Optional[str] = "Chinese",
    max_new_tokens: int = 512,
) -> dict:
    """Run a single batched forward generation over K audio views with synchronized LogitsProcessor."""
    from qwen_asr.inference.utils import parse_asr_output

    tokenizer = asr_model.processor.tokenizer
    orig_pad_side = getattr(tokenizer, "padding_side", "left")
    tokenizer.padding_side = "left"
    try:
        prompt = asr_model._build_text_prompt(context=context or "", force_language=language)
        prompts = [prompt] * len(views)
        inputs = asr_model.processor(text=prompts, audio=views, return_tensors="pt", padding=True)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        inputs = _ensure_left_padded(inputs, pad_id)
        # Verify left-padding alignment: all rows must end on the exact same prompt token
        last_toks = inputs["input_ids"][:, -1]
        if not bool(torch.all(last_toks == last_toks[0]).item()):
            raise RuntimeError(f"Left-padding alignment failed: last_toks={last_toks.tolist()}")
        inputs = inputs.to(asr_model.model.device).to(asr_model.model.dtype)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = asr_model.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            logits_processor=LogitsProcessorList([processor_obj]),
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
            "elapsed_s": round(elapsed_s, 4),
            "hit_max_tokens": len(gen_ids) >= max_new_tokens,
            "audio_processed_s": round(sum(len(v) for v in views) / 16000.0, 4),
        }
    finally:
        tokenizer.padding_side = orig_pad_side
