"""Qwen3-ASR inference variants for the v3 experiments."""
import inspect
import math
import time

import torch

from src.fusion import bayes_candidate, stitch
from src.g1_adaptive import segment_audio, transcribe_plain, parse_asr_output

SR = 16000


def describe(text, calls, audio_s, t0, events=None, **extra):
    torch.cuda.synchronize()
    return {"prediction": text, "model_calls": calls, "audio_processed_s": audio_s,
            "latency_seconds": time.perf_counter() - t0, "events": events or [], **extra}


def independent_windows(wav, cfg, model, vad, pad_s):
    t0 = time.perf_counter()
    segments = segment_audio(wav, cfg=cfg, vad=vad)
    padding = round(pad_s * SR)
    windows = []
    events = []
    for seg in segments:
        lo = max(0, seg["start_sample"] - padding)
        hi = min(len(wav), seg["end_sample"] + padding)
        out = transcribe_plain(wav[lo:hi], language=cfg.language,
                               max_new_tokens=cfg.seg_max_new_tokens, asr_model=model)
        if not out["text"] or out["hit_max_tokens"]:
            events.append({"type": "empty_or_truncated", "segment": seg["index"]})
        windows.append({"text": out["text"], "lo": lo, "hi": hi, "seconds": (hi - lo) / SR,
                        "boundary_after": seg["split_reason"]})

    if padding:
        text, seams = stitch(windows, 2 * pad_s)
        if text is None:
            events.append({"type": "unresolved_overlap"})
    else:
        text, seams = "".join(w["text"] for w in windows), []
    return describe(text, len(windows), sum(w["seconds"] for w in windows), t0,
                    events, windows=windows, seams=seams)


@torch.inference_mode()
def beam_decode(wav, cfg, model):
    t0 = time.perf_counter()
    prompt = model._build_text_prompt(context="", force_language=cfg.language)
    inputs = model.processor(text=[prompt], audio=[wav], return_tensors="pt", padding=True)
    inputs = inputs.to(model.model.device).to(model.model.dtype)
    tokenizer = model.processor.tokenizer
    generated = model.model.generate(
        **inputs, pad_token_id=tokenizer.eos_token_id, max_new_tokens=cfg.full_max_new_tokens,
        num_beams=3, num_return_sequences=3, do_sample=False, output_scores=True,
        length_penalty=1.0, early_stopping=False,
    )
    suffix = generated.sequences[:, inputs["input_ids"].shape[1]:]
    raw = tokenizer.batch_decode(suffix, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    candidates = [parse_asr_output(text, user_language=cfg.language)[1] for text in raw]
    scores = generated.sequences_scores.float().tolist()
    if len(candidates) != 3 or len(scores) != 3 or not all(math.isfinite(s) for s in scores):
        raise RuntimeError(f"Invalid beam outputs: {len(candidates)} candidates, scores={scores}")

    # Confirm an actual EOS for each beam before treating it as a candidate.
    eos = (151645, 151643)
    eos_found = [any(token in eos for token in row) for row in suffix.tolist()]
    valid = [i for i, t in enumerate(candidates) if t and eos_found[i]]
    if not valid:
        return describe(None, 1, len(wav) / SR, t0, [{"type": "no_valid_beam"}],
                        candidates=candidates, scores=scores, eos=eos_found)
    risk_pos = bayes_candidate([candidates[i] for i in valid], [scores[i] for i in valid])
    return describe(candidates[valid[0]], 1, len(wav) / SR, t0,
                    candidates=candidates, scores=scores, eos=eos_found, mbr=candidates[valid[risk_pos]],
                    generation_signature=str(inspect.signature(model.model.generate)))
