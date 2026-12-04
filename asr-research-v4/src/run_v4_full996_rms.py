"""Wave 7 Final Unified Champion Verification: FULL 996 v2 Benchmark for RMS-Only MSLE [1.00x, 0.92x].

Already proved strictly statistically significant on ALL 84 unseen MagicData clips
(-16 edits, 16W/6L, 95% CI [-0.398, -0.010] pp).
Tests whether removing the 80Hz high-pass filter while keeping RMS -20dBFS normalization
achieves strict statistical significance simultaneously on BOTH:
- Full 996-sample v2 multi-scenario benchmark (zero extrapolation)
- 84 completely unseen independent MagicData recordings
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WORKING = Path("/kaggle/working")
sys.path.insert(0, str(ROOT))

from src.audio_ops import resample_slow
from src.kaggle_paths import (
    find_benchmark_dir,
    find_models_prepare_dir,
    find_qwen_model_dir,
    install_offline_wheels,
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def guard_seg(new_txt: str, old_txt: str, hit_max: bool) -> tuple[str, bool]:
    if not new_txt or hit_max:
        return old_txt, True
    if old_txt:
        ratio = len(new_txt) / max(len(old_txt), 1)
        if ratio < 0.85 or ratio > 1.15:
            return old_txt, True
    return new_txt, False


def rms_only(wav: np.ndarray, target_dbfs: float = -20.0, peak_limit: float = 0.98) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return x.copy()
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))
    y = x * (10.0 ** (target_dbfs / 20.0) / rms) if rms > 1e-6 else x.copy()
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > peak_limit:
        y = y * (peak_limit / peak)
    return np.ascontiguousarray(y, dtype=np.float32)


def main():
    assert torch.cuda.is_available(), "GPU required"
    resources = json.loads((ROOT / "v2_resources.json").read_text(encoding="utf-8"))["frozen_resources"]
    prep = find_models_prepare_dir()
    model_dir = find_qwen_model_dir(prepare_dir=prep)
    wheel_names = {w.name for w in (prep / "wheels").glob("*.whl")}
    if wheel_names != set(resources["models_and_wheels"]["wheels"].keys()):
        raise RuntimeError(f"Wheel mismatch: got {len(wheel_names)}")
    install_offline_wheels(prep / "wheels")

    import soundfile as sf
    from src.g1_adaptive import AdaptiveASRConfig, load_model, load_vad, segment_audio, transcribe_plain
    from src.logit_algorithms import MultiViewLogitFusionProcessor, transcribe_batched_processor
    from src.metrics import eval_sample_metrics

    bench_dir = find_benchmark_dir()
    manifest = load_jsonl(bench_dir / "manifest.jsonl")
    assert len(manifest) == 996, f"Expected 996, got {len(manifest)}"
    print(f"[full996_rms] Loaded {len(manifest)} v2 benchmark samples", flush=True)

    config_raw = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg_keys = (
        "language", "split_threshold_sec", "target_min_sec", "target_max_sec", "hard_max_sec",
        "min_tail_sec", "vad_min_silence_ms", "max_ctx_chars", "full_max_new_tokens", "seg_max_new_tokens",
    )
    cfg = AdaptiveASRConfig(model_id=str(model_dir), **{k: config_raw[k] for k in cfg_keys})
    model = load_model(model_id=str(model_dir), device_map="cuda:0", max_new_tokens=cfg.full_max_new_tokens, dtype=torch.float16)
    vad = load_vad()

    wav0, _ = sf.read(bench_dir / manifest[0]["audio_path"], dtype="float32")
    transcribe_plain(np.ascontiguousarray(wav0[:48000], dtype=np.float32), language=cfg.language, max_new_tokens=64, asr_model=model)
    t0 = time.monotonic()

    with (WORKING / "per_sample.jsonl").open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(manifest):
            wav, sr = sf.read(bench_dir / row["audio_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            assert sr == 16000
            wav = np.ascontiguousarray(wav, dtype=np.float32)

            segs = segment_audio(wav, cfg=cfg, vad=vad)
            max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
            rms_segs = [rms_only(s["audio"]) for s in segs]
            views = [[a, resample_slow(a, 25, 23)] for a in rms_segs]

            sync()
            ts = time.perf_counter()
            seg_texts = []
            prev = ""
            for v in views:
                ctx = prev[-cfg.max_ctx_chars :] if prev else ""
                proc = MultiViewLogitFusionProcessor("equal")
                r = transcribe_batched_processor(v, proc, model, context=ctx, language=cfg.language, max_new_tokens=max_tok)
                txt = r["text"].strip()
                seg_texts.append(txt)
                prev = txt if (txt and not r["hit_max_tokens"]) else ""
            sync()
            lat = time.perf_counter() - ts
            base_res = {
                "prediction": "".join(seg_texts),
                "latency_seconds": round(lat, 4),
                "model_calls": len(views),
                "fallbacks": 0,
            }

            if len(views) >= 2:
                rest = "".join(seg_texts[1:])[: cfg.max_ctx_chars]
                sync()
                tb = time.perf_counter()
                proc_b = MultiViewLogitFusionProcessor("equal")
                rb = transcribe_batched_processor(views[0], proc_b, model, context=rest, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens)
                sync()
                b_lat = time.perf_counter() - tb
                s0, fb = guard_seg(rb["text"].strip(), seg_texts[0], bool(rb["hit_max_tokens"]))
                back_res = {
                    "prediction": s0 + "".join(seg_texts[1:]),
                    "latency_seconds": round(lat + b_lat, 4),
                    "extra_latency_seconds": round(b_lat, 4),
                    "model_calls": len(views) + 1,
                    "fallbacks": int(fb),
                }
            else:
                back_res = {**base_res, "reused": "single_seg"}

            choices = {
                "msle_rms_100_092": base_res,
                "msle_rms_100_092_backctx": back_res,
            }
            ref = row["reference"]
            for ch in choices.values():
                ch.update(eval_sample_metrics(ref, ch["prediction"]))

            fout.write(json.dumps({"sample": row, "n_segments": len(segs), "choices": choices}, ensure_ascii=False) + "\n")
            if (idx + 1) % 50 == 0 or idx + 1 == len(manifest):
                fout.flush()
                print(f"[full996_rms] {idx + 1}/{len(manifest)} done, elapsed {(time.monotonic()-t0)/60:.1f} min", flush=True)

    meta = {"stage": "full996_rms", "n": len(manifest), "gpu": torch.cuda.get_device_name(0), "wall_seconds": round(time.monotonic() - t0, 2)}
    (WORKING / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("ASR_RESEARCH_V4_FULL996_RMS_DONE", flush=True)


if __name__ == "__main__":
    main()
