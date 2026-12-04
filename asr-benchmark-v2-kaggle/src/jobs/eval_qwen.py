"""Kaggle GPU job (enable_internet: false): Full evaluation for Scheme A (qwen_native) & Scheme B (qwen_g1)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from src.kaggle_paths import (
    find_benchmark_dir,
    find_models_prepare_dir,
    find_qwen_model_dir,
    install_offline_wheels,
    load_jsonl,
)

WORKING = Path("/kaggle/working")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    bench_dir = find_benchmark_dir()
    prep_dir = find_models_prepare_dir()
    qwen_dir = find_qwen_model_dir(prepare_dir=prep_dir)

    wheel_report = install_offline_wheels(prep_dir / "wheels")
    print("Offline wheels installed:", wheel_report)

    import soundfile as sf
    from src.metrics import eval_sample_metrics

    from src.g1_adaptive import (
        AdaptiveASRConfig,
        load_model as load_qwen_model,
        load_vad,
        transcribe_baseline,
        transcribe_enhanced,
        transcribe_plain,
    )

    manifest = load_jsonl(bench_dir / "manifest.jsonl")
    # Explicit priority order: FIN-CH short -> FIN-CH long -> AISHELL-4 -> SpeechIO+MUSAN
    order_rank = {"finch_short": 0, "finch_long": 1, "aishell4_test36": 2, "speechio_musan": 3}
    manifest.sort(key=lambda r: order_rank.get(r["dataset"], 99))
    print(f"Loaded manifest: {len(manifest)} samples")

    bundle_root = Path(os.environ.get("ASR_V2_BUNDLE_ROOT", Path(__file__).resolve().parents[2]))
    g1_raw_cfg = json.loads((bundle_root / "config.json").read_text(encoding="utf-8"))
    cfg = AdaptiveASRConfig(
        model_id=str(qwen_dir),
        language=g1_raw_cfg["language"],
        split_threshold_sec=g1_raw_cfg["split_threshold_sec"],
        target_min_sec=g1_raw_cfg["target_min_sec"],
        target_max_sec=g1_raw_cfg["target_max_sec"],
        hard_max_sec=g1_raw_cfg["hard_max_sec"],
        min_tail_sec=g1_raw_cfg["min_tail_sec"],
        vad_min_silence_ms=g1_raw_cfg["vad_min_silence_ms"],
        max_ctx_chars=g1_raw_cfg["max_ctx_chars"],
        full_max_new_tokens=g1_raw_cfg["full_max_new_tokens"],
        seg_max_new_tokens=g1_raw_cfg["seg_max_new_tokens"],
    )

    qwen_model = load_qwen_model(
        model_id=str(qwen_dir),
        device_map="cuda:0",
        max_new_tokens=cfg.full_max_new_tokens,
        dtype=torch.float16,
    )
    vad_model = load_vad()

    # Warmup
    w0, _ = sf.read(str(bench_dir / manifest[0]["audio_path"]), dtype="float32")
    _ = transcribe_plain(w0, language=cfg.language, max_new_tokens=64, asr_model=qwen_model)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    out_a_path = WORKING / "qwen_a_per_sample.jsonl"
    out_b_path = WORKING / "qwen_b_per_sample.jsonl"

    gt35_idx = 0
    t_start = time.monotonic()
    counts = {"total": 0, "gt35": 0, "a_events": 0, "b_events": 0}

    with open(out_a_path, "w", encoding="utf-8") as fa, open(out_b_path, "w", encoding="utf-8") as fb:
        for i, rec in enumerate(manifest, start=1):
            wav_f32, sr = sf.read(str(bench_dir / rec["audio_path"]), dtype="float32")
            assert sr == 16000

            is_gt35 = rec["duration_s"] > cfg.split_threshold_sec
            if not is_gt35:
                res_a = transcribe_baseline(wav_f32, cfg=cfg, asr_model=qwen_model)
                m_a = eval_sample_metrics(rec["reference"], res_a["text"])
                row_a = {
                    **rec,
                    "scheme": "qwen_native",
                    "prediction": res_a["text"],
                    "latency_seconds": res_a["latency_seconds"],
                    "rtf": res_a["rtf"],
                    "model_calls": res_a["model_calls"],
                    "events": res_a["events"],
                    "segments": [],
                    "reused_from_a": False,
                    **m_a,
                }
                row_b = {**row_a, "scheme": "qwen_g1", "reused_from_a": True}
            else:
                counts["gt35"] += 1
                if gt35_idx % 2 == 0:
                    res_a = transcribe_baseline(wav_f32, cfg=cfg, asr_model=qwen_model)
                    res_b = transcribe_enhanced(wav_f32, cfg=cfg, asr_model=qwen_model, vad=vad_model)
                else:
                    res_b = transcribe_enhanced(wav_f32, cfg=cfg, asr_model=qwen_model, vad=vad_model)
                    res_a = transcribe_baseline(wav_f32, cfg=cfg, asr_model=qwen_model)
                gt35_idx += 1

                m_a = eval_sample_metrics(rec["reference"], res_a["text"])
                m_b = eval_sample_metrics(rec["reference"], res_b["text"])
                row_a = {
                    **rec,
                    "scheme": "qwen_native",
                    "prediction": res_a["text"],
                    "latency_seconds": res_a["latency_seconds"],
                    "rtf": res_a["rtf"],
                    "model_calls": res_a["model_calls"],
                    "events": res_a["events"],
                    "segments": [],
                    "reused_from_a": False,
                    **m_a,
                }
                row_b = {
                    **rec,
                    "scheme": "qwen_g1",
                    "prediction": res_b["text"],
                    "latency_seconds": res_b["latency_seconds"],
                    "rtf": res_b["rtf"],
                    "model_calls": res_b["model_calls"],
                    "events": res_b["events"],
                    "segments": res_b["segments"],
                    "reused_from_a": False,
                    **m_b,
                }

            counts["total"] += 1
            if row_a["events"]:
                counts["a_events"] += 1
            if row_b["events"]:
                counts["b_events"] += 1

            fa.write(json.dumps(row_a, ensure_ascii=False) + "\n")
            fb.write(json.dumps(row_b, ensure_ascii=False) + "\n")
            fa.flush()
            fb.flush()

            if i % 50 == 0 or i == len(manifest):
                elapsed_min = (time.monotonic() - t_start) / 60.0
                print(
                    f"[{i}/{len(manifest)}] elapsed={elapsed_min:.2f}m | gt35={counts['gt35']} | "
                    f"dataset={rec['dataset']}",
                    flush=True,
                )

    meta = {
        "gpu_name": torch.cuda.get_device_name(0),
        "wheel_report": wheel_report,
        "counts": counts,
        "total_wall_s": round(time.monotonic() - t_start, 2),
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 4),
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 4),
    }
    (WORKING / "qwen_eval_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Qwen Eval Meta:", json.dumps(meta, ensure_ascii=False, indent=2))
    print("ASR_QWEN_EVAL_V2_DONE")


if __name__ == "__main__":
    main()
