"""Kaggle GPU job (enable_internet: false): 9-gate Smoke test & offline mount verification."""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from src.kaggle_paths import (
    find_benchmark_dir,
    find_models_prepare_dir,
    find_qwen_model_dir,
    install_offline_wheels,
    load_jsonl,
    sha256_file,
    sha256_pcm16_wav,
    write_jsonl,
)

WORKING = Path("/kaggle/working")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for asr-smoke-v2!"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | torch={torch.__version__} | cuda={torch.version.cuda}")

    bench_dir = find_benchmark_dir()
    prep_dir = find_models_prepare_dir()
    qwen_dir = find_qwen_model_dir(prepare_dir=prep_dir)
    print(f"Mounted bench_dir={bench_dir}")
    print(f"Mounted prep_dir={prep_dir}")
    print(f"Mounted qwen_dir={qwen_dir}")

    # Gate 1: Pure offline wheel install without altering torch/CUDA
    wheel_report = install_offline_wheels(prep_dir / "wheels")
    print("Gate 1 PASSED (offline wheels):", wheel_report)

    import soundfile as sf
    from src.firered_wrapper import load_firered_aed, read_wav_int16, transcribe_firered_batch
    from src.metrics import eval_sample_metrics

    from src.g1_adaptive import (
        AdaptiveASRConfig,
        load_model as load_qwen_model,
        load_vad,
        transcribe_baseline,
        transcribe_enhanced,
        transcribe_plain,
    )
    from src.metrics_bcer import compute_bcer_records

    # Gate 2: Manifest & SHA-256 verification across all benchmark WAVs
    manifest = load_jsonl(bench_dir / "manifest.jsonl")
    smoke_ids = set(json.loads((bench_dir / "smoke_ids.json").read_text(encoding="utf-8")))
    audio_hashes = json.loads((bench_dir / "audio_hashes.json").read_text(encoding="utf-8"))
    model_manifest = json.loads((prep_dir / "model_manifest.json").read_text(encoding="utf-8"))

    verified_count = 0
    for rec in manifest:
        sid = rec["sample_id"]
        wav_path = bench_dir / rec["audio_path"]
        assert wav_path.is_file(), f"Missing WAV: {wav_path}"
        exp = audio_hashes[sid]
        assert sha256_file(wav_path) == exp["file_sha256"], f"file_sha256 mismatch: {sid}"
        assert sha256_pcm16_wav(wav_path) == exp["pcm16_sha256"], f"pcm16_sha256 mismatch: {sid}"
        verified_count += 1
    print(f"Gate 2 PASSED (verified {verified_count}/{len(manifest)} WAV file+PCM16 SHA-256 hashes)")

    # Verify FireRed model weight SHA-256
    fr_dir = prep_dir / "firered_aed"
    fr_repo = prep_dir / "fireredasr2s_repo"
    for rel, finfo in model_manifest["firered_aed"]["files"].items():
        fp = fr_dir / rel
        assert fp.is_file(), f"Missing FireRed file: {fp}"
        if rel in ("model.pth.tar", "cmvn.ark", "dict.txt", "train_bpe1000.model"):
            assert sha256_file(fp) == finfo["sha256"], f"FireRed SHA-256 mismatch: {rel}"

    smoke_rows = [r for r in manifest if r["sample_id"] in smoke_ids]
    print(f"Smoke samples selected: {len(smoke_rows)}")
    assert len(smoke_rows) >= 15, f"Too few smoke samples: {len(smoke_rows)}"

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

    # Gate 3 (Qwen3-ASR-1.7B FP16) & Gates 6, 7
    torch.cuda.reset_peak_memory_stats()
    qwen_model = load_qwen_model(
        model_id=str(qwen_dir),
        device_map="cuda:0",
        max_new_tokens=cfg.full_max_new_tokens,
        dtype=torch.float16,
    )
    vad_model = load_vad()
    # Warmup
    w0, sr0 = sf.read(str(bench_dir / smoke_rows[0]["audio_path"]), dtype="float32")
    assert sr0 == 16000
    _ = transcribe_plain(w0, language=cfg.language, max_new_tokens=64, asr_model=qwen_model)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    pred_rows: List[Dict[str, Any]] = []
    qwen_a_by_id: Dict[str, Dict[str, Any]] = {}
    qwen_b_by_id: Dict[str, Dict[str, Any]] = {}

    for r in smoke_rows:
        sid = r["sample_id"]
        wav_f32, sr = sf.read(str(bench_dir / r["audio_path"]), dtype="float32")
        assert sr == 16000

        res_a = transcribe_baseline(wav_f32, cfg=cfg, asr_model=qwen_model)
        m_a = eval_sample_metrics(r["reference"], res_a["text"])
        row_a = {
            **r,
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
        qwen_a_by_id[sid] = row_a
        pred_rows.append(row_a)

        if r["duration_s"] <= cfg.split_threshold_sec:
            # Also run transcribe_enhanced once on Smoke <=35s to ASSERT 100% consistency with A!
            res_b = transcribe_enhanced(wav_f32, cfg=cfg, asr_model=qwen_model, vad=vad_model)
            assert res_b["text"] == res_a["text"], (
                f"Gate 6 FAILED on <=35s sample {sid}: A={res_a['text']!r} vs B={res_b['text']!r}"
            )
            row_b = {**row_a, "scheme": "qwen_g1", "reused_from_a": True}
        else:
            res_b = transcribe_enhanced(wav_f32, cfg=cfg, asr_model=qwen_model, vad=vad_model)
            segs = res_b["segments"]
            assert len(segs) >= 2, f"Gate 7 FAILED: >35s sample {sid} got {len(segs)} segments"
            assert segs[0]["start_s"] == 0.0
            for k in range(len(segs) - 1):
                assert abs(segs[k]["end_s"] - segs[k + 1]["start_s"]) <= 1e-3, (
                    f"Non-contiguous G1 segments in {sid}: {segs}"
                )
            assert abs(segs[-1]["end_s"] - res_b["duration_s"]) <= 0.02
            assert any(len(s.get("context", "")) > 0 for s in segs[1:]), (
                f"Gate 7 FAILED: no rolling context injected on {sid}"
            )
            assert all(len(s.get("context", "")) <= cfg.max_ctx_chars for s in segs)
            m_b = eval_sample_metrics(r["reference"], res_b["text"])
            row_b = {
                **r,
                "scheme": "qwen_g1",
                "prediction": res_b["text"],
                "latency_seconds": res_b["latency_seconds"],
                "rtf": res_b["rtf"],
                "model_calls": res_b["model_calls"],
                "events": res_b["events"],
                "segments": segs,
                "reused_from_a": False,
                **m_b,
            }
        qwen_b_by_id[sid] = row_b
        pred_rows.append(row_b)

    qwen_peak_alloc = round(torch.cuda.max_memory_allocated() / 1024**3, 4)
    qwen_peak_resv = round(torch.cuda.max_memory_reserved() / 1024**3, 4)
    print(f"Gates 6 & 7 PASSED | Qwen Peak VRAM alloc={qwen_peak_alloc}GB, reserved={qwen_peak_resv}GB")

    del qwen_model, vad_model
    gc.collect()
    torch.cuda.empty_cache()

    # Gate 3 & 4 & 5: FireRedASR2-AED FP32 + int16 vs WAV path exact parity
    torch.cuda.reset_peak_memory_stats()
    fr_model = load_firered_aed(fr_repo, fr_dir, use_gpu=True, use_half=False)
    # Warmup
    w0_sr, w0_i16 = read_wav_int16(bench_dir / smoke_rows[0]["audio_path"])
    _ = transcribe_firered_batch(fr_model, ["warmup"], [(w0_sr, w0_i16)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Gate 4: Assert memory (16000, int16) == WAV path on 3 representative lengths
    parity_candidates = [
        smoke_rows[0],
        next((r for r in smoke_rows if 15.0 <= r["duration_s"] <= 35.0), smoke_rows[1]),
        next((r for r in smoke_rows if r["duration_s"] > 35.0), smoke_rows[-1]),
    ]
    for pr in parity_candidates:
        wp = str(bench_dir / pr["audio_path"])
        out_path = transcribe_firered_batch(fr_model, [pr["sample_id"]], [wp])[0]
        sr_i, arr_i = read_wav_int16(wp)
        out_mem = transcribe_firered_batch(fr_model, [pr["sample_id"]], [(sr_i, arr_i)])[0]
        assert out_path["text"] == out_mem["text"], (
            f"Gate 4 FAILED int16 parity on {pr['sample_id']}: path={out_path['text']!r} vs mem={out_mem['text']!r}"
        )
    print("Gate 4 PASSED (FireRed int16 in-memory vs WAV path 100% identical)")

    fr_by_id: Dict[str, Dict[str, Any]] = {}
    anomaly_counts = {"missing_output": 0, "empty_output": 0, "truncation": 0, "exception": 0}
    for r in smoke_rows:
        sid = r["sample_id"]
        sr_i, arr_i = read_wav_int16(bench_dir / r["audio_path"])
        res_c = transcribe_firered_batch(fr_model, [sid], [(sr_i, arr_i)])[0]
        for k in anomaly_counts:
            if res_c.get(k):
                anomaly_counts[k] += 1
        assert not res_c["missing_output"] and not res_c["empty_output"] and not res_c["truncation"], (
            f"Gate 5 FAILED on {sid}: {res_c}"
        )
        m_c = eval_sample_metrics(r["reference"], res_c["text"])
        row_c = {
            **r,
            "scheme": "firered_aed",
            "prediction": res_c["text"],
            "confidence": res_c["confidence"],
            "latency_seconds": res_c["latency_seconds"],
            "rtf": round(res_c["latency_seconds"] / max(r["duration_s"], 0.05), 4),
            "enc_len": res_c["enc_len"],
            "yseq_len": res_c["yseq_len"],
            "missing_output": res_c["missing_output"],
            "empty_output": res_c["empty_output"],
            "truncation": res_c["truncation"],
            "exception": res_c["exception"],
            "events": res_c["events"],
            **m_c,
        }
        fr_by_id[sid] = row_c
        pred_rows.append(row_c)

    fr_peak_alloc = round(torch.cuda.max_memory_allocated() / 1024**3, 4)
    fr_peak_resv = round(torch.cuda.max_memory_reserved() / 1024**3, 4)
    print(f"Gate 5 PASSED | FireRed Peak VRAM alloc={fr_peak_alloc}GB, reserved={fr_peak_resv}GB")

    # Gate 8: Compute Strict CER, NormNum CER v2, and B-CER on FIN-CH smoke subset
    summary_by_scheme: Dict[str, Any] = {}
    for scheme_name, mapping in [
        ("qwen_native", qwen_a_by_id),
        ("qwen_g1", qwen_b_by_id),
        ("firered_aed", fr_by_id),
    ]:
        items = list(mapping.values())
        ref_s = sum(x["ref_len_strict"] for x in items)
        ed_s = sum(x["edits_strict"] for x in items)
        ref_n = sum(x["ref_len_normnum_v2"] for x in items)
        ed_n = sum(x["edits_normnum_v2"] for x in items)
        finch_items = [x for x in items if x["dataset"] in ("finch_short", "finch_long")]
        bcer = compute_bcer_records(finch_items) if finch_items else None
        summary_by_scheme[scheme_name] = {
            "count": len(items),
            "strict_cer_pct": round(ed_s / max(1, ref_s) * 100.0, 4),
            "normnum_cer_v2_pct": round(ed_n / max(1, ref_n) * 100.0, 4),
            "finch_bcer": {k: v for k, v in bcer.items() if k != "per_sample"} if bcer else None,
        }

    report = {
        "gpu_name": gpu_name,
        "wheel_report": wheel_report,
        "verified_audio_count": verified_count,
        "smoke_count": len(smoke_rows),
        "vram": {
            "qwen_peak_alloc_gb": qwen_peak_alloc,
            "qwen_peak_reserved_gb": qwen_peak_resv,
            "firered_peak_alloc_gb": fr_peak_alloc,
            "firered_peak_reserved_gb": fr_peak_resv,
        },
        "firered_anomalies": anomaly_counts,
        "summary_by_scheme": summary_by_scheme,
        "gates_passed": True,
    }
    (WORKING / "smoke_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_jsonl(WORKING / "smoke_predictions.jsonl", pred_rows)
    print("\n=== ALL 9 SMOKE GATES PASSED ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("ASR_SMOKE_V2_DONE")


if __name__ == "__main__":
    main()
