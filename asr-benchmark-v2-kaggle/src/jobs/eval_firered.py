"""Kaggle GPU job (enable_internet: false): Full evaluation for Scheme C (FireRedASR2-AED FP32)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import torch

from src.kaggle_paths import (
    find_benchmark_dir,
    find_models_prepare_dir,
    install_offline_wheels,
    load_jsonl,
)

WORKING = Path("/kaggle/working")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    bench_dir = find_benchmark_dir()
    prep_dir = find_models_prepare_dir()

    wheel_report = install_offline_wheels(prep_dir / "wheels")
    print("Offline wheels installed:", wheel_report)

    from src.firered_wrapper import load_firered_aed, read_wav_int16, transcribe_firered_batch
    from src.metrics import eval_sample_metrics

    manifest = load_jsonl(bench_dir / "manifest.jsonl")
    order_rank = {"finch_short": 0, "finch_long": 1, "aishell4_test36": 2, "speechio_musan": 3}
    manifest.sort(key=lambda r: order_rank.get(r["dataset"], 99))
    print(f"Loaded manifest: {len(manifest)} samples")

    fr_model = load_firered_aed(
        prep_dir / "fireredasr2s_repo",
        prep_dir / "firered_aed",
        use_gpu=True,
        use_half=False,
    )

    # Warmup
    sr0, w0 = read_wav_int16(bench_dir / manifest[0]["audio_path"])
    _ = transcribe_firered_batch(fr_model, ["warmup"], [(sr0, w0)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    out_c_path = WORKING / "firered_c_per_sample.jsonl"
    anomalies = {"missing_output": 0, "empty_output": 0, "truncation": 0, "exception": 0}
    t_start = time.monotonic()

    with open(out_c_path, "w", encoding="utf-8") as fc:
        for i, rec in enumerate(manifest, start=1):
            sid = rec["sample_id"]
            sr_i, wav_i16 = read_wav_int16(bench_dir / rec["audio_path"])
            res_c = transcribe_firered_batch(fr_model, [sid], [(sr_i, wav_i16)])[0]
            assert res_c["sample_id"] == sid, f"1:1 alignment mismatch: {res_c['sample_id']} != {sid}"

            for k in anomalies:
                if res_c.get(k):
                    anomalies[k] += 1

            m_c = eval_sample_metrics(rec["reference"], res_c["text"])
            row_c: Dict[str, Any] = {
                **rec,
                "scheme": "firered_aed",
                "prediction": res_c["text"],
                "confidence": res_c["confidence"],
                "latency_seconds": res_c["latency_seconds"],
                "rtf": round(res_c["latency_seconds"] / max(rec["duration_s"], 0.05), 4),
                "enc_len": res_c["enc_len"],
                "yseq_len": res_c["yseq_len"],
                "missing_output": res_c["missing_output"],
                "empty_output": res_c["empty_output"],
                "truncation": res_c["truncation"],
                "exception": res_c["exception"],
                "events": res_c["events"],
                **m_c,
            }
            fc.write(json.dumps(row_c, ensure_ascii=False) + "\n")
            fc.flush()

            if i % 50 == 0 or i == len(manifest):
                elapsed_min = (time.monotonic() - t_start) / 60.0
                print(
                    f"[{i}/{len(manifest)}] elapsed={elapsed_min:.2f}m | anomalies={anomalies} | "
                    f"dataset={rec['dataset']}",
                    flush=True,
                )

    meta = {
        "gpu_name": torch.cuda.get_device_name(0),
        "wheel_report": wheel_report,
        "total_samples": len(manifest),
        "anomalies": anomalies,
        "total_wall_s": round(time.monotonic() - t_start, 2),
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 4),
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 4),
    }
    (WORKING / "firered_eval_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("FireRed Eval Meta:", json.dumps(meta, ensure_ascii=False, indent=2))
    print("ASR_FIRERED_EVAL_V2_DONE")


if __name__ == "__main__":
    main()
