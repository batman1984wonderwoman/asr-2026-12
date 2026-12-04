"""Kaggle GPU job (enable_internet: false): Special experiments (RMS Normalization & Batch Throughput)."""

from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from src.kaggle_paths import (
    find_benchmark_dir,
    find_models_prepare_dir,
    find_qwen_model_dir,
    install_offline_wheels,
    load_jsonl,
    write_jsonl,
)

WORKING = Path("/kaggle/working")


def calc_dbfs(wav: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(wav.astype(np.float64))) + 1e-12))
    return round(20.0 * np.log10(rms), 2)


def rms_normalize(wav: np.ndarray, target_dbfs: float = -20.0, peak_limit: float = 0.98) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(wav.astype(np.float64))) + 1e-12))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    out = wav * (target_rms / rms)
    peak = float(np.max(np.abs(out)) + 1e-12)
    if peak > peak_limit:
        out = out * (peak_limit / peak)
    return np.ascontiguousarray(out, dtype=np.float32)


def select_rms_parents(
    manifest: List[Dict[str, Any]],
    excluded_ids: set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Select 15 normal-volume and 15 natural low-volume original samples, excluding P1 samples."""
    rng = random.Random(2026)
    eligible = [
        r for r in manifest
        if r["condition"] == "original"
        and r["sample_id"] not in excluded_ids
        and r["parent_sample_id"] not in excluded_ids
        and r["duration_s"] <= 35.0
    ]
    # Natural low-volume: 15 lowest dBFS eligible samples
    sorted_low = sorted(eligible, key=lambda r: (r["dbfs"], r["sample_id"]))
    natural_low_15 = sorted_low[:15]
    low_ids = {r["sample_id"] for r in natural_low_15}

    # Normal-volume: 15 samples with -24.0 <= dbfs <= -16.0 (or >= -24.0)
    normal_pool = [
        r for r in eligible
        if r["sample_id"] not in low_ids and r["dbfs"] >= -24.0
    ]
    rng.shuffle(normal_pool)
    normal_15 = normal_pool[:15]
    assert len(natural_low_15) == 15 and len(normal_15) == 15
    return normal_15, natural_low_15


def select_batch_32(manifest: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Select 32 representative samples across short (12), mid (10), and long (10) durations."""
    rng = random.Random(2026)
    orig = [r for r in manifest if r["condition"] == "original"]
    short = [r for r in orig if r["duration_s"] < 15.0]
    mid = [r for r in orig if 15.0 <= r["duration_s"] <= 35.0]
    long_ = [r for r in orig if r["duration_s"] > 35.0]
    chosen = rng.sample(short, 12) + rng.sample(mid, 10) + rng.sample(long_, min(10, len(long_)))
    while len(chosen) < 32:
        for r in orig:
            if r not in chosen:
                chosen.append(r)
                break
    return chosen


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    bench_dir = find_benchmark_dir()
    prep_dir = find_models_prepare_dir()
    qwen_dir = find_qwen_model_dir(prepare_dir=prep_dir)

    wheel_report = install_offline_wheels(prep_dir / "wheels")
    print("Offline wheels installed:", wheel_report)

    import soundfile as sf
    from src.firered_wrapper import (
        float32_to_int16,
        load_firered_aed,
        read_wav_int16,
        transcribe_firered_batch,
    )
    from src.metrics import eval_sample_metrics
    from src.g1_adaptive import load_model as load_qwen_model, transcribe_plain

    manifest = load_jsonl(bench_dir / "manifest.jsonl")
    ds_summary = json.loads((bench_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    excluded_ids = set(ds_summary["speechio_anchor_check"]["p1_excluded_parent_ids"])
    print(f"Explicitly excluding {len(excluded_ids)} P1 parent IDs: {sorted(excluded_ids)}")

    normal_15, low_15 = select_rms_parents(manifest, excluded_ids)
    rms_parents = [
        {**r, "rms_group": "normal_vol"} for r in normal_15
    ] + [
        {**r, "rms_group": "natural_low_vol"} for r in low_15
    ]
    batch_32 = select_batch_32(manifest)
    print(f"RMS parents: {len(rms_parents)} (15 normal + 15 natural low), Batch set: {len(batch_32)}")

    # Precompute RMS variants & timings in memory
    rms_items: List[Dict[str, Any]] = []
    for r in rms_parents:
        wav, sr = sf.read(str(bench_dir / r["audio_path"]), dtype="float32")
        assert sr == 16000
        orig_dbfs = calc_dbfs(wav)

        # Variant 1: original + RMS(-20dBFS)
        t0 = time.perf_counter()
        wav_orig_norm = rms_normalize(wav, target_dbfs=-20.0, peak_limit=0.98)
        fe_orig_ms = (time.perf_counter() - t0) * 1000.0
        norm_orig_dbfs = calc_dbfs(wav_orig_norm)

        # Variant 2: -25dB attenuated
        wav_att = np.ascontiguousarray(wav * (10.0 ** (-25.0 / 20.0)), dtype=np.float32)
        att_dbfs = calc_dbfs(wav_att)

        # Variant 3: -25dB attenuated + RMS(-20dBFS)
        t0 = time.perf_counter()
        wav_att_norm = rms_normalize(wav_att, target_dbfs=-20.0, peak_limit=0.98)
        fe_att_ms = (time.perf_counter() - t0) * 1000.0
        norm_att_dbfs = calc_dbfs(wav_att_norm)

        rms_items.append({
            "meta": r,
            "wav_orig_raw": wav,
            "wav_orig_norm": wav_orig_norm,
            "wav_att_raw": wav_att,
            "wav_att_norm": wav_att_norm,
            "orig_dbfs": orig_dbfs,
            "norm_orig_dbfs": norm_orig_dbfs,
            "att_dbfs": att_dbfs,
            "norm_att_dbfs": norm_att_dbfs,
            "fe_orig_ms": round(fe_orig_ms, 3),
            "fe_att_ms": round(fe_att_ms, 3),
        })

    rms_results: List[Dict[str, Any]] = []
    batch_results: List[Dict[str, Any]] = []

    # ================= PART A: Qwen3-ASR-1.7B (FP16) =================
    qwen_model = load_qwen_model(
        model_id=str(qwen_dir),
        device_map="cuda:0",
        max_new_tokens=768,
        dtype=torch.float16,
    )
    w0, _ = sf.read(str(bench_dir / rms_parents[0]["audio_path"]), dtype="float32")
    _ = transcribe_plain(w0, language="Chinese", max_new_tokens=64, asr_model=qwen_model)
    torch.cuda.synchronize()

    # A1: Qwen RMS experiment
    for item in rms_items:
        r = item["meta"]
        variants = [
            ("original", "raw", item["wav_orig_raw"], item["orig_dbfs"], item["orig_dbfs"], 0.0),
            ("original", "rms_norm", item["wav_orig_norm"], item["orig_dbfs"], item["norm_orig_dbfs"], item["fe_orig_ms"]),
            ("att_25db", "raw", item["wav_att_raw"], item["att_dbfs"], item["att_dbfs"], 0.0),
            ("att_25db", "rms_norm", item["wav_att_norm"], item["att_dbfs"], item["norm_att_dbfs"], item["fe_att_ms"]),
        ]
        for vol_cond, fe_mode, wav_arr, in_db, out_db, fe_ms in variants:
            res = transcribe_plain(wav_arr, context="", language="Chinese", max_new_tokens=768, asr_model=qwen_model)
            m = eval_sample_metrics(r["reference"], res["text"])
            rms_results.append({
                "model": "qwen_native",
                "sample_id": r["sample_id"],
                "dataset": r["dataset"],
                "rms_group": r["rms_group"],
                "vol_condition": vol_cond,
                "frontend": fe_mode,
                "input_dbfs": in_db,
                "output_dbfs": out_db,
                "gain_db": round(out_db - in_db, 2),
                "fe_ms": fe_ms,
                "duration_s": r["duration_s"],
                "asr_latency_s": res["elapsed_s"],
                "prediction": res["text"],
                "reference": r["reference"],
                **m,
            })

    # A2: Qwen Batch throughput (batch_size = 1, 4, 8)
    batch_wavs_f32 = [sf.read(str(bench_dir / r["audio_path"]), dtype="float32")[0] for r in batch_32]
    total_batch_audio_s = sum(r["duration_s"] for r in batch_32)
    for bs in (1, 4, 8):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        preds: List[str] = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for start in range(0, len(batch_32), bs):
            chunk = [(w, 16000) for w in batch_wavs_f32[start : start + bs]]
            outs = qwen_model.transcribe(audio=chunk, language=["Chinese"] * len(chunk))
            preds.extend(o.text.strip() for o in outs)
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        peak_alloc = round(torch.cuda.max_memory_allocated() / 1024**3, 4)
        peak_resv = round(torch.cuda.max_memory_reserved() / 1024**3, 4)
        tot_ref_s = tot_ed_s = tot_ref_n = tot_ed_n = 0
        for r, pred in zip(batch_32, preds):
            m = eval_sample_metrics(r["reference"], pred)
            tot_ref_s += m["ref_len_strict"]
            tot_ed_s += m["edits_strict"]
            tot_ref_n += m["ref_len_normnum_v2"]
            tot_ed_n += m["edits_normnum_v2"]
        batch_results.append({
            "model": "qwen_native",
            "batch_size": bs,
            "n_samples": len(batch_32),
            "total_audio_s": round(total_batch_audio_s, 2),
            "total_wall_s": round(wall_s, 4),
            "throughput_x": round(total_batch_audio_s / wall_s, 3),
            "rtf": round(wall_s / total_batch_audio_s, 4),
            "mean_equiv_latency_s": round(wall_s / len(batch_32), 4),
            "peak_vram_allocated_gb": peak_alloc,
            "peak_vram_reserved_gb": peak_resv,
            "strict_cer_pct": round(tot_ed_s / max(1, tot_ref_s) * 100.0, 4),
            "normnum_cer_v2_pct": round(tot_ed_n / max(1, tot_ref_n) * 100.0, 4),
            "anomalies": 0,
        })
        print(f"[Qwen Batch={bs}] wall={wall_s:.2f}s | throughput={total_batch_audio_s/wall_s:.2f}x | VRAM={peak_alloc}GB")

    del qwen_model
    gc.collect()
    torch.cuda.empty_cache()

    # ================= PART B: FireRedASR2-AED (FP32) =================
    fr_model = load_firered_aed(
        prep_dir / "fireredasr2s_repo",
        prep_dir / "firered_aed",
        use_gpu=True,
        use_half=False,
    )
    sr0, w0_i16 = read_wav_int16(bench_dir / rms_parents[0]["audio_path"])
    _ = transcribe_firered_batch(fr_model, ["warmup"], [(sr0, w0_i16)])
    torch.cuda.synchronize()

    # B1: FireRed RMS experiment
    for item in rms_items:
        r = item["meta"]
        variants = [
            ("original", "raw", item["wav_orig_raw"], item["orig_dbfs"], item["orig_dbfs"], 0.0),
            ("original", "rms_norm", item["wav_orig_norm"], item["orig_dbfs"], item["norm_orig_dbfs"], item["fe_orig_ms"]),
            ("att_25db", "raw", item["wav_att_raw"], item["att_dbfs"], item["att_dbfs"], 0.0),
            ("att_25db", "rms_norm", item["wav_att_norm"], item["att_dbfs"], item["norm_att_dbfs"], item["fe_att_ms"]),
        ]
        for vol_cond, fe_mode, wav_arr, in_db, out_db, fe_ms in variants:
            i16 = float32_to_int16(wav_arr)
            res = transcribe_firered_batch(fr_model, [r["sample_id"]], [(16000, i16)])[0]
            m = eval_sample_metrics(r["reference"], res["text"])
            rms_results.append({
                "model": "firered_aed",
                "sample_id": r["sample_id"],
                "dataset": r["dataset"],
                "rms_group": r["rms_group"],
                "vol_condition": vol_cond,
                "frontend": fe_mode,
                "input_dbfs": in_db,
                "output_dbfs": out_db,
                "gain_db": round(out_db - in_db, 2),
                "fe_ms": fe_ms,
                "duration_s": r["duration_s"],
                "asr_latency_s": res["latency_seconds"],
                "empty_output": res["empty_output"],
                "missing_output": res["missing_output"],
                "prediction": res["text"],
                "reference": r["reference"],
                **m,
            })

    # B2: FireRed Batch throughput (batch_size = 1, 4, 8)
    batch_wavs_i16 = [read_wav_int16(bench_dir / r["audio_path"]) for r in batch_32]
    for bs in (1, 4, 8):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        aligned_all: List[Dict[str, Any]] = []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for start in range(0, len(batch_32), bs):
            chunk_sids = [r["sample_id"] for r in batch_32[start : start + bs]]
            chunk_inputs = batch_wavs_i16[start : start + bs]
            aligned_all.extend(transcribe_firered_batch(fr_model, chunk_sids, chunk_inputs))
        torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        peak_alloc = round(torch.cuda.max_memory_allocated() / 1024**3, 4)
        peak_resv = round(torch.cuda.max_memory_reserved() / 1024**3, 4)

        tot_ref_s = tot_ed_s = tot_ref_n = tot_ed_n = anom = 0
        for r, res in zip(batch_32, aligned_all):
            assert res["sample_id"] == r["sample_id"]
            if res["missing_output"] or res["empty_output"] or res["truncation"] or res["exception"]:
                anom += 1
            m = eval_sample_metrics(r["reference"], res["text"])
            tot_ref_s += m["ref_len_strict"]
            tot_ed_s += m["edits_strict"]
            tot_ref_n += m["ref_len_normnum_v2"]
            tot_ed_n += m["edits_normnum_v2"]

        batch_results.append({
            "model": "firered_aed",
            "batch_size": bs,
            "n_samples": len(batch_32),
            "total_audio_s": round(total_batch_audio_s, 2),
            "total_wall_s": round(wall_s, 4),
            "throughput_x": round(total_batch_audio_s / wall_s, 3),
            "rtf": round(wall_s / total_batch_audio_s, 4),
            "mean_equiv_latency_s": round(wall_s / len(batch_32), 4),
            "peak_vram_allocated_gb": peak_alloc,
            "peak_vram_reserved_gb": peak_resv,
            "strict_cer_pct": round(tot_ed_s / max(1, tot_ref_s) * 100.0, 4),
            "normnum_cer_v2_pct": round(tot_ed_n / max(1, tot_ref_n) * 100.0, 4),
            "anomalies": anom,
        })
        print(f"[FireRed Batch={bs}] wall={wall_s:.2f}s | throughput={total_batch_audio_s/wall_s:.2f}x | VRAM={peak_alloc}GB")

    write_jsonl(WORKING / "special_rms_details.jsonl", rms_results)
    (WORKING / "special_batch_results.json").write_text(
        json.dumps(batch_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (WORKING / "special_selection_meta.json").write_text(
        json.dumps(
            {
                "excluded_p1_parent_ids": sorted(excluded_ids),
                "rms_parent_ids": [r["sample_id"] for r in rms_parents],
                "batch_32_ids": [r["sample_id"] for r in batch_32],
                "wheel_report": wheel_report,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print("ASR_SPECIAL_V2_DONE")


if __name__ == "__main__":
    main()
