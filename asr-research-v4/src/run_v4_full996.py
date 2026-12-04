"""Wave 5 Grand Finale: Full 996-sample v2 Benchmark Verification of v4 Production Champions.

Evaluates ALL 996 frozen v2 samples (10,308.7s) on Tesla T4 with zero extrapolation:
1. hp_rms_092: Single-pass 80Hz High-Pass + RMS -20dBFS + 0.92x resample (inside G1 segments for >35s).
2. msle_hp_100_092: Batched 2-view Logit-Level Ensemble [hp_rms(1.00x), hp_rms(0.92x)] (inside G1 segments for >35s).
3. hp_rms_092_backctx: Stacks Zero-LLM Bidirectional Back-Context (re-decode Seg 0 using Seg 1+2 text + length guard) on >35s.
4. msle_hp_100_092_backctx: Stacks Zero-LLM Bidirectional Back-Context on >35s for msle_hp_100_092.

Also supports running the exact same 4 champion systems on all 84 independent unseen MagicData recordings
when run with stage == "final_holdout_84".
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import sys
import time
import zipfile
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def locate_independent_mounts(expected_hashes: dict[str, str]):
    found = {}
    for mpath in Path("/kaggle/input").rglob("independent_manifest.jsonl"):
        h = sha256_file(mpath)
        for name, exp_h in expected_hashes.items():
            if h == exp_h and name not in found:
                parent = mpath.parent
                zpath = parent / "independent_audio.zip"
                archive = zipfile.ZipFile(zpath) if zpath.is_file() else None
                wav_map = {w.name: w for w in parent.rglob("*.wav")} if archive is None else {}
                found[name] = {
                    "manifest_path": mpath,
                    "manifest": load_jsonl(mpath),
                    "archive": archive,
                    "wav_map": wav_map,
                }
    missing = set(expected_hashes) - set(found)
    if missing:
        raise RuntimeError(f"Missing independent mounts {missing}")
    return found


def main():
    run = json.loads((ROOT / "run.json").read_text(encoding="utf-8"))
    assert torch.cuda.is_available(), "GPU required"

    resources = json.loads((ROOT / "v2_resources.json").read_text(encoding="utf-8"))["frozen_resources"]
    prep = find_models_prepare_dir()
    model_dir = find_qwen_model_dir(prepare_dir=prep)
    wheel_names = {w.name for w in (prep / "wheels").glob("*.whl")}
    if wheel_names != set(resources["models_and_wheels"]["wheels"].keys()):
        raise RuntimeError(f"Wheel mismatch: got {len(wheel_names)}")
    wheel_report = install_offline_wheels(prep / "wheels")
    print("Offline packages installed:", wheel_report, flush=True)

    # Lazy imports AFTER installing frozen offline transformers/qwen_asr wheels
    import soundfile as sf
    from src.g1_adaptive import AdaptiveASRConfig, load_model, load_vad, segment_audio, transcribe_plain
    from src.logit_algorithms import MultiViewLogitFusionProcessor, rms_highpass, transcribe_batched_processor
    from src.metrics import eval_sample_metrics

    stage = run["stage"]
    ind_mounts = {}
    benchmark_dir = None
    manifest = []
    if stage == "final_holdout_84":
        ind_mounts = locate_independent_mounts(run["independent_manifests"])
        seen = set()
        for k in sorted(ind_mounts):
            for r in ind_mounts[k]["manifest"]:
                assert r["sample_id"] not in seen
                seen.add(r["sample_id"])
                r["_mount_key"] = k
                manifest.append(r)
    else:
        benchmark_dir = find_benchmark_dir()
        bench_manifest = benchmark_dir / "manifest.jsonl"
        if sha256_file(bench_manifest) != resources["benchmark_v2"]["manifest_sha256"]:
            raise RuntimeError("v2 manifest hash mismatch")
        manifest = load_jsonl(bench_manifest)
        for r in manifest:
            r["_mount_key"] = "v2"
    print(f"Loaded stage={stage}, n={len(manifest)}", flush=True)

    def load_audio(row: dict) -> np.ndarray:
        mk = row["_mount_key"]
        if mk == "v2":
            wav, sr = sf.read(benchmark_dir / row["audio_path"], dtype="float32")
        else:
            m = ind_mounts[mk]
            if m["archive"] is not None:
                wav, sr = sf.read(io.BytesIO(m["archive"].read(row["audio_path"])), dtype="float32")
            else:
                p = m["wav_map"].get(Path(row["audio_path"]).name, m["manifest_path"].parent / row["audio_path"])
                wav, sr = sf.read(p, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        assert sr == 16000
        return np.ascontiguousarray(wav, dtype=np.float32)

    config_raw = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg_keys = (
        "language", "split_threshold_sec", "target_min_sec", "target_max_sec", "hard_max_sec",
        "min_tail_sec", "vad_min_silence_ms", "max_ctx_chars", "full_max_new_tokens", "seg_max_new_tokens",
    )
    cfg = AdaptiveASRConfig(model_id=str(model_dir), **{k: config_raw[k] for k in cfg_keys})
    model = load_model(model_id=str(model_dir), device_map="cuda:0", max_new_tokens=cfg.full_max_new_tokens, dtype=torch.float16)
    vad = load_vad()

    # Warmup
    w0 = load_audio(manifest[0])[:48000]
    transcribe_plain(w0, language=cfg.language, max_new_tokens=64, asr_model=model)
    transcribe_batched_processor([w0, resample_slow(w0, 25, 23)], MultiViewLogitFusionProcessor("equal"), model, language=cfg.language, max_new_tokens=64)
    print("Warmup & batched sanity check OK!", flush=True)

    t0 = time.monotonic()
    with (WORKING / "per_sample.jsonl").open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(manifest):
            wav = load_audio(row)
            dur = len(wav) / 16000.0
            segs = segment_audio(wav, cfg=cfg, vad=vad)

            # Precompute views per segment
            use_raw = bool(run.get("raw_mode", False))
            if use_raw:
                seg_v100 = [s["audio"] for s in segs]
                seg_v092 = [resample_slow(w, 25, 23) for w in seg_v100]
                seg_v106 = [resample_slow(w, 15, 16) for w in seg_v100]
            else:
                seg_hp100 = [rms_highpass(s["audio"]) for s in segs]
                seg_hp092 = [resample_slow(w, 25, 23) for w in seg_hp100]
                seg_hp106 = [resample_slow(w, 15, 16) for w in seg_hp100] if run.get("include_092_106", False) else None

            choices = {}

            if use_raw:
                # --- Pure resample_092 (Single-Pass, no HP/RMS) ---
                torch.cuda.reset_peak_memory_stats()
                sync()
                t1 = time.perf_counter()
                r1_segs, r1_events = [], []
                prev = ""
                for si, sw in enumerate(seg_v092):
                    ctx = prev[-cfg.max_ctx_chars :] if prev else ""
                    max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
                    r = transcribe_plain(sw, context=ctx, language=cfg.language, max_new_tokens=max_tok, asr_model=model)
                    txt = r["text"].strip()
                    if r["hit_max_tokens"]:
                        r1_events.append({"seg": si, "type": "hit_max_tokens"})
                    r1_segs.append(txt)
                    prev = txt if (txt and not r["hit_max_tokens"]) else ""
                sync()
                r1_lat = time.perf_counter() - t1
                r1_vram = round(torch.cuda.max_memory_allocated() / (1 << 30), 4)
                choices["resample_092"] = {
                    "prediction": "".join(r1_segs), "latency_seconds": round(r1_lat, 4),
                    "gpu_peak_gib": r1_vram, "model_calls": len(segs), "events": r1_events,
                }
                if len(segs) >= 2:
                    rest = "".join(r1_segs[1:])[: cfg.max_ctx_chars]
                    sync()
                    tb = time.perf_counter()
                    r0 = transcribe_plain(seg_v092[0], context=rest, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens, asr_model=model)
                    sync()
                    tb_lat = time.perf_counter() - tb
                    s0_new, fb = guard_seg(r0["text"].strip(), r1_segs[0], bool(r0["hit_max_tokens"]))
                    choices["resample_092_backctx"] = {
                        "prediction": s0_new + "".join(r1_segs[1:]), "latency_seconds": round(r1_lat + tb_lat, 4),
                        "gpu_peak_gib": r1_vram, "model_calls": len(segs) + 1, "fallbacks": int(fb),
                    }
                else:
                    choices["resample_092_backctx"] = {**choices["resample_092"], "reused": "resample_092"}

                # --- Pure msle_092_106 ([0.92x, 1.067x]) + back_ctx_seg0 ---
                torch.cuda.reset_peak_memory_stats()
                sync()
                t2 = time.perf_counter()
                r2_segs, r2_events = [], []
                prev2 = ""
                for si in range(len(segs)):
                    ctx = prev2[-cfg.max_ctx_chars :] if prev2 else ""
                    max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
                    proc2 = MultiViewLogitFusionProcessor("equal")
                    r = transcribe_batched_processor([seg_v092[si], seg_v106[si]], proc2, model, context=ctx, language=cfg.language, max_new_tokens=max_tok)
                    txt = r["text"].strip()
                    if r["hit_max_tokens"]:
                        r2_events.append({"seg": si, "type": "hit_max_tokens"})
                    r2_segs.append(txt)
                    prev2 = txt if (txt and not r["hit_max_tokens"]) else ""
                sync()
                r2_lat = time.perf_counter() - t2
                r2_vram = round(torch.cuda.max_memory_allocated() / (1 << 30), 4)
                choices["msle_092_106"] = {
                    "prediction": "".join(r2_segs), "latency_seconds": round(r2_lat, 4),
                    "gpu_peak_gib": r2_vram, "model_calls": len(segs), "events": r2_events,
                }
                if len(segs) >= 2:
                    rest2 = "".join(r2_segs[1:])[: cfg.max_ctx_chars]
                    sync()
                    tb2 = time.perf_counter()
                    proc2_0 = MultiViewLogitFusionProcessor("equal")
                    r0_2 = transcribe_batched_processor([seg_v092[0], seg_v106[0]], proc2_0, model, context=rest2, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens)
                    sync()
                    tb2_lat = time.perf_counter() - tb2
                    s0_2, fb2 = guard_seg(r0_2["text"].strip(), r2_segs[0], bool(r0_2["hit_max_tokens"]))
                    choices["msle_092_106_backctx"] = {
                        "prediction": s0_2 + "".join(r2_segs[1:]), "latency_seconds": round(r2_lat + tb2_lat, 4),
                        "gpu_peak_gib": r2_vram, "model_calls": len(segs) + 1, "fallbacks": int(fb2),
                    }
                else:
                    choices["msle_092_106_backctx"] = {**choices["msle_092_106"], "reused": "msle_092_106"}

                ref = row["reference"]
                for ch in choices.values():
                    ch.update(eval_sample_metrics(ref, ch["prediction"]))
                clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
                fout.write(json.dumps({"sample": clean_row, "n_segments": len(segs), "choices": choices}, ensure_ascii=False) + "\n")
                fout.flush()
                if idx % 50 == 0 or idx + 1 == len(manifest):
                    print(f"[{stage}] {idx + 1}/{len(manifest)} done, elapsed {(time.monotonic()-t0)/60:.1f} min", flush=True)
                continue

            # --- Champion 1: hp_rms_092 (Single-Pass) + optional back_ctx_seg0 on >35s ---
            torch.cuda.reset_peak_memory_stats()
            sync()
            t1 = time.perf_counter()
            c1_segs, c1_events = [], []
            prev = ""
            for si, sw in enumerate(seg_hp092):
                ctx = prev[-cfg.max_ctx_chars :] if prev else ""
                max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
                r = transcribe_plain(sw, context=ctx, language=cfg.language, max_new_tokens=max_tok, asr_model=model)
                txt = r["text"].strip()
                if r["hit_max_tokens"]:
                    c1_events.append({"seg": si, "type": "hit_max_tokens"})
                c1_segs.append(txt)
                prev = txt if (txt and not r["hit_max_tokens"]) else ""
            sync()
            c1_lat = time.perf_counter() - t1
            c1_vram = round(torch.cuda.max_memory_allocated() / (1 << 30), 4)
            choices["hp_rms_092"] = {
                "prediction": "".join(c1_segs),
                "latency_seconds": round(c1_lat, 4),
                "gpu_peak_gib": c1_vram,
                "model_calls": len(segs),
                "events": c1_events,
            }

            if len(segs) >= 2:
                rest = "".join(c1_segs[1:])[: cfg.max_ctx_chars]
                sync()
                tb = time.perf_counter()
                r0 = transcribe_plain(seg_hp092[0], context=rest, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens, asr_model=model)
                sync()
                tb_lat = time.perf_counter() - tb
                s0_new, fb = guard_seg(r0["text"].strip(), c1_segs[0], bool(r0["hit_max_tokens"]))
                choices["hp_rms_092_backctx"] = {
                    "prediction": s0_new + "".join(c1_segs[1:]),
                    "latency_seconds": round(c1_lat + tb_lat, 4),
                    "gpu_peak_gib": c1_vram,
                    "model_calls": len(segs) + 1,
                    "fallbacks": int(fb),
                }
            else:
                choices["hp_rms_092_backctx"] = {**choices["hp_rms_092"], "reused": "hp_rms_092"}

            # --- Champion 2: msle_hp_100_092 (Batched 2-View Logit Ensemble) + optional back_ctx_seg0 ---
            torch.cuda.reset_peak_memory_stats()
            sync()
            t2 = time.perf_counter()
            c2_segs, c2_events = [], []
            prev2 = ""
            for si in range(len(segs)):
                ctx = prev2[-cfg.max_ctx_chars :] if prev2 else ""
                max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
                proc = MultiViewLogitFusionProcessor("equal")
                r = transcribe_batched_processor([seg_hp100[si], seg_hp092[si]], proc, model, context=ctx, language=cfg.language, max_new_tokens=max_tok)
                txt = r["text"].strip()
                if r["hit_max_tokens"]:
                    c2_events.append({"seg": si, "type": "hit_max_tokens"})
                c2_segs.append(txt)
                prev2 = txt if (txt and not r["hit_max_tokens"]) else ""
            sync()
            c2_lat = time.perf_counter() - t2
            c2_vram = round(torch.cuda.max_memory_allocated() / (1 << 30), 4)
            choices["msle_hp_100_092"] = {
                "prediction": "".join(c2_segs),
                "latency_seconds": round(c2_lat, 4),
                "gpu_peak_gib": c2_vram,
                "model_calls": len(segs),
                "events": c2_events,
            }

            if len(segs) >= 2:
                rest2 = "".join(c2_segs[1:])[: cfg.max_ctx_chars]
                sync()
                tb2 = time.perf_counter()
                proc0 = MultiViewLogitFusionProcessor("equal")
                r0_2 = transcribe_batched_processor([seg_hp100[0], seg_hp092[0]], proc0, model, context=rest2, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens)
                sync()
                tb2_lat = time.perf_counter() - tb2
                s0_2, fb2 = guard_seg(r0_2["text"].strip(), c2_segs[0], bool(r0_2["hit_max_tokens"]))
                choices["msle_hp_100_092_backctx"] = {
                    "prediction": s0_2 + "".join(c2_segs[1:]),
                    "latency_seconds": round(c2_lat + tb2_lat, 4),
                    "gpu_peak_gib": c2_vram,
                    "model_calls": len(segs) + 1,
                    "fallbacks": int(fb2),
                }
            else:
                choices["msle_hp_100_092_backctx"] = {**choices["msle_hp_100_092"], "reused": "msle_hp_100_092"}

            # --- Optional Champion 3: msle_hp_092_106 ([hp_rms(0.92x), hp_rms(1.067x)]) + back_ctx ---
            if seg_hp106 is not None:
                torch.cuda.reset_peak_memory_stats()
                sync()
                t3 = time.perf_counter()
                c3_segs, c3_events = [], []
                prev3 = ""
                for si in range(len(segs)):
                    ctx = prev3[-cfg.max_ctx_chars :] if prev3 else ""
                    max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
                    proc3 = MultiViewLogitFusionProcessor("equal")
                    r = transcribe_batched_processor([seg_hp092[si], seg_hp106[si]], proc3, model, context=ctx, language=cfg.language, max_new_tokens=max_tok)
                    txt = r["text"].strip()
                    if r["hit_max_tokens"]:
                        c3_events.append({"seg": si, "type": "hit_max_tokens"})
                    c3_segs.append(txt)
                    prev3 = txt if (txt and not r["hit_max_tokens"]) else ""
                sync()
                c3_lat = time.perf_counter() - t3
                c3_vram = round(torch.cuda.max_memory_allocated() / (1 << 30), 4)
                choices["msle_hp_092_106"] = {
                    "prediction": "".join(c3_segs),
                    "latency_seconds": round(c3_lat, 4),
                    "gpu_peak_gib": c3_vram,
                    "model_calls": len(segs),
                    "events": c3_events,
                }
                if len(segs) >= 2:
                    rest3 = "".join(c3_segs[1:])[: cfg.max_ctx_chars]
                    sync()
                    tb3 = time.perf_counter()
                    proc3_0 = MultiViewLogitFusionProcessor("equal")
                    r0_3 = transcribe_batched_processor([seg_hp092[0], seg_hp106[0]], proc3_0, model, context=rest3, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens)
                    sync()
                    tb3_lat = time.perf_counter() - tb3
                    s0_3, fb3 = guard_seg(r0_3["text"].strip(), c3_segs[0], bool(r0_3["hit_max_tokens"]))
                    choices["msle_hp_092_106_backctx"] = {
                        "prediction": s0_3 + "".join(c3_segs[1:]),
                        "latency_seconds": round(c3_lat + tb3_lat, 4),
                        "gpu_peak_gib": c3_vram,
                        "model_calls": len(segs) + 1,
                        "fallbacks": int(fb3),
                    }
                else:
                    choices["msle_hp_092_106_backctx"] = {**choices["msle_hp_092_106"], "reused": "msle_hp_092_106"}

            ref = row["reference"]
            for ch in choices.values():
                ch.update(eval_sample_metrics(ref, ch["prediction"]))

            clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
            fout.write(json.dumps({"sample": clean_row, "n_segments": len(segs), "choices": choices}, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 50 == 0 or idx + 1 == len(manifest):
                print(f"[{stage}] {idx + 1}/{len(manifest)} done, elapsed {(time.monotonic()-t0)/60:.1f} min", flush=True)

    meta = {
        "stage": stage, "n": len(manifest),
        "gpu": torch.cuda.get_device_name(0), "wall_seconds": round(time.monotonic() - t0, 2),
        "qwen_asr": importlib.metadata.version("qwen-asr"),
        "transformers": importlib.metadata.version("transformers"),
    }
    (WORKING / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for m in ind_mounts.values():
        if m["archive"] is not None:
            m["archive"].close()
    print("ASR_RESEARCH_V4_FULL996_DONE", flush=True)


if __name__ == "__main__":
    main()
