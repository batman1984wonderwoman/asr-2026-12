"""Wave 2 Kaggle GPU runner: Multi-View Logit Ensembles, Contrastive Decoding, Bidirectional Speed & Frontend Polish."""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WORKING = Path("/kaggle/working")
sys.path.insert(0, str(ROOT))

from src.audio_ops import extract_acoustic_features, resample_slow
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
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure(fn):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        sync()
    t0 = time.perf_counter()
    res = fn()
    sync()
    res["latency_seconds"] = round(time.perf_counter() - t0, 4)
    if torch.cuda.is_available():
        res["gpu_peak_gib"] = round(torch.cuda.max_memory_allocated() / (1 << 30), 4)
        res["gpu_reserved_gib"] = round(torch.cuda.max_memory_reserved() / (1 << 30), 4)
    return res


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

    import soundfile as sf
    from silero_vad import get_speech_timestamps
    from src.logit_algorithms import (
        EntropyGatedACDProcessor,
        MultiViewLogitFusionProcessor,
        make_muffled_null,
        rms_highpass,
        transcribe_batched_processor,
    )
    from src.g1_adaptive import (
        AdaptiveASRConfig,
        load_model,
        load_vad,
        segment_audio,
        transcribe_enhanced,
        transcribe_plain,
    )
    from src.metrics import eval_sample_metrics

    stage = run["stage"]
    methods = run["methods"]

    ind_mounts = {}
    benchmark_dir = None
    manifest = []
    if stage == "wave2_holdout":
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
        all_v2 = load_jsonl(bench_manifest)
        selected_ids = set(json.loads((ROOT / "sample_ids.json").read_text(encoding="utf-8")))
        manifest = [r for r in all_v2 if r["sample_id"] in selected_ids]
        for r in manifest:
            r["_mount_key"] = "v2"
    print(f"Loaded stage={stage}, n={len(manifest)}, methods={methods}", flush=True)

    def load_audio(row: dict) -> np.ndarray:
        mk = row["_mount_key"]
        if mk == "v2":
            wav, sr = sf.read(benchmark_dir / row["audio_path"], dtype="float32")
        else:
            m = ind_mounts[mk]
            if m["archive"] is not None:
                payload = m["archive"].read(row["audio_path"])
                wav, sr = sf.read(io.BytesIO(payload), dtype="float32")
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

    # Warmup + batched LogitsProcessor sanity check on short slice
    w0 = load_audio(manifest[0])[:48000]
    transcribe_plain(w0, language=cfg.language, max_new_tokens=64, asr_model=model)
    test_proc = MultiViewLogitFusionProcessor("entropy", gamma=2.0)
    test_out = transcribe_batched_processor([w0, resample_slow(w0, 25, 23)], test_proc, model, language=cfg.language, max_new_tokens=64)
    print(f"Wave2 batched self-check OK! text={test_out['text']!r}, steps={test_proc.step_count}, weights={test_proc.mean_weights()}", flush=True)

    def run_g1_single(segs, transform_fn):
        texts, events = [], []
        prev_text = ""
        audio_s = 0.0
        for seg in segs:
            sw = transform_fn(seg["audio"])
            audio_s += len(sw) / 16000.0
            ctx = prev_text[-cfg.max_ctx_chars :] if prev_text else ""
            max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
            res = transcribe_plain(sw, context=ctx, language=cfg.language, max_new_tokens=max_tok, asr_model=model)
            t_out = res["text"].strip()
            if res["hit_max_tokens"]:
                events.append({"seg": seg["index"], "type": "hit_max_tokens"})
            texts.append(t_out)
            prev_text = t_out if (t_out and not res["hit_max_tokens"]) else ""
        return {"prediction": "".join(texts), "model_calls": len(segs), "audio_processed_s": round(audio_s, 4), "events": events}

    def run_g1_batched(segs, views_fn, proc_factory):
        texts, events = [], []
        prev_text = ""
        audio_s = 0.0
        diag_list = []
        for seg in segs:
            views = views_fn(seg["audio"])
            proc = proc_factory()
            ctx = prev_text[-cfg.max_ctx_chars :] if prev_text else ""
            max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
            res = transcribe_batched_processor(views, proc, model, context=ctx, language=cfg.language, max_new_tokens=max_tok)
            t_out = res["text"].strip()
            audio_s += res["audio_processed_s"]
            if res["hit_max_tokens"]:
                events.append({"seg": seg["index"], "type": "hit_max_tokens"})
            texts.append(t_out)
            prev_text = t_out if (t_out and not res["hit_max_tokens"]) else ""
            if hasattr(proc, "mean_weights"):
                diag_list.append(proc.mean_weights())
            elif hasattr(proc, "flips"):
                diag_list.append({"steps": proc.total_steps, "active": proc.active_steps, "flips": proc.flips})
        return {
            "prediction": "".join(texts),
            "model_calls": len(segs),
            "audio_processed_s": round(audio_s, 4),
            "events": events,
            "diag": diag_list,
        }

    t0 = time.monotonic()
    feature_errors = {}
    with (WORKING / "per_sample.jsonl").open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(manifest):
            wav = load_audio(row)
            dur = len(wav) / 16000.0
            vad_ts = get_speech_timestamps(torch.from_numpy(wav), vad, sampling_rate=16000)
            speech_ratio = sum(t["end"] - t["start"] for t in vad_ts) / max(len(wav), 1)
            acoustic = extract_acoustic_features(wav, sr=16000, speech_ratio=speech_ratio)
            segs = segment_audio(wav, cfg=cfg, vad=vad)

            choices = {}
            run_order = list(methods) if idx % 2 == 0 else list(reversed(methods))
            for m in run_order:
                if m in feature_errors:
                    continue
                try:
                    if m == "g1":
                        def _g1():
                            r = transcribe_enhanced(wav, cfg=cfg, asr_model=model, vad=vad)
                            r["prediction"] = r.pop("text")
                            r["audio_processed_s"] = round(dur, 4)
                            return r
                        choices[m] = measure(_g1)
                    elif m == "resample_092":
                        choices[m] = measure(lambda: run_g1_single(segs, lambda w: resample_slow(w, 25, 23)))
                    elif m == "resample_095":
                        choices[m] = measure(lambda: run_g1_single(segs, lambda w: resample_slow(w, 20, 19)))
                    elif m == "resample_104":
                        choices[m] = measure(lambda: run_g1_single(segs, lambda w: resample_slow(w, 24, 25)))
                    elif m == "resample_106":
                        choices[m] = measure(lambda: run_g1_single(segs, lambda w: resample_slow(w, 15, 16)))
                    elif m == "resample_111":
                        choices[m] = measure(lambda: run_g1_single(segs, lambda w: resample_slow(w, 9, 10)))
                    elif m == "kaiser_lp_100":
                        # Pure anti-aliasing lowpass control (down 15/16 then back up 16/15 -> exact 1.00x speed)
                        choices[m] = measure(lambda: run_g1_single(segs, lambda w: resample_slow(resample_slow(w, 15, 16), 16, 15)))
                    elif m == "hp_rms_092":
                        choices[m] = measure(lambda: run_g1_single(segs, lambda w: resample_slow(rms_highpass(w), 25, 23)))
                    elif m == "hp_rms_100":
                        choices[m] = measure(lambda: run_g1_single(segs, rms_highpass))
                    elif m == "msle_eq" or m == "msle_100_092":
                        choices[m] = measure(lambda: run_g1_batched(
                            segs,
                            lambda w: [w, resample_slow(w, 25, 23)],
                            lambda: MultiViewLogitFusionProcessor("equal"),
                        ))
                    elif m == "msle_092_106":
                        choices[m] = measure(lambda: run_g1_batched(
                            segs,
                            lambda w: [resample_slow(w, 25, 23), resample_slow(w, 15, 16)],
                            lambda: MultiViewLogitFusionProcessor("equal"),
                        ))
                    elif m == "msle_100_106":
                        choices[m] = measure(lambda: run_g1_batched(
                            segs,
                            lambda w: [w, resample_slow(w, 15, 16)],
                            lambda: MultiViewLogitFusionProcessor("equal"),
                        ))
                    elif m == "msle_3view_eq":
                        choices[m] = measure(lambda: run_g1_batched(
                            segs,
                            lambda w: [resample_slow(w, 25, 23), w, resample_slow(w, 15, 16)],
                            lambda: MultiViewLogitFusionProcessor("equal"),
                        ))
                    elif m == "msle_ent":
                        choices[m] = measure(lambda: run_g1_batched(
                            segs,
                            lambda w: [w, resample_slow(w, 25, 23)],
                            lambda: MultiViewLogitFusionProcessor("entropy", gamma=8.0),
                        ))
                    elif m == "msle_3view" or m == "msle_ent8":
                        choices[m] = measure(lambda: run_g1_batched(
                            segs,
                            lambda w: [resample_slow(w, 25, 23), w, resample_slow(w, 15, 16)],
                            lambda: MultiViewLogitFusionProcessor("entropy", gamma=8.0),
                        ))
                    elif m == "acd_ent":
                        choices[m] = measure(lambda: run_g1_batched(
                            segs,
                            lambda w: [w, make_muffled_null(w)],
                            lambda: EntropyGatedACDProcessor(alpha=0.30, beta=0.10, entropy_thr=0.30),
                        ))
                except Exception as exc:
                    feature_errors[m] = f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
                    torch.cuda.empty_cache()

            ref = row["reference"]
            for ch in choices.values():
                ch.update(eval_sample_metrics(ref, ch["prediction"]))
            clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
            fout.write(json.dumps({"sample": clean_row, "acoustic": acoustic, "n_segments": len(segs), "choices": choices}, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 10 == 0 or idx + 1 == len(manifest):
                print(f"[{stage}] {idx + 1}/{len(manifest)} done, elapsed {(time.monotonic()-t0)/60:.1f} min", flush=True)

    meta = {
        "stage": stage, "methods": methods, "n": len(manifest),
        "gpu": torch.cuda.get_device_name(0), "wall_seconds": round(time.monotonic() - t0, 2),
        "feature_errors": feature_errors,
        "qwen_asr": importlib.metadata.version("qwen-asr"),
        "transformers": importlib.metadata.version("transformers"),
    }
    (WORKING / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for m in ind_mounts.values():
        if m["archive"] is not None:
            m["archive"].close()
    print("ASR_RESEARCH_V4_WAVE2_DONE", flush=True)


if __name__ == "__main__":
    main()
