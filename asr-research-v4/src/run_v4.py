"""Unified Kaggle GPU runner for ASR Research v4 (Direction 1 & Direction 2).

Supports three stages:
- speed_deep: 183 v2 samples (84 short + 43 medium + 56 long) testing G1, resample (0.92/0.86),
  and pitch-preserving WSOLA (0.92/0.86), including applying slow-down INSIDE G1 segments for >35s.
- holdout_all: ALL 84 independent unseen MagicData clips (30 short + 24 medium + 30 long) from
  both independent datasets, testing native, G1, resample_092, wsola_092, wsola_086.
- llm_context: Direction 2 GPU verification — injects LLM-generated hotword/context hints into
  Qwen3-ASR native `context` (with optional 0.92x slow-down).
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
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

from src.audio_ops import extract_acoustic_features, resample_slow, wsola_time_stretch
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
    """Locate one or more independent manifests under /kaggle/input by exact SHA-256."""
    found = {}
    for mpath in Path("/kaggle/input").rglob("independent_manifest.jsonl"):
        h = sha256_file(mpath)
        for name, exp_h in expected_hashes.items():
            if h == exp_h and name not in found:
                # Locate audio: either zip archive or extracted wav files
                parent = mpath.parent
                zpath = parent / "independent_audio.zip"
                archive = zipfile.ZipFile(zpath) if zpath.is_file() else None
                wav_map = {}
                if archive is None:
                    for w in parent.rglob("*.wav"):
                        wav_map[w.name] = w
                found[name] = {
                    "manifest_path": mpath,
                    "manifest": load_jsonl(mpath),
                    "archive": archive,
                    "wav_map": wav_map,
                }
    missing = set(expected_hashes) - set(found)
    if missing:
        avail = [(str(p), sha256_file(p)[:12]) for p in Path("/kaggle/input").rglob("independent_manifest.jsonl")]
        raise RuntimeError(f"Missing independent mounts {missing}; found manifests: {avail}")
    return found


def main():
    run = json.loads((ROOT / "run.json").read_text(encoding="utf-8"))
    assert torch.cuda.is_available(), "GPU required for v4 evaluation"

    resources = json.loads((ROOT / "v2_resources.json").read_text(encoding="utf-8"))["frozen_resources"]
    prep = find_models_prepare_dir()
    model_dir = find_qwen_model_dir(prepare_dir=prep)
    print(f"Mounted prep={prep}, model_dir={model_dir}", flush=True)

    # Strict wheel-set integrity check (mount-path agnostic across Kaggle worker layouts)
    wheel_names = {w.name for w in (prep / "wheels").glob("*.whl")}
    if wheel_names != set(resources["models_and_wheels"]["wheels"].keys()):
        raise RuntimeError(f"Mounted wheel set differs from frozen v2: got {len(wheel_names)} wheels")
    wheel_report = install_offline_wheels(prep / "wheels")
    print("Offline packages installed:", wheel_report, flush=True)

    import soundfile as sf
    from silero_vad import get_speech_timestamps
    from src.g1_adaptive import (
        AdaptiveASRConfig,
        load_model,
        load_vad,
        segment_audio,
        transcribe_baseline,
        transcribe_enhanced,
        transcribe_plain,
    )
    from src.metrics import eval_sample_metrics

    stage = run["stage"]
    active = set(run["methods"])

    # Load manifests and build audio loader
    ind_mounts = {}
    benchmark_dir = None
    manifest = []

    if stage == "holdout_all":
        ind_mounts = locate_independent_mounts(run["independent_manifests"])
        seen_ids = set()
        for key in sorted(ind_mounts.keys()):
            rows = ind_mounts[key]["manifest"]
            print(f"Loaded independent mount '{key}': {len(rows)} samples", flush=True)
            for r in rows:
                sid = r["sample_id"]
                assert sid not in seen_ids, f"Duplicate sample_id {sid}"
                seen_ids.add(sid)
                r["_mount_key"] = key
                manifest.append(r)
    else:
        benchmark_dir = find_benchmark_dir()
        bench_manifest = benchmark_dir / "manifest.jsonl"
        if sha256_file(bench_manifest) != resources["benchmark_v2"]["manifest_sha256"]:
            raise RuntimeError("v2 manifest hash mismatch")
        all_v2 = load_jsonl(bench_manifest)
        selected_ids = set(json.loads((ROOT / "sample_ids.json").read_text(encoding="utf-8")))
        manifest = [r for r in all_v2 if r["sample_id"] in selected_ids]
        assert len(manifest) == len(selected_ids), f"Expected {len(selected_ids)}, got {len(manifest)}"
        for r in manifest:
            r["_mount_key"] = "v2"
        print(f"Loaded v2 stage '{stage}': {len(manifest)} samples", flush=True)

    # Optional LLM hotword hints for Direction 2 (llm_context)
    llm_hints = {}
    hints_path = ROOT / "llm_hints.json"
    if hints_path.is_file():
        llm_hints = json.loads(hints_path.read_text(encoding="utf-8"))
        print(f"Loaded LLM hints for {len(llm_hints)} samples", flush=True)

    def load_audio(row: dict) -> np.ndarray:
        mk = row["_mount_key"]
        if mk == "v2":
            p = benchmark_dir / row["audio_path"]
            wav, sr = sf.read(p, dtype="float32")
        else:
            m = ind_mounts[mk]
            if m["archive"] is not None:
                payload = m["archive"].read(row["audio_path"])
                if hashlib.sha256(payload).hexdigest() != row["audio_sha256"]:
                    raise RuntimeError(f"Checksum mismatch in zip: {row['sample_id']}")
                wav, sr = sf.read(io.BytesIO(payload), dtype="float32")
            else:
                p = m["wav_map"].get(Path(row["audio_path"]).name, m["manifest_path"].parent / row["audio_path"])
                if "audio_sha256" in row and sha256_file(p) != row["audio_sha256"]:
                    raise RuntimeError(f"Checksum mismatch: {p}")
                wav, sr = sf.read(p, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != 16000 or abs(len(wav) / sr - row["duration_s"]) > 0.05:
            raise RuntimeError(f"Audio format/duration mismatch for {row['sample_id']}")
        return np.ascontiguousarray(wav, dtype=np.float32)

    config_raw = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg_keys = (
        "language", "split_threshold_sec", "target_min_sec", "target_max_sec", "hard_max_sec",
        "min_tail_sec", "vad_min_silence_ms", "max_ctx_chars", "full_max_new_tokens", "seg_max_new_tokens",
    )
    cfg = AdaptiveASRConfig(model_id=str(model_dir), **{k: config_raw[k] for k in cfg_keys})
    model = load_model(
        model_id=str(model_dir),
        device_map="cuda:0",
        max_new_tokens=cfg.full_max_new_tokens,
        dtype=torch.float16,
    )
    vad = load_vad()

    # Warmup GPU
    warmup = load_audio(manifest[0])[:48000]
    transcribe_plain(warmup, language=cfg.language, max_new_tokens=64, asr_model=model)

    def run_g1_transformed(
        wav: np.ndarray,
        segs: list[dict],
        transform_fn=None,
        prefix_ctx: str = "",
    ) -> dict:
        """Run G1 (single pass for <=35s, rolling-context segments for >35s) with optional audio transform & prefix context."""
        texts = []
        events = []
        prev_text = ""
        audio_proc_s = 0.0
        transform_s = 0.0
        for seg in segs:
            t_tr = time.perf_counter()
            seg_wav = transform_fn(seg["audio"]) if transform_fn is not None else seg["audio"]
            transform_s += time.perf_counter() - t_tr
            audio_proc_s += len(seg_wav) / 16000.0

            rolling = prev_text[-cfg.max_ctx_chars :] if prev_text else ""
            if prefix_ctx and rolling:
                ctx = f"{prefix_ctx}\n{rolling}"
            elif prefix_ctx:
                ctx = prefix_ctx
            else:
                ctx = rolling

            max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens
            res = transcribe_plain(
                seg_wav,
                context=ctx,
                language=cfg.language,
                max_new_tokens=max_tok,
                asr_model=model,
            )
            t_out = res["text"].strip()
            hit_max = bool(res["hit_max_tokens"])
            if hit_max:
                events.append({"seg": seg["index"], "type": "hit_max_tokens"})
            if not t_out:
                events.append({"seg": seg["index"], "type": "empty_output"})
            texts.append(t_out)
            prev_text = t_out if (t_out and not hit_max) else ""

        return {
            "prediction": "".join(texts),
            "model_calls": len(segs),
            "audio_processed_s": round(audio_proc_s, 4),
            "transform_seconds": round(transform_s, 4),
            "events": events,
        }

    TRANSFORMS = {
        "resample_092": lambda w: resample_slow(w, 25, 23),
        "resample_086": lambda w: resample_slow(w, 29, 25),
        "wsola_092": lambda w: wsola_time_stretch(w, 0.92, 16000),
        "wsola_086": lambda w: wsola_time_stretch(w, 0.862, 16000),
    }

    t0 = time.monotonic()
    out_path = WORKING / "per_sample.jsonl"
    with out_path.open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(manifest):
            wav = load_audio(row)
            dur = len(wav) / 16000.0
            is_long = dur > cfg.split_threshold_sec

            # Compute acoustic features (including full-clip Silero VAD speech ratio for routing research)
            vad_ts = get_speech_timestamps(torch.from_numpy(wav), vad, sampling_rate=16000)
            voiced_samples = sum(t["end"] - t["start"] for t in vad_ts)
            speech_ratio = voiced_samples / max(len(wav), 1)
            acoustic = extract_acoustic_features(wav, sr=16000, speech_ratio=speech_ratio)

            # Precompute exact frozen G1 segments once per clip (identical boundaries across speed variants)
            segs = segment_audio(wav, cfg=cfg, vad=vad)

            choices = {}

            # Alternating order between g1 and speed variants to eliminate GPU thermal/order bias
            run_order = list(run["methods"])
            if idx % 2 == 1 and len(run_order) >= 2:
                run_order = list(reversed(run_order))

            for mname in run_order:
                if mname == "native":
                    if not is_long and "g1" in choices:
                        choices["native"] = {**choices["g1"], "reused": "g1"}
                    else:
                        def _run_native():
                            r = transcribe_baseline(wav, cfg=cfg, asr_model=model)
                            r["prediction"] = r.pop("text")
                            r["audio_processed_s"] = round(dur, 4)
                            return r
                        choices["native"] = measure(_run_native)

                elif mname == "g1":
                    if not is_long and "native" in choices:
                        choices["g1"] = {**choices["native"], "reused": "native"}
                    else:
                        def _run_g1():
                            r = transcribe_enhanced(wav, cfg=cfg, asr_model=model, vad=vad)
                            r["prediction"] = r.pop("text")
                            r["audio_processed_s"] = round(dur, 4)
                            return r
                        choices["g1"] = measure(_run_g1)

                elif mname in TRANSFORMS:
                    fn = TRANSFORMS[mname]
                    choices[mname] = measure(lambda _fn=fn: run_g1_transformed(wav, segs, transform_fn=_fn))

                elif mname == "g1_llm_ctx":
                    hint = llm_hints.get(row["sample_id"], "")
                    if hint:
                        choices[mname] = measure(lambda _h=hint: run_g1_transformed(wav, segs, prefix_ctx=_h))
                    else:
                        choices[mname] = {**choices.get("g1", run_g1_transformed(wav, segs)), "reused": "no_hint"}

                elif mname == "g1_llm_ctx_wsola092":
                    hint = llm_hints.get(row["sample_id"], "")
                    fn = TRANSFORMS["wsola_092"]
                    choices[mname] = measure(lambda _fn=fn, _h=hint: run_g1_transformed(wav, segs, transform_fn=_fn, prefix_ctx=_h))

                elif mname == "g1_llm_ctx_resample092":
                    hint = llm_hints.get(row["sample_id"], "")
                    fn = TRANSFORMS["resample_092"]
                    choices[mname] = measure(lambda _fn=fn, _h=hint: run_g1_transformed(wav, segs, transform_fn=_fn, prefix_ctx=_h))

            # If native was requested after g1 on <=35s, ensure consistency
            if "native" in active and "g1" in active and not is_long and "reused" not in choices["g1"]:
                pass

            ref = row["reference"]
            for ch in choices.values():
                ch.update(eval_sample_metrics(ref, ch["prediction"]))

            clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
            packet = {
                "sample": clean_row,
                "acoustic": acoustic,
                "n_segments": len(segs),
                "choices": choices,
            }
            fout.write(json.dumps(packet, ensure_ascii=False) + "\n")
            fout.flush()

            if idx % 10 == 0 or idx + 1 == len(manifest):
                print(f"[{stage}] {idx + 1}/{len(manifest)} done, elapsed {(time.monotonic()-t0)/60:.1f} min", flush=True)

    meta = {
        "stage": stage,
        "methods": run["methods"],
        "n": len(manifest),
        "gpu": torch.cuda.get_device_name(0),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "qwen_asr": importlib.metadata.version("qwen-asr"),
        "transformers": importlib.metadata.version("transformers"),
        "prepared_wheel_count": len(wheel_names),
    }
    (WORKING / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for m in ind_mounts.values():
        if m["archive"] is not None:
            m["archive"].close()
    print("ASR_RESEARCH_V4_DONE", flush=True)


if __name__ == "__main__":
    main()
