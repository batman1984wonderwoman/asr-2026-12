"""Private Kaggle entry. Stage mode and frozen configuration come from the bundle."""
import hashlib
import io
import importlib.metadata
import json
import os
import time
import traceback
import zipfile
from pathlib import Path

import torch

from src.kaggle_paths import (
    find_benchmark_dir, find_models_prepare_dir, find_qwen_model_dir,
    install_offline_wheels, load_jsonl, sha256_file,
)

ROOT = Path(os.environ.get("ASR_V2_BUNDLE_ROOT", "."))
WORKING = Path("/kaggle/working")


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def measure(action):
    sync()
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    latency = time.perf_counter()
    with torch.inference_mode():
        out = action()
    sync()
    out["latency_seconds"] = time.perf_counter() - latency
    if cuda:
        out["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 1024**3
        out["gpu_reserved_gib"] = torch.cuda.max_memory_reserved() / 1024**3
    return out


def measured_derived(text, passes, **extra):
    return {
        "prediction": text, "model_calls": sum(x["model_calls"] for x in passes),
        "audio_processed_s": sum(x["audio_processed_s"] for x in passes),
        "latency_seconds": sum(x["latency_seconds"] for x in passes),
        "gpu_peak_gib": max(x["gpu_peak_gib"] for x in passes),
        "gpu_reserved_gib": max(x["gpu_reserved_gib"] for x in passes),
        "events": [event for x in passes for event in x["events"]], **extra,
    }


def main():
    run = json.loads((ROOT / "run.json").read_text())
    cpu_smoke = run.get("cpu_smoke", False)
    cpu_validation = run.get("cpu_validation", False)
    cpu = cpu_smoke or cpu_validation
    assert cpu or torch.cuda.is_available()
    if cpu:
        torch.set_num_threads(4)
    resources = json.loads((ROOT / "v2_resources.json").read_text())["frozen_resources"]
    prep = find_models_prepare_dir()
    model_dir = find_qwen_model_dir(prepare_dir=prep)
    if model_dir != Path(resources["qwen3_asr_1_7b"]["mount_path"]):
        raise RuntimeError(f"Unexpected Qwen model mount: {model_dir}")
    if prep != Path(resources["models_and_wheels"]["mount_path"]):
        raise RuntimeError(f"Unexpected wheel mount: {prep}")
    wheel_names = {wheel.name for wheel in (prep / "wheels").glob("*.whl")}
    if wheel_names != resources["models_and_wheels"]["wheels"].keys():
        raise RuntimeError("Mounted wheel set differs from frozen v2")
    wheel_report = install_offline_wheels(prep / "wheels")
    print("Offline packages installed", wheel_report, flush=True)

    import soundfile as sf
    from scipy.signal import resample_poly
    from src.fusion import corroborate
    from src.g1_adaptive import AdaptiveASRConfig, load_model, load_vad
    from src.g1_adaptive import transcribe_baseline, transcribe_enhanced, transcribe_plain
    from src.inference import beam_decode, independent_windows
    from src.metrics import eval_sample_metrics

    stage = run["stage"]
    if stage in ("independent", "speed_confirm"):
        matches = list(Path("/kaggle/input").rglob("independent_manifest.jsonl"))
        if len(matches) != 1:
            raise RuntimeError(f"Expected one independent manifest, found {matches}")
        manifest_path = matches[0]
        expected_manifest = run["manifest_sha256"]
    else:
        manifest_path = find_benchmark_dir() / "manifest.jsonl"
        expected_manifest = resources["benchmark_v2"]["manifest_sha256"]
    if sha256_file(manifest_path) != expected_manifest:
        raise RuntimeError("Manifest hash differs from the frozen manifest")
    manifest = load_jsonl(manifest_path)
    if cpu_validation:
        cpu_ids = set(json.loads((ROOT / "independent_ids.json").read_text()))
        manifest = [row for row in manifest if row["sample_id"] in cpu_ids]
        assert len(manifest) == len(cpu_ids)
    audio_archive = manifest_path.parent / "independent_audio.zip"
    archive = zipfile.ZipFile(audio_archive) if audio_archive.is_file() else None
    independent_audio = {}
    if stage in ("independent", "speed_confirm") and archive is None:
        for path in manifest_path.parent.rglob("*.wav"):
            if path.name in independent_audio:
                raise RuntimeError(f"Duplicate independent WAV basename: {path.name}")
            independent_audio[path.name] = path
        expected = {Path(row["audio_path"]).name for row in manifest}
        if not expected <= independent_audio.keys():
            raise RuntimeError(f"Missing independent WAV files: {sorted(expected - independent_audio.keys())}; "
                               f"mount entries {sorted(p.name for p in manifest_path.parent.iterdir())}")
        print(f"Located {len(expected)} independent WAV files in Kaggle's extracted mount", flush=True)
    benchmark_dir = None
    if stage == "speed_confirm":
        benchmark_dir = find_benchmark_dir()
        bench_path = benchmark_dir / "manifest.jsonl"
        if sha256_file(bench_path) != resources["benchmark_v2"]["manifest_sha256"]:
            raise RuntimeError("v2 manifest hash changed")
        medium_v2 = [row for row in load_jsonl(bench_path) if 15 < row["duration_s"] <= 35]
        assert len(medium_v2) == 43
        manifest = medium_v2 + manifest
    if run["stage"] == "screen":
        ids = set(json.loads((ROOT / "screen_ids.json").read_text()))
        manifest = [row for row in manifest if row["sample_id"] in ids]
        assert len(manifest) == len(ids)
        if cpu_smoke:
            long_smoke = [row for row in manifest if row["duration_s"] > 35][:3]
            short_smoke = [row for row in manifest if row["duration_s"] <= 35][:3]
            manifest = short_smoke + long_smoke

    config_raw = json.loads((ROOT / "config.json").read_text())
    keys = ("language", "split_threshold_sec", "target_min_sec", "target_max_sec", "hard_max_sec",
            "min_tail_sec", "vad_min_silence_ms", "max_ctx_chars", "full_max_new_tokens", "seg_max_new_tokens")
    cfg = AdaptiveASRConfig(model_id=str(model_dir), **{k: config_raw[k] for k in keys})
    model = load_model(model_id=str(model_dir), device_map="cpu" if cpu else "cuda:0",
                       max_new_tokens=cfg.full_max_new_tokens,
                       dtype=torch.float32 if cpu else torch.float16)
    vad = load_vad()

    def audio(row):
        from_v2 = benchmark_dir is not None and row["split"] != "independent"
        if from_v2:
            path = benchmark_dir / row["audio_path"]
        else:
            path = independent_audio.get(Path(row["audio_path"]).name, manifest_path.parent / row["audio_path"])
        if archive is not None and not from_v2:
            payload = archive.read(row["audio_path"])
            if hashlib.sha256(payload).hexdigest() != row["audio_sha256"]:
                raise RuntimeError(f"Audio checksum mismatch inside archive: {path}")
            wav, rate = sf.read(io.BytesIO(payload), dtype="float32")
        else:
            if "audio_sha256" in row and sha256_file(path) != row["audio_sha256"]:
                raise RuntimeError(f"Audio checksum mismatch: {path}")
            wav, rate = sf.read(path, dtype="float32")
        if rate != 16000 or wav.ndim != 1 or abs(len(wav) / rate - row["duration_s"]) > 0.02:
            raise RuntimeError(f"Audio mismatch: {path}")
        return wav

    warmup = audio(manifest[0])[:48000]
    transcribe_plain(warmup, language=cfg.language, max_new_tokens=64, asr_model=model)
    t0 = time.monotonic()
    feature_errors = {}
    beam_verified = False
    active = set(run["methods"])
    cav_active = bool({"cav", "cav_cached"} & active)
    cached = None
    if cav_active:
        from src.cav import check_forward, edit_lattice, verify

        difference = check_forward(model, warmup, "现在可以开始实验。", cfg.language)
        print(f"CAV scoring parity with ordinary Thinker: {difference:.5f} nats max", flush=True)
        if "cav_cached" in active:
            cached = json.loads((ROOT / "cached_challengers.json").read_text())

    def speed(wav):
        warped = resample_poly(wav, 25, 23)
        res = transcribe_plain(warped, language=cfg.language,
                               max_new_tokens=cfg.full_max_new_tokens, asr_model=model)
        events = [] if res["text"] and not res["hit_max_tokens"] else [{"type": "speed_empty_or_truncated"}]
        return {"prediction": res["text"], "model_calls": 1, "events": events,
                "audio_processed_s": len(warped) / 16000}
    with (WORKING / "per_sample.jsonl").open("w") as output:
        for idx, row in enumerate(manifest):
            wav = audio(row)
            dur = len(wav) / 16000
            long = dur > cfg.split_threshold_sec

            def frozen(fn):
                result = fn(wav, cfg=cfg, asr_model=model)
                result["prediction"] = result.pop("text")
                result["audio_processed_s"] = dur
                return result

            choices = {}
            if stage == "speed_confirm" and idx % 2:
                choices["speed"] = measure(lambda: speed(wav))
            if cached is not None:
                archived = cached[row["sample_id"]]
                for choice, scheme in (("native", "qwen_native"), ("g1", "qwen_g1")):
                    choices[choice] = {**archived[scheme], "audio_processed_s": dur, "archived": True}
            elif long and idx % 2:
                choices["g1"] = measure(lambda: frozen(lambda w, **kw: transcribe_enhanced(w, vad=vad, **kw)))
            if "native" not in choices:
                choices["native"] = measure(lambda: frozen(transcribe_baseline))
            if "g1" not in choices:
                if long:
                    choices["g1"] = measure(lambda: frozen(lambda w, **kw: transcribe_enhanced(w, vad=vad, **kw)))
                else:
                    choices["g1"] = {**choices["native"], "reused": "native"}
            g1, native = choices["g1"], choices["native"]

            if cav_active:
                # On long audio the alternate has full conversational context.
                # On short audio a separately reported screening branch replays FireRed.
                challengers = {"native": native["prediction"]} if long else {}
                if not long and cached is not None:
                    challengers["firered"] = archived["firered_aed"]["prediction"]
                output_names = ("cav", "teacher_real", "cav_silence") if challengers else ()
                if output_names:
                    text = g1["prediction"]
                    edits = edit_lattice(text, challengers, probe=stage == "screen")
                    phases = []

                    def score():
                        first = time.perf_counter()
                        data = verify(model, wav, text, edits, cfg.language, run_silence=stage == "screen")
                        sync()
                        data["score_latency_seconds"] = time.perf_counter() - first
                        return data

                    scored = measure(score)
                    # Estimate the cascade using measured stage times. Archived stages
                    # were measured on a different historical T4 job.
                    challenger = native if long else archived["firered_aed"]
                    phases.extend([g1, challenger])
                    for name in output_names:
                        if name == "cav_silence" and stage != "screen":
                            continue
                        configured_views = 1 if name == "teacher_real" else 2
                        views = configured_views if scored["audio_encodes"] else 0
                        omitted = {"cav": "silence", "cav_silence": "reversed_blocks"}
                        if name == "teacher_real":
                            excluded = ("silence", "reversed_blocks")
                        else:
                            excluded = (omitted[name],)
                        score_time = scored["score_latency_seconds"] - sum(
                            scored["view_latency_seconds"].get(view, 0.0) for view in excluded)
                        result_name = name if long else name + "_cross_cached"
                        choices[result_name] = {
                            "prediction": scored[name], "evidence": scored["evidence"],
                            "model_calls": sum(p.get("model_calls", 1) for p in phases) + views,
                            "audio_processed_s": 2 * dur + views * dur,
                            "decoder_batches_diagnostic": scored["decoder_batches"],
                            "audio_encodes_diagnostic": scored["audio_encodes"],
                            "latency_seconds": sum(p["latency_seconds"] for p in phases) + score_time,
                            "scoring_latency_seconds": score_time, "view_latency_seconds": scored["view_latency_seconds"],
                            **{metric: max([scored[metric]] + [p.get(metric, 0) for p in phases])
                               for metric in ("gpu_peak_gib", "gpu_reserved_gib") if metric in scored},
                            "timing_mode": "archived_plus_scoring_views" if cached else "live_measured_stage_sum",
                            "events": [event for p in phases for event in p.get("events", [])],
                        }
                elif cached is None:
                    choices["cav"] = {**g1, "reused": "g1"}
                    choices["teacher_real"] = {**g1, "reused": "g1"}

            if "no_context" in active:
                choices["no_context"] = (measure(lambda: independent_windows(wav, cfg, model, vad, 0))
                                         if long else {**g1, "reused": "g1"})

            if {"overlap", "long_vote"} & active:
                if long:
                    overlap = measure(lambda: independent_windows(wav, cfg, model, vad, run["pad_s"]))
                    if overlap["events"]:
                        overlap = measured_derived(g1["prediction"], [overlap, g1],
                                                   fallback=True, windows=overlap["windows"], seams=overlap["seams"])
                    else:
                        overlap["fallback"] = False
                    if "overlap" in active:
                        choices["overlap"] = overlap
                    if "long_vote" in active:
                        passes = [g1, native, overlap] if not overlap["fallback"] else [native, overlap]
                        text, patches = corroborate(g1["prediction"], native["prediction"], overlap["prediction"])
                        choices["long_vote"] = measured_derived(text, passes, patches=patches)
                else:
                    for key in {"overlap", "long_vote"} & active:
                        choices[key] = {**g1, "reused": "g1"}

            if not long and "speed" in active and "speed" not in choices:
                choices["speed"] = measure(lambda: speed(wav))

            if not long and "beam" in active and "beam" not in feature_errors:
                try:
                    beam = measure(lambda: beam_decode(wav, cfg, model))
                    if beam["prediction"] is None:
                        beam = measured_derived(g1["prediction"], [beam, g1], fallback=True,
                                                candidates=beam["candidates"], scores=beam["scores"],
                                                eos=beam["eos"], mbr=g1["prediction"])
                    choices["beam"] = beam
                    beam_verified = True
                    if idx < 4:
                        print("Beam runtime check:", len(beam["candidates"]), beam["scores"], beam["eos"], flush=True)
                except Exception as exc:
                    if beam_verified and not isinstance(exc, torch.cuda.OutOfMemoryError):
                        raise
                    feature_errors["beam"] = f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
                    torch.cuda.empty_cache()

            ref = row["reference"]
            for choice in choices.values():
                choice.update(eval_sample_metrics(ref, choice["prediction"]))
            packet = {"sample": row, "choices": choices}
            output.write(json.dumps(packet, ensure_ascii=False) + "\n")
            output.flush()
            if idx % 10 == 0 or idx + 1 == len(manifest):
                print(f"{stage}: {idx + 1}/{len(manifest)}, elapsed {(time.monotonic()-t0)/60:.1f} min", flush=True)

    meta = {"run": run, "n": len(manifest), "gpu": None if cpu else torch.cuda.get_device_name(0),
            "bundle": os.getenv("ASR_V2_BUNDLE_SHA256"), "wall_seconds": time.monotonic() - t0,
            "manifest_sha256": expected_manifest, "feature_errors": feature_errors,
            "qwen_asr": importlib.metadata.version("qwen-asr"), "transformers": importlib.metadata.version("transformers"),
            "torch_wheels": wheel_report, "prepared_wheel_count": len(wheel_names),
            "config_sha256": hashlib.sha256((ROOT / "config.json").read_bytes()).hexdigest()}
    (WORKING / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    if archive is not None:
        archive.close()
    print("ASR_RESEARCH_V3_DONE", flush=True)


if __name__ == "__main__":
    main()
