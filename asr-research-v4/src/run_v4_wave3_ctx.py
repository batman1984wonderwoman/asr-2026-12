"""Wave 3 Long-Audio Context Runner: Zero-LLM Bidirectional Back-Context & Seg-0-Only LLM Hotword Verification.

Evaluates on ALL 86 long (>35s) recordings:
- 56 v2 long clips (aishell4_test36 + finch_long)
- 30 completely unseen independent MagicData long clips

Methods:
1. g1: Frozen baseline
2. g1_back_ctx_seg0: ZERO-LLM! Re-decodes ONLY cold-start Segment 0 using Seg 1+2 text as `context` (+ length guard)
3. g1_llm_ctx_seg0: Ultra-cheap! Re-decodes ONLY Segment 0 using LLM hotwords as `context` (+ length guard)
4. g1_llm_ctx_full: Full G1 with LLM hotwords prepended to every segment's `context` (+ length guard)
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
    """Zero-reference segment guard: reject empty, hit_max, or >15% length drop/explosion."""
    if not new_txt or hit_max:
        return old_txt, True
    if old_txt:
        ratio = len(new_txt) / max(len(old_txt), 1)
        if ratio < 0.85 or ratio > 1.15:
            return old_txt, True
    return new_txt, False


def main():
    run = json.loads((ROOT / "run.json").read_text(encoding="utf-8"))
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
    from src.metrics import eval_sample_metrics

    # Load 56 v2 long + 30 independent long
    bench_dir = find_benchmark_dir()
    v2_long = [r for r in load_jsonl(bench_dir / "manifest.jsonl") if r["duration_s"] > 35.0]
    for r in v2_long:
        r["_src"] = "v2"

    ind_hash = run["ind60_sha256"]
    ind_mpath = None
    for p in Path("/kaggle/input").rglob("independent_manifest.jsonl"):
        if sha256_file(p) == ind_hash:
            ind_mpath = p
            break
    assert ind_mpath is not None, "independent_60 manifest not found"
    ind_parent = ind_mpath.parent
    zpath = ind_parent / "independent_audio.zip"
    archive = zipfile.ZipFile(zpath) if zpath.is_file() else None
    wav_map = {w.name: w for w in ind_parent.rglob("*.wav")} if archive is None else {}
    ind_long = [r for r in load_jsonl(ind_mpath) if r["duration_s"] > 35.0]
    for r in ind_long:
        r["_src"] = "ind"

    manifest = v2_long + ind_long
    hints = json.loads((ROOT / "llm_hints.json").read_text(encoding="utf-8"))
    print(f"Loaded {len(v2_long)} v2 long + {len(ind_long)} independent long = {len(manifest)} clips, {len(hints)} hints", flush=True)

    def load_audio(row):
        if row["_src"] == "v2":
            wav, sr = sf.read(bench_dir / row["audio_path"], dtype="float32")
        else:
            if archive is not None:
                wav, sr = sf.read(io.BytesIO(archive.read(row["audio_path"])), dtype="float32")
            else:
                wav, sr = sf.read(wav_map[Path(row["audio_path"]).name], dtype="float32")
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

    transcribe_plain(load_audio(manifest[0])[:48000], language=cfg.language, max_new_tokens=64, asr_model=model)
    t0 = time.monotonic()

    with (WORKING / "per_sample.jsonl").open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(manifest):
            wav = load_audio(row)
            dur = len(wav) / 16000.0
            segs = segment_audio(wav, cfg=cfg, vad=vad)
            hint = hints.get(row["sample_id"], "")

            # 1) Frozen G1 (store per-segment texts and timings!)
            sync()
            tg0 = time.perf_counter()
            g1_seg_texts = []
            prev = ""
            for seg in segs:
                ctx = prev[-cfg.max_ctx_chars :] if prev else ""
                r = transcribe_plain(seg["audio"], context=ctx, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens, asr_model=model)
                txt = r["text"].strip()
                g1_seg_texts.append(txt)
                prev = txt if (txt and not r["hit_max_tokens"]) else ""
            sync()
            g1_lat = time.perf_counter() - tg0
            g1_pred = "".join(g1_seg_texts)

            choices = {
                "g1": {"prediction": g1_pred, "latency_seconds": round(g1_lat, 4), "model_calls": len(segs), "fallbacks": 0},
            }

            # 2) Zero-LLM Bidirectional Back-Context (re-decode ONLY Segment 0 using Seg 1+2 as context!)
            if len(segs) >= 2:
                rest_txt = "".join(g1_seg_texts[1:])[: cfg.max_ctx_chars]
                sync()
                tb0 = time.perf_counter()
                r0 = transcribe_plain(segs[0]["audio"], context=rest_txt, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens, asr_model=model)
                sync()
                seg0_lat = time.perf_counter() - tb0
                seg0_new, fb = guard_seg(r0["text"].strip(), g1_seg_texts[0], bool(r0["hit_max_tokens"]))
                back_pred = seg0_new + "".join(g1_seg_texts[1:])
                choices["g1_back_ctx_seg0"] = {
                    "prediction": back_pred,
                    "latency_seconds": round(g1_lat + seg0_lat, 4),
                    "extra_latency_seconds": round(seg0_lat, 4),
                    "model_calls": len(segs) + 1,
                    "fallbacks": int(fb),
                }
            else:
                choices["g1_back_ctx_seg0"] = {**choices["g1"], "reused": "single_seg"}

            # 3) Ultra-cheap Seg-0-Only LLM Hotword Context
            if hint:
                sync()
                tl0 = time.perf_counter()
                r0_llm = transcribe_plain(segs[0]["audio"], context=hint, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens, asr_model=model)
                sync()
                seg0_llm_lat = time.perf_counter() - tl0
                seg0_llm, fb0 = guard_seg(r0_llm["text"].strip(), g1_seg_texts[0], bool(r0_llm["hit_max_tokens"]))
                choices["g1_llm_ctx_seg0"] = {
                    "prediction": seg0_llm + "".join(g1_seg_texts[1:]),
                    "latency_seconds": round(g1_lat + seg0_llm_lat, 4),
                    "extra_latency_seconds": round(seg0_llm_lat, 4),
                    "model_calls": len(segs) + 1,
                    "fallbacks": int(fb0),
                }

                # 4) Full G1 with LLM hotword prefix on every segment (+ segment-level guard)
                sync()
                tf0 = time.perf_counter()
                full_texts = [seg0_llm]
                prev_f = seg0_llm
                fb_cnt = int(fb0)
                for si, seg in enumerate(segs[1:], start=1):
                    rolling = prev_f[-cfg.max_ctx_chars :] if prev_f else ""
                    ctx_f = f"{hint}\n{rolling}" if rolling else hint
                    rf = transcribe_plain(seg["audio"], context=ctx_f, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens, asr_model=model)
                    st, fb_s = guard_seg(rf["text"].strip(), g1_seg_texts[si], bool(rf["hit_max_tokens"]))
                    fb_cnt += int(fb_s)
                    full_texts.append(st)
                    prev_f = st if st else ""
                sync()
                rest_llm_lat = time.perf_counter() - tf0
                choices["g1_llm_ctx_full"] = {
                    "prediction": "".join(full_texts),
                    "latency_seconds": round(g1_lat + seg0_llm_lat + rest_llm_lat, 4),
                    "redecode_latency_seconds": round(seg0_llm_lat + rest_llm_lat, 4),
                    "model_calls": 2 * len(segs),
                    "fallbacks": fb_cnt,
                }
            else:
                choices["g1_llm_ctx_seg0"] = {**choices["g1"], "reused": "no_hint"}
                choices["g1_llm_ctx_full"] = {**choices["g1"], "reused": "no_hint"}

            ref = row["reference"]
            for ch in choices.values():
                ch.update(eval_sample_metrics(ref, ch["prediction"]))

            clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
            clean_row["source_pool"] = row["_src"]
            fout.write(json.dumps({"sample": clean_row, "n_segments": len(segs), "choices": choices}, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 10 == 0 or idx + 1 == len(manifest):
                print(f"[wave3_ctx] {idx + 1}/{len(manifest)} done, elapsed {(time.monotonic()-t0)/60:.1f} min", flush=True)

    meta = {"stage": "wave3_ctx", "n": len(manifest), "gpu": torch.cuda.get_device_name(0), "wall_seconds": round(time.monotonic() - t0, 2)}
    (WORKING / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if archive is not None:
        archive.close()
    print("ASR_RESEARCH_V4_WAVE3_CTX_DONE", flush=True)


if __name__ == "__main__":
    main()
