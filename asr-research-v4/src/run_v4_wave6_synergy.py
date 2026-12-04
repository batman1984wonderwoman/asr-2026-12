"""Wave 6A: Grand Synergy (MSLE + LLM Hotword Prompter) & 3-View MSLE on ALL 86 Long (>35s) Recordings.

Tests whether our #1 Acoustic/Logit method (`msle_hp_100_092`) stacks additively with our #1
Long-Audio Domain method (`llm_ctx_seg0` & `llm_ctx_full`), and tests 3-view batched MSLE
(`[0.92x, 1.00x, 1.067x]`, batch_size=3) + Zero-LLM Bidirectional Back-Context on:
- 56 v2 long (>35s) clips (40 FIN-CH Long + 16 AISHELL-4 Far-field)
- 30 completely unseen independent MagicData long (>35s) clips
"""
from __future__ import annotations

import hashlib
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
    from src.logit_algorithms import MultiViewLogitFusionProcessor, rms_highpass, transcribe_batched_processor
    from src.metrics import eval_sample_metrics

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
    print(f"[wave6_synergy] {len(v2_long)} v2 + {len(ind_long)} ind = {len(manifest)} long clips, {len(hints)} hints", flush=True)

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

    def decode_msle(views: list[np.ndarray], ctx: str) -> dict:
        proc = MultiViewLogitFusionProcessor("equal")
        return transcribe_batched_processor(
            views, proc, model, context=ctx, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens
        )

    with (WORKING / "per_sample.jsonl").open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(manifest):
            wav = load_audio(row)
            segs = segment_audio(wav, cfg=cfg, vad=vad)
            hint = hints.get(row["sample_id"], "")

            # Precompute HP+RMS views per segment
            hp_segs = [rms_highpass(s["audio"]) for s in segs]
            views2 = [[h, resample_slow(h, 25, 23)] for h in hp_segs]
            views3 = [[resample_slow(h, 25, 23), h, resample_slow(h, 15, 16)] for h in hp_segs]

            # 1) Base msle_hp_100_092
            sync()
            t_b = time.perf_counter()
            base_texts = []
            prev = ""
            for v in views2:
                ctx = prev[-cfg.max_ctx_chars :] if prev else ""
                r = decode_msle(v, ctx)
                txt = r["text"].strip()
                base_texts.append(txt)
                prev = txt if (txt and not r["hit_max_tokens"]) else ""
            sync()
            base_lat = time.perf_counter() - t_b
            choices = {
                "msle_hp_100_092": {
                    "prediction": "".join(base_texts),
                    "latency_seconds": round(base_lat, 4),
                    "model_calls": len(segs),
                    "fallbacks": 0,
                }
            }

            # 2) Synergy A & B: msle_hp_100_092 + LLM hotwords (seg0-only AND full)
            if hint:
                sync()
                t_s0 = time.perf_counter()
                r0 = decode_msle(views2[0], hint)
                sync()
                s0_lat = time.perf_counter() - t_s0
                s0_txt, fb0 = guard_seg(r0["text"].strip(), base_texts[0], bool(r0["hit_max_tokens"]))
                choices["msle_hp_100_092_llm_seg0"] = {
                    "prediction": s0_txt + "".join(base_texts[1:]),
                    "latency_seconds": round(base_lat + s0_lat, 4),
                    "extra_latency_seconds": round(s0_lat, 4),
                    "model_calls": len(segs) + 1,
                    "fallbacks": int(fb0),
                }

                sync()
                t_rest = time.perf_counter()
                full_texts = [s0_txt]
                prev_f = s0_txt
                fb_cnt = int(fb0)
                for si, v in enumerate(views2[1:], start=1):
                    rolling = prev_f[-cfg.max_ctx_chars :] if prev_f else ""
                    ctx_f = f"{hint}\n{rolling}" if rolling else hint
                    rf = decode_msle(v, ctx_f)
                    st, fb_s = guard_seg(rf["text"].strip(), base_texts[si], bool(rf["hit_max_tokens"]))
                    fb_cnt += int(fb_s)
                    full_texts.append(st)
                    prev_f = st if st else ""
                sync()
                rest_lat = time.perf_counter() - t_rest
                choices["msle_hp_100_092_llm_full"] = {
                    "prediction": "".join(full_texts),
                    "latency_seconds": round(base_lat + s0_lat + rest_lat, 4),
                    "redecode_latency_seconds": round(s0_lat + rest_lat, 4),
                    "model_calls": 2 * len(segs),
                    "fallbacks": fb_cnt,
                }
            else:
                choices["msle_hp_100_092_llm_seg0"] = {**choices["msle_hp_100_092"], "reused": "no_hint"}
                choices["msle_hp_100_092_llm_full"] = {**choices["msle_hp_100_092"], "reused": "no_hint"}

            # 3) 3-view batched MSLE [0.92x, 1.00x, 1.067x] + Zero-LLM Back-Context
            sync()
            t_3 = time.perf_counter()
            m3_texts = []
            prev3 = ""
            for v3 in views3:
                ctx3 = prev3[-cfg.max_ctx_chars :] if prev3 else ""
                r3 = decode_msle(v3, ctx3)
                txt3 = r3["text"].strip()
                m3_texts.append(txt3)
                prev3 = txt3 if (txt3 and not r3["hit_max_tokens"]) else ""
            sync()
            m3_lat = time.perf_counter() - t_3
            choices["msle3_hp_092_100_106"] = {
                "prediction": "".join(m3_texts),
                "latency_seconds": round(m3_lat, 4),
                "model_calls": len(segs),
                "fallbacks": 0,
            }

            if len(segs) >= 2:
                rest3 = "".join(m3_texts[1:])[: cfg.max_ctx_chars]
                sync()
                t_b3 = time.perf_counter()
                rb3 = decode_msle(views3[0], rest3)
                sync()
                b3_lat = time.perf_counter() - t_b3
                s0_3, fb3 = guard_seg(rb3["text"].strip(), m3_texts[0], bool(rb3["hit_max_tokens"]))
                choices["msle3_hp_092_100_106_backctx"] = {
                    "prediction": s0_3 + "".join(m3_texts[1:]),
                    "latency_seconds": round(m3_lat + b3_lat, 4),
                    "extra_latency_seconds": round(b3_lat, 4),
                    "model_calls": len(segs) + 1,
                    "fallbacks": int(fb3),
                }
            else:
                choices["msle3_hp_092_100_106_backctx"] = {**choices["msle3_hp_092_100_106"], "reused": "single_seg"}

            ref = row["reference"]
            for ch in choices.values():
                ch.update(eval_sample_metrics(ref, ch["prediction"]))

            clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
            clean_row["source_pool"] = row["_src"]
            fout.write(json.dumps({"sample": clean_row, "n_segments": len(segs), "choices": choices}, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 10 == 0 or idx + 1 == len(manifest):
                print(f"[wave6_synergy] {idx + 1}/{len(manifest)} done, elapsed {(time.monotonic()-t0)/60:.1f} min", flush=True)

    meta = {"stage": "wave6_synergy", "n": len(manifest), "gpu": torch.cuda.get_device_name(0), "wall_seconds": round(time.monotonic() - t0, 2)}
    (WORKING / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if archive is not None:
        archive.close()
    print("ASR_RESEARCH_V4_WAVE6_SYNERGY_DONE", flush=True)


if __name__ == "__main__":
    main()
