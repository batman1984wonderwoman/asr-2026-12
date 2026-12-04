"""Wave 6B: 3-View Batched MSLE & Clean Frontend Ablation on ALL 84 Unseen Independent MagicData Clips.

Tests on ALL 84 completely unseen recordings:
1. msle_raw_100_092 (+ backctx): Exact ablation of HP+RMS vs msle_hp_100_092
2. msle_rms_100_092 (+ backctx): RMS -20dBFS only (NO 80Hz high-pass!) + [1.00x, 0.92x]
3. msle3_raw_092_100_106 (+ backctx): 3-view batched [0.92x, 1.00x, 1.067x] raw (batch_size=3)
4. msle3_hp_092_100_106 (+ backctx): 3-view batched [0.92x, 1.00x, 1.067x] HP+RMS (batch_size=3)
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


def rms_only(wav: np.ndarray, target_dbfs: float = -20.0, peak_limit: float = 0.98) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return x.copy()
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))
    y = x * (10.0 ** (target_dbfs / 20.0) / rms) if rms > 1e-6 else x.copy()
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > peak_limit:
        y = y * (peak_limit / peak)
    return np.ascontiguousarray(y, dtype=np.float32)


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
    install_offline_wheels(prep / "wheels")

    import soundfile as sf
    from src.g1_adaptive import AdaptiveASRConfig, load_model, load_vad, segment_audio, transcribe_plain
    from src.logit_algorithms import MultiViewLogitFusionProcessor, rms_highpass, transcribe_batched_processor
    from src.metrics import eval_sample_metrics

    ind_mounts = locate_independent_mounts(run["independent_manifests"])
    manifest = []
    seen = set()
    for k in sorted(ind_mounts):
        for r in ind_mounts[k]["manifest"]:
            assert r["sample_id"] not in seen
            seen.add(r["sample_id"])
            r["_mount_key"] = k
            manifest.append(r)
    print(f"[wave6_msle3_holdout] Loaded {len(manifest)} unseen clips", flush=True)

    def load_audio(row):
        m = ind_mounts[row["_mount_key"]]
        if m["archive"] is not None:
            wav, sr = sf.read(io.BytesIO(m["archive"].read(row["audio_path"])), dtype="float32")
        else:
            wav, sr = sf.read(m["wav_map"][Path(row["audio_path"]).name], dtype="float32")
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

    def run_variant(seg_views: list[list[np.ndarray]], max_tok: int) -> tuple[dict, dict]:
        sync()
        t_s = time.perf_counter()
        seg_texts = []
        prev = ""
        for views in seg_views:
            ctx = prev[-cfg.max_ctx_chars :] if prev else ""
            proc = MultiViewLogitFusionProcessor("equal")
            r = transcribe_batched_processor(views, proc, model, context=ctx, language=cfg.language, max_new_tokens=max_tok)
            txt = r["text"].strip()
            seg_texts.append(txt)
            prev = txt if (txt and not r["hit_max_tokens"]) else ""
        sync()
        lat = time.perf_counter() - t_s
        base_res = {"prediction": "".join(seg_texts), "latency_seconds": round(lat, 4), "model_calls": len(seg_views), "fallbacks": 0}

        if len(seg_views) >= 2:
            rest = "".join(seg_texts[1:])[: cfg.max_ctx_chars]
            sync()
            t_b = time.perf_counter()
            proc_b = MultiViewLogitFusionProcessor("equal")
            rb = transcribe_batched_processor(seg_views[0], proc_b, model, context=rest, language=cfg.language, max_new_tokens=cfg.seg_max_new_tokens)
            sync()
            b_lat = time.perf_counter() - t_b
            s0, fb = guard_seg(rb["text"].strip(), seg_texts[0], bool(rb["hit_max_tokens"]))
            back_res = {
                "prediction": s0 + "".join(seg_texts[1:]),
                "latency_seconds": round(lat + b_lat, 4),
                "extra_latency_seconds": round(b_lat, 4),
                "model_calls": len(seg_views) + 1,
                "fallbacks": int(fb),
            }
        else:
            back_res = {**base_res, "reused": "single_seg"}
        return base_res, back_res

    with (WORKING / "per_sample.jsonl").open("w", encoding="utf-8") as fout:
        for idx, row in enumerate(manifest):
            wav = load_audio(row)
            segs = segment_audio(wav, cfg=cfg, vad=vad)
            max_tok = cfg.full_max_new_tokens if len(segs) == 1 else cfg.seg_max_new_tokens

            raw_s = [s["audio"] for s in segs]
            rms_s = [rms_only(a) for a in raw_s]
            hp_s = [rms_highpass(a) for a in raw_s]

            v_raw2 = [[a, resample_slow(a, 25, 23)] for a in raw_s]
            v_rms2 = [[a, resample_slow(a, 25, 23)] for a in rms_s]
            v_raw3 = [[resample_slow(a, 25, 23), a, resample_slow(a, 15, 16)] for a in raw_s]
            v_hp3 = [[resample_slow(a, 25, 23), a, resample_slow(a, 15, 16)] for a in hp_s]

            choices = {}
            choices["msle_raw_100_092"], choices["msle_raw_100_092_backctx"] = run_variant(v_raw2, max_tok)
            choices["msle_rms_100_092"], choices["msle_rms_100_092_backctx"] = run_variant(v_rms2, max_tok)
            choices["msle3_raw_092_100_106"], choices["msle3_raw_092_100_106_backctx"] = run_variant(v_raw3, max_tok)
            choices["msle3_hp_092_100_106"], choices["msle3_hp_092_100_106_backctx"] = run_variant(v_hp3, max_tok)

            ref = row["reference"]
            for ch in choices.values():
                ch.update(eval_sample_metrics(ref, ch["prediction"]))

            clean_row = {k: v for k, v in row.items() if not k.startswith("_")}
            clean_row["source_pool"] = row["_mount_key"]
            fout.write(json.dumps({"sample": clean_row, "n_segments": len(segs), "choices": choices}, ensure_ascii=False) + "\n")
            fout.flush()
            if idx % 10 == 0 or idx + 1 == len(manifest):
                print(f"[wave6_msle3_holdout] {idx + 1}/{len(manifest)} done, elapsed {(time.monotonic()-t0)/60:.1f} min", flush=True)

    meta = {"stage": "wave6_msle3_holdout", "n": len(manifest), "gpu": torch.cuda.get_device_name(0), "wall_seconds": round(time.monotonic() - t0, 2)}
    (WORKING / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    for m in ind_mounts.values():
        if m["archive"] is not None:
            m["archive"].close()
    print("ASR_RESEARCH_V4_WAVE6_MSLE3_DONE", flush=True)


if __name__ == "__main__":
    main()
