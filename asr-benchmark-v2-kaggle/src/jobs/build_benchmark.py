"""Kaggle CPU job: build frozen ASR Benchmark v2 (SpeechIO+MUSAN, FIN-CH short/long, AISHELL-4 36)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio.functional as AF
from huggingface_hub import hf_hub_download

WORKING = Path("/kaggle/working")
AUDIO_ROOT = WORKING / "audio"

SPEECHIO_REPO = "yuekai/speechio_test"
SPEECHIO_REV = "bdba6aa3daeddb2996eaa31c44bbdf633a07a31f"
MUSAN_REPO = "corypaik/musan"
MUSAN_REV = "76f9882cfa4475efe11508ac9aa32722f84ca5b7"
GIGA_REPO = "speechcolab/GigaSpeechBench"
GIGA_REV = "55ce5222f21f314759f5bfe8212eff34cd730aa2"
AISHELL4_REPO = "AISHELL/AISHELL-4"
AISHELL4_REV = "aada72727856313b19d4a030383c426364931dbf"

SPEECHIO_SUBSETS = {
    "ZH00010": {"name": "创业内幕播客", "target": 100},
    "ZH00007": {"name": "直播带货", "target": 80},
    "ZH00021": {"name": "汽车评测", "target": 80},
    "ZH00022": {"name": "房地产带看", "target": 80},
    "ZH00009": {"name": "故事FM播客", "target": 60},
}

V1_CELL7_ANCHORS = {
    "speechio_zh00010_014": {"split": "dev", "dur": 7.81, "ref": "其实它为什么有这个体系架构混战并不是因为说我美菜仗着有很多钱我可以来烧跟你们拼一拼"},
    "speechio_zh00010_008": {"split": "test", "dur": 8.11, "ref": "它应该还拥有这个企业本身就是我们所谓的就是标了这家公司本身打造这家公司"},
    "speechio_zh00010_009": {"split": "test", "dur": 8.53, "ref": "Hans 啊他和德哥有多年的这个交往和感情哈然后呢也见证了小米的发展这 Hans 您能不能聊一聊就是您跟德哥怎么认识"},
    "speechio_zh00010_001": {"split": "test", "dur": 2.66, "ref": "所以也不好意思跟人家说在创业因为在上海"},
    "speechio_zh00010_006": {"split": "test", "dur": 8.73, "ref": "个人要做什么事情大家有比较契合的想法有很多会发生比如你像那个像 O F O 或者这个摩拜其理论上应该并嘛"},
}


def ensure_cpu_deps() -> None:
    pkgs = []
    for mod, pkg in [("silero_vad", "silero-vad"), ("soundfile", "soundfile"), ("jiwer", "jiwer")]:
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if pkgs:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_pcm16_wav(path: Path) -> str:
    arr, sr = sf.read(str(path), dtype="int16")
    h = hashlib.sha256()
    h.update(f"{sr}:{arr.shape}".encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def calc_dbfs(wav: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(wav.astype(np.float64))) + 1e-12))
    return round(20.0 * np.log10(rms), 2)


def decode_audio_field(audio_obj: Any) -> Tuple[np.ndarray, int]:
    if isinstance(audio_obj, dict) and audio_obj.get("bytes"):
        arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32")
    elif isinstance(audio_obj, dict) and audio_obj.get("path") and Path(audio_obj["path"]).is_file():
        arr, sr = sf.read(audio_obj["path"], dtype="float32")
    elif isinstance(audio_obj, dict) and "array" in audio_obj:
        arr = np.asarray(audio_obj["array"], dtype="float32")
        sr = int(audio_obj["sampling_rate"])
    else:
        raise ValueError(f"Unsupported audio object: {type(audio_obj)}")
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        arr = AF.resample(torch.from_numpy(arr.astype(np.float32)), sr, 16000).numpy()
    return np.ascontiguousarray(arr, dtype=np.float32), 16000


def write_pcm16_wav(path: Path, wav: np.ndarray, sr: int = 16000) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        arr = AF.resample(torch.from_numpy(arr), sr, 16000).numpy()
    arr = np.clip(arr, -1.0, 1.0)
    sf.write(str(path), arr, 16000, subtype="PCM_16")
    return calc_dbfs(arr)


def build_speechio_musan() -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    print("\n=== Building Dataset 1: speechio_musan (600 items) ===")
    tables: Dict[str, List[Dict[str, Any]]] = {}
    for sub in SPEECHIO_SUBSETS:
        pq_path = hf_hub_download(
            repo_id=SPEECHIO_REPO,
            repo_type="dataset",
            revision=SPEECHIO_REV,
            filename=f"SPEECHIO_ASR_{sub}/test-00000-of-00001.parquet",
        )
        tbl = pq.read_table(pq_path)
        tables[sub] = tbl.to_pylist()
        print(f"  Loaded {sub}: {len(tables[sub])} rows")

    def choose_group_key(row: Dict[str, Any], sub: str, unique_spk_count: int) -> str:
        spk = str(row.get("speaker", "")).strip()
        if unique_spk_count > 1 and spk:
            return f"{sub}_{spk}"
        orig = str(row.get("original_full_path", "")).strip()
        if orig:
            return f"{sub}_{Path(orig).stem}"
        return f"{sub}_{str(row['segment_id'])[:12]}"

    rng = random.Random(42)
    real_records: List[Dict[str, Any]] = []
    out_dir = AUDIO_ROOT / "speechio_musan"

    for sub, cfg in SPEECHIO_SUBSETS.items():
        rows = tables[sub]
        unique_spks = len({str(r.get("speaker", "")).strip() for r in rows})
        target = cfg["target"]
        valid_indices = [
            i for i, r in enumerate(rows)
            if 1.0 <= float(r["duration"]) <= 60.0 and str(r.get("text", "")).strip()
        ]
        weights = [2.0 if float(rows[i]["duration"]) >= 8.0 else 1.0 for i in valid_indices]
        scored = sorted(
            ((rng.random() ** (1.0 / w), i) for i, w in zip(valid_indices, weights)),
            reverse=True,
        )
        chosen = [i for _, i in scored[:target]]

        group_map: Dict[str, List[int]] = {}
        for idx in chosen:
            g = choose_group_key(rows[idx], sub, unique_spks)
            group_map.setdefault(g, []).append(idx)

        groups = sorted(group_map.keys())
        rng.shuffle(groups)
        dev_target = target // 4
        dev_count = 0
        split_assign: Dict[str, str] = {}
        for g in groups:
            if dev_count < dev_target:
                split_assign[g] = "dev"
                dev_count += len(group_map[g])
            else:
                split_assign[g] = "test"

        for k, idx in enumerate(chosen, start=1):
            row = rows[idx]
            g = choose_group_key(row, sub, unique_spks)
            sample_id = f"speechio_{sub.lower()}_{k:03d}"
            rel_path = f"audio/speechio_musan/{sample_id}.wav"
            abs_path = WORKING / rel_path

            arr, _ = decode_audio_field(row["audio"])
            dbfs = write_pcm16_wav(abs_path, arr, 16000)

            real_records.append({
                "sample_id": sample_id,
                "dataset": "speechio_musan",
                "sub_dataset": f"SPEECHIO_ASR_{sub}",
                "scene": cfg["name"],
                "parent_sample_id": sample_id,
                "speaker_id": g,
                "recording_id": g,
                "condition": "original",
                "snr_db": None,
                "noise_source": None,
                "split": split_assign[g],
                "duration_s": round(len(arr) / 16000.0, 4),
                "sample_rate": 16000,
                "dbfs": dbfs,
                "audio_path": rel_path,
                "reference": str(row["text"]).strip(),
                "entities": [],
                "is_regression_set": False,
            })

    # MUSAN 100-pair noise injection (exact random.Random(42) logic from v1)
    rng_noise = random.Random(42)
    parent_sample: List[Dict[str, Any]] = []
    for sub, cnt in [("ZH00010", 25), ("ZH00007", 20), ("ZH00021", 20), ("ZH00022", 20), ("ZH00009", 15)]:
        pool = [r for r in real_records if r["sub_dataset"] == f"SPEECHIO_ASR_{sub}"]
        parent_sample.extend(rng_noise.sample(pool, min(cnt, len(pool))))

    musan_pq = hf_hub_download(
        repo_id=MUSAN_REPO,
        repo_type="dataset",
        revision=MUSAN_REV,
        filename="noise/train-00000-of-00002.parquet",
    )
    pf = pq.ParquetFile(musan_pq)
    noise_bank: List[Tuple[str, np.ndarray]] = []
    for batch in pf.iter_batches(batch_size=32):
        for item in batch.to_pylist():
            if item.get("source") == "free-sound":
                n_arr, _ = decode_audio_field(item["audio"])
                if len(n_arr) >= 16000 * 3:
                    noise_bank.append((str(item.get("path", "musan_noise")), n_arr))
            if len(noise_bank) >= 40:
                break
        if len(noise_bank) >= 40:
            break
    print(f"  Loaded {len(noise_bank)} MUSAN free-sound noise clips")

    noise_records: List[Dict[str, Any]] = []
    for idx, parent in enumerate(parent_sample):
        speech_arr, _ = sf.read(str(WORKING / parent["audio_path"]), dtype="float32")
        noise_name, noise_arr = noise_bank[idx % len(noise_bank)]

        if len(noise_arr) < len(speech_arr):
            reps = int(np.ceil(len(speech_arr) / len(noise_arr)))
            noise_matched = np.tile(noise_arr, reps)[: len(speech_arr)]
        else:
            start = rng_noise.randint(0, len(noise_arr) - len(speech_arr))
            noise_matched = noise_arr[start : start + len(speech_arr)]

        speech_t = torch.from_numpy(speech_arr).unsqueeze(0)
        noise_t = torch.from_numpy(noise_matched).unsqueeze(0)

        for snr_db, cond in [(10.0, "noise_10db"), (5.0, "noise_5db")]:
            noisy_t = AF.add_noise(speech_t, noise_t, snr=torch.tensor([snr_db])).squeeze(0)
            peak = noisy_t.abs().max().item()
            if peak > 0.99:
                noisy_t = noisy_t * (0.99 / peak)

            nid = f"{parent['sample_id']}_{cond}"
            rel_path = f"audio/speechio_musan/{nid}.wav"
            dbfs = write_pcm16_wav(WORKING / rel_path, noisy_t.numpy(), 16000)

            noise_records.append({
                "sample_id": nid,
                "dataset": "speechio_musan",
                "sub_dataset": parent["sub_dataset"],
                "scene": parent["scene"],
                "parent_sample_id": parent["sample_id"],
                "speaker_id": parent["speaker_id"],
                "recording_id": parent["recording_id"],
                "condition": cond,
                "snr_db": snr_db,
                "noise_source": noise_name,
                "split": parent["split"],
                "duration_s": round(len(speech_arr) / 16000.0, 4),
                "sample_rate": 16000,
                "dbfs": dbfs,
                "audio_path": rel_path,
                "reference": parent["reference"],
                "entities": [],
                "is_regression_set": False,
            })

    all_speechio = real_records + noise_records

    # Historical anchor checks
    from src.metrics import normalize_strict

    split_counts = {
        "dev": sum(1 for r in real_records if r["split"] == "dev"),
        "test": sum(1 for r in real_records if r["split"] == "test"),
    }
    by_id = {r["sample_id"]: r for r in all_speechio}
    cell7_checks = {}
    for sid, expected in V1_CELL7_ANCHORS.items():
        actual = by_id.get(sid)
        cell7_checks[sid] = {
            "found": actual is not None,
            "split_match": (actual["split"] == expected["split"]) if actual else False,
            "dur_actual": round(actual["duration_s"], 2) if actual else None,
            "dur_expected": expected["dur"],
            "ref_match": (actual["reference"] == expected["ref"]) if actual else False,
        }

    # P0 60 paired set anchor + P1 excluded first 10 parent IDs
    by_scene: Dict[str, List[str]] = {}
    for r in all_speechio:
        if r["condition"] == "noise_10db":
            by_scene.setdefault(r["scene"], []).append(r["parent_sample_id"])
    p0_parent_ids: List[str] = []
    for scene, pids in sorted(by_scene.items()):
        p0_parent_ids.extend(pids[:4])
    p0_rows = [r for r in all_speechio if r["parent_sample_id"] in set(p0_parent_ids)]
    p0_dur = round(sum(r["duration_s"] for r in p0_rows), 1)
    p0_chars = sum(len(normalize_strict(r["reference"])) for r in p0_rows)

    orig_20 = [r for r in p0_rows if r["condition"] == "original"]
    orig_20.sort(key=lambda r: (r["sub_dataset"], r["parent_sample_id"]))
    p1_excluded_parent_ids = [r["parent_sample_id"] for r in orig_20[:10]]

    anchor_report = {
        "real_count": len(real_records),
        "total_count": len(all_speechio),
        "split_counts": split_counts,
        "expected_split_counts": {"dev": 104, "test": 296},
        "cell7_5_samples": cell7_checks,
        "p0_60_total_dur_s": p0_dur,
        "p0_60_expected_dur_s": 450.1,
        "p0_60_strict_chars": p0_chars,
        "p0_60_expected_chars": 2250,
        "p1_excluded_parent_ids": p1_excluded_parent_ids,
    }
    print("  SpeechIO Anchor Check:", json.dumps(anchor_report, ensure_ascii=False))
    return all_speechio, anchor_report


def _join_chinese_segments(texts: List[str]) -> str:
    out = ""
    for t in texts:
        t = t.strip()
        if not t:
            continue
        if out and out[-1].isascii() and out[-1].isalnum() and t[0].isascii() and t[0].isalnum():
            out += " " + t
        else:
            out += t
    return out


def _normalize_entities(entities: Any) -> List[str]:
    out: List[str] = []
    for e in entities or []:
        if isinstance(e, str):
            if e.strip():
                out.append(e.strip())
        elif isinstance(e, dict):
            val = str(e.get("text") or e.get("entity") or "").strip()
            if val:
                out.append(val)
    return out


def build_finch_datasets() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    print("\n=== Building Datasets 2 & 3: FIN-CH short (300) & long (target 60) ===")
    from silero_vad import get_speech_timestamps, load_silero_vad

    raw_dir = Path("/tmp/finch_raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    for shard_name in ["00000.tar", "00001.tar"]:
        tar_path = hf_hub_download(
            repo_id=GIGA_REPO,
            repo_type="dataset",
            revision=GIGA_REV,
            filename=f"Vertical-Domain/data/FIN-CH/test/{shard_name}",
        )
        with tarfile.open(tar_path, "r:") as tf:
            tf.extractall(raw_dir)

    json_files = sorted(raw_dir.rglob("*.json"))
    recordings: Dict[str, Dict[str, Any]] = {}
    for jf in json_files:
        meta = json.loads(jf.read_text(encoding="utf-8"))
        aid = str(meta.get("aid") or jf.stem)
        wav_path = jf.with_suffix(".wav")
        if not wav_path.is_file():
            matches = list(raw_dir.rglob(f"{jf.stem}.wav"))
            if not matches:
                continue
            wav_path = matches[0]
        recordings[aid] = {"meta": meta, "wav_path": wav_path}

    all_aids = sorted(recordings.keys())
    print(f"  Discovered {len(all_aids)} FIN-CH recordings")
    assert len(all_aids) >= 49, f"Expected >=49 FIN-CH recordings, got {len(all_aids)}"

    rng = random.Random(2026)
    shuffled_aids = list(all_aids)
    rng.shuffle(shuffled_aids)
    long_aids = sorted(shuffled_aids[:15])
    short_aids = sorted(shuffled_aids[15:])
    assert set(long_aids).isdisjoint(set(short_aids))

    # --- Build FIN-CH Long (target 60: 20 per bucket 20-35s, 35-45s, 45-60s) ---
    vad = load_silero_vad()
    candidates_by_bucket: Dict[str, List[Dict[str, Any]]] = {
        "20-35s": [],
        "35-45s": [],
        "45-60s": [],
    }
    vad_rejected = 0
    total_candidates_before_vad = 0

    for aid in long_aids:
        rec = recordings[aid]
        segs_raw = rec["meta"].get("segments", [])
        parsed: List[Dict[str, Any]] = []
        for idx, seg in enumerate(segs_raw):
            if seg.get("status", "valid") != "valid":
                continue
            txt = str(seg.get("text", "")).strip()
            if not txt:
                continue
            s = float(seg.get("begin_time", seg.get("start", 0.0)))
            e = float(seg.get("end_time", seg.get("end", 0.0)))
            if e <= s:
                continue
            spk = str(seg.get("speaker") or seg.get("spk") or "spk0").strip()
            parsed.append({
                "idx": idx,
                "sid": seg.get("sid", idx),
                "start": s,
                "end": e,
                "speaker": spk,
                "text": txt,
                "entities": _normalize_entities(seg.get("entities", [])),
            })
        parsed.sort(key=lambda x: (x["start"], x["end"]))

        # Mark segments that overlap with any segment of a different speaker (or any other segment)
        clean_segs: List[Dict[str, Any]] = []
        for i, cur in enumerate(parsed):
            overlaps_other = False
            for j, oth in enumerate(parsed):
                if i == j:
                    continue
                if cur["start"] < oth["end"] - 1e-3 and cur["end"] > oth["start"] + 1e-3:
                    overlaps_other = True
                    break
            if not overlaps_other:
                clean_segs.append(cur)

        # Build maximal contiguous same-speaker runs with 0 <= gap <= 1.0s
        runs: List[List[Dict[str, Any]]] = []
        cur_run: List[Dict[str, Any]] = []
        for seg in clean_segs:
            if not cur_run:
                cur_run = [seg]
                continue
            prev = cur_run[-1]
            gap = seg["start"] - prev["end"]
            # Also ensure no excluded/other-speaker segment lies inside the gap
            other_in_gap = any(
                oth["start"] < seg["start"] - 1e-3 and oth["end"] > prev["end"] + 1e-3
                for oth in parsed
                if oth["idx"] not in {prev["idx"], seg["idx"]}
            )
            if seg["speaker"] == prev["speaker"] and 0.0 <= gap <= 1.0 and not other_in_gap:
                cur_run.append(seg)
            else:
                if len(cur_run) >= 1:
                    runs.append(cur_run)
                cur_run = [seg]
        if cur_run:
            runs.append(cur_run)

        wav_arr, wav_sr = sf.read(str(rec["wav_path"]), dtype="float32")
        if wav_arr.ndim > 1:
            wav_arr = wav_arr.mean(axis=-1)
        if wav_sr != 16000:
            wav_arr = AF.resample(torch.from_numpy(wav_arr), wav_sr, 16000).numpy()

        # Enumerate valid [20.0, 60.0] spans within each run
        for run in runs:
            n = len(run)
            for i in range(n):
                s_t = run[i]["start"]
                for j in range(i, n):
                    e_t = run[j]["end"]
                    dur = e_t - s_t
                    if dur < 20.0:
                        continue
                    if dur > 60.0:
                        break
                    total_candidates_before_vad += 1
                    # Silero VAD check on internal gaps > 0.25s
                    gap_speech = False
                    for k in range(i, j):
                        g_s = run[k]["end"]
                        g_e = run[k + 1]["start"]
                        if g_e - g_s > 0.25:
                            gap_wav = wav_arr[int(round(g_s * 16000)) : int(round(g_e * 16000))]
                            if len(gap_wav) >= 512:
                                ts = get_speech_timestamps(
                                    torch.from_numpy(gap_wav),
                                    vad,
                                    sampling_rate=16000,
                                    min_speech_duration_ms=150,
                                )
                                if ts:
                                    gap_speech = True
                                    break
                    if gap_speech:
                        vad_rejected += 1
                        continue

                    if dur <= 35.0:
                        bucket = "20-35s"
                    elif dur <= 45.0:
                        bucket = "35-45s"
                    else:
                        bucket = "45-60s"

                    ents: List[str] = []
                    for seg in run[i : j + 1]:
                        ents.extend(seg["entities"])
                    candidates_by_bucket[bucket].append({
                        "aid": aid,
                        "wav_path": rec["wav_path"],
                        "speaker": run[i]["speaker"],
                        "start_s": round(s_t, 4),
                        "end_s": round(e_t, 4),
                        "duration_s": round(dur, 4),
                        "bucket": bucket,
                        "n_segments": j - i + 1,
                        "sids": [run[k]["sid"] for k in range(i, j + 1)],
                        "reference": _join_chinese_segments([run[k]["text"] for k in range(i, j + 1)]),
                        "entities": ents,
                    })

    # Select up to 20 per bucket with strict non-overlap (>=2.0s gap) and per-recording cap
    selected_long: List[Dict[str, Any]] = []
    chosen_intervals_by_aid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    max_per_recording = 6

    def _can_pick(cand: Dict[str, Any]) -> bool:
        aid = cand["aid"]
        used = chosen_intervals_by_aid[aid]
        if len(used) >= max_per_recording:
            return False
        s, e = cand["start_s"], cand["end_s"]
        for us, ue in used:
            if not (e + 2.0 <= us or s >= ue + 2.0):
                return False
        return True

    bucket_counts = {"45-60s": 0, "35-45s": 0, "20-35s": 0}
    for bucket in ["45-60s", "35-45s", "20-35s"]:
        pool = list(candidates_by_bucket[bucket])
        rng.shuffle(pool)
        # Round-robin by aid for recording diversity
        by_aid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in pool:
            by_aid[c["aid"]].append(c)
        aid_order = sorted(by_aid.keys())
        rng.shuffle(aid_order)

        picked_in_bucket = 0
        progress = True
        while picked_in_bucket < 20 and progress:
            progress = False
            for aid in aid_order:
                if picked_in_bucket >= 20:
                    break
                cands = by_aid[aid]
                while cands:
                    cand = cands.pop(0)
                    if _can_pick(cand):
                        chosen_intervals_by_aid[aid].append((cand["start_s"], cand["end_s"]))
                        selected_long.append(cand)
                        picked_in_bucket += 1
                        bucket_counts[bucket] += 1
                        progress = True
                        break

    # Verify zero overlap across all selected_long
    for aid, intervals in chosen_intervals_by_aid.items():
        iv_sorted = sorted(intervals)
        for idx in range(len(iv_sorted) - 1):
            assert iv_sorted[idx][1] + 2.0 <= iv_sorted[idx + 1][0] + 1e-6, (
                f"Overlap or <2s gap in {aid}: {iv_sorted}"
            )

    selected_long.sort(key=lambda x: (x["aid"], x["start_s"]))
    long_records: List[Dict[str, Any]] = []
    wav_cache: Dict[str, np.ndarray] = {}
    for idx, item in enumerate(selected_long, start=1):
        aid = item["aid"]
        if aid not in wav_cache:
            w, sr = sf.read(str(item["wav_path"]), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=-1)
            if sr != 16000:
                w = AF.resample(torch.from_numpy(w), sr, 16000).numpy()
            wav_cache[aid] = np.ascontiguousarray(w, dtype=np.float32)
        w = wav_cache[aid]
        s_smp = max(0, int(round(item["start_s"] * 16000)))
        e_smp = min(len(w), int(round(item["end_s"] * 16000)))
        clip = w[s_smp:e_smp]

        sid = f"finch_long_{idx:03d}"
        rel_path = f"audio/finch_long/{sid}.wav"
        dbfs = write_pcm16_wav(WORKING / rel_path, clip, 16000)
        long_records.append({
            "sample_id": sid,
            "dataset": "finch_long",
            "sub_dataset": "FIN-CH/long",
            "scene": "金融领域长语音",
            "parent_sample_id": sid,
            "recording_id": aid,
            "speaker_id": f"{aid}_{item['speaker']}",
            "start_s": item["start_s"],
            "end_s": item["end_s"],
            "duration_s": round(len(clip) / 16000.0, 4),
            "sample_rate": 16000,
            "dbfs": dbfs,
            "condition": "original",
            "snr_db": None,
            "split": "test",
            "audio_path": rel_path,
            "reference": item["reference"],
            "entities": item["entities"],
            "n_merged_segments": item["n_segments"],
            "source_sids": item["sids"],
            "long_bucket": item["bucket"],
            "is_regression_set": False,
        })
    wav_cache.clear()
    print(
        f"  FIN-CH Long built: {len(long_records)} samples "
        f"(buckets={bucket_counts}, vad_rejected={vad_rejected}/{total_candidates_before_vad})"
    )

    # --- Build FIN-CH Short (300 native segments 1-20s from 34 exclusive recordings) ---
    short_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for aid in short_aids:
        rec = recordings[aid]
        for idx, seg in enumerate(rec["meta"].get("segments", [])):
            if seg.get("status", "valid") != "valid":
                continue
            txt = str(seg.get("text", "")).strip()
            if not txt:
                continue
            s = float(seg.get("begin_time", seg.get("start", 0.0)))
            e = float(seg.get("end_time", seg.get("end", 0.0)))
            dur = e - s
            if not (1.0 <= dur <= 20.0):
                continue
            spk = str(seg.get("speaker") or seg.get("spk") or "spk0").strip()
            short_groups[(aid, spk)].append({
                "aid": aid,
                "wav_path": rec["wav_path"],
                "sid": seg.get("sid", idx),
                "speaker": spk,
                "start_s": s,
                "end_s": e,
                "duration_s": dur,
                "reference": txt,
                "entities": _normalize_entities(seg.get("entities", [])),
            })

    group_keys = sorted(short_groups.keys())
    for gk in group_keys:
        rng.shuffle(short_groups[gk])
    rng.shuffle(group_keys)

    selected_short: List[Dict[str, Any]] = []
    while len(selected_short) < 300:
        progressed = False
        for gk in group_keys:
            if len(selected_short) >= 300:
                break
            if short_groups[gk]:
                selected_short.append(short_groups[gk].pop())
                progressed = True
        if not progressed:
            break

    selected_short.sort(key=lambda x: (x["aid"], x["start_s"]))
    short_records: List[Dict[str, Any]] = []
    for idx, item in enumerate(selected_short, start=1):
        aid = item["aid"]
        if aid not in wav_cache:
            w, sr = sf.read(str(item["wav_path"]), dtype="float32")
            if w.ndim > 1:
                w = w.mean(axis=-1)
            if sr != 16000:
                w = AF.resample(torch.from_numpy(w), sr, 16000).numpy()
            wav_cache[aid] = np.ascontiguousarray(w, dtype=np.float32)
        w = wav_cache[aid]
        s_smp = max(0, int(round(item["start_s"] * 16000)))
        e_smp = min(len(w), int(round(item["end_s"] * 16000)))
        clip = w[s_smp:e_smp]

        sid = f"finch_short_{idx:03d}"
        rel_path = f"audio/finch_short/{sid}.wav"
        dbfs = write_pcm16_wav(WORKING / rel_path, clip, 16000)
        short_records.append({
            "sample_id": sid,
            "dataset": "finch_short",
            "sub_dataset": "FIN-CH/short",
            "scene": "金融领域短语音",
            "parent_sample_id": sid,
            "recording_id": aid,
            "speaker_id": f"{aid}_{item['speaker']}",
            "source_sid": item["sid"],
            "start_s": round(item["start_s"], 4),
            "end_s": round(item["end_s"], 4),
            "duration_s": round(len(clip) / 16000.0, 4),
            "sample_rate": 16000,
            "dbfs": dbfs,
            "condition": "original",
            "snr_db": None,
            "split": "test",
            "audio_path": rel_path,
            "reference": item["reference"],
            "entities": item["entities"],
            "is_regression_set": False,
        })

    finch_meta = {
        "total_recordings": len(all_aids),
        "long_pool_recordings": long_aids,
        "short_pool_recordings": short_aids,
        "long_count": len(long_records),
        "long_buckets": bucket_counts,
        "long_candidates_before_vad": total_candidates_before_vad,
        "long_vad_rejected": vad_rejected,
        "short_count": len(short_records),
        "short_entity_samples": sum(1 for r in short_records if r["entities"]),
        "long_entity_samples": sum(1 for r in long_records if r["entities"]),
    }
    print(f"  FIN-CH Short built: {len(short_records)} samples")
    return short_records, long_records, finch_meta


def build_aishell4_regression() -> List[Dict[str, Any]]:
    print("\n=== Building Dataset 4: aishell4_test36 (36 items) ===")
    bundle_root = Path(os.environ.get("ASR_V2_BUNDLE_ROOT", Path(__file__).resolve().parents[2]))
    src_manifest = bundle_root / "data" / "aishell4_test_manifest.jsonl"
    rows = [
        json.loads(line)
        for line in src_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 36, f"Expected 36 AISHELL-4 regression samples, got {len(rows)}"

    flac_cache: Dict[str, np.ndarray] = {}
    out_records: List[Dict[str, Any]] = []
    for row in rows:
        rec_id = row["recording_id"]
        if rec_id not in flac_cache:
            flac_path = hf_hub_download(
                repo_id=AISHELL4_REPO,
                repo_type="dataset",
                revision=AISHELL4_REV,
                filename=f"test/wav/{rec_id}.flac",
            )
            arr, sr = sf.read(flac_path, dtype="float32")
            if arr.ndim > 1:
                arr = arr[:, 0]  # ch0
            if sr != 16000:
                arr = AF.resample(torch.from_numpy(arr), sr, 16000).numpy()
            flac_cache[rec_id] = np.ascontiguousarray(arr, dtype=np.float32)

        full_wav = flac_cache[rec_id]
        s_smp = max(0, int(round(float(row["start_s"]) * 16000)))
        e_smp = min(len(full_wav), int(round(float(row["end_s"]) * 16000)))
        clip = full_wav[s_smp:e_smp]

        sid = row["sample_id"]
        rel_path = f"audio/aishell4_test36/{sid}.wav"
        dbfs = write_pcm16_wav(WORKING / rel_path, clip, 16000)

        out_records.append({
            "sample_id": sid,
            "dataset": "aishell4_test36",
            "sub_dataset": row.get("dataset", "AISHELL-4/test"),
            "scene": "远场多人会议单人连续段(回归集)",
            "parent_sample_id": sid,
            "recording_id": rec_id,
            "speaker_id": row["speaker_id"],
            "start_s": row["start_s"],
            "end_s": row["end_s"],
            "duration_s": round(len(clip) / 16000.0, 4),
            "sample_rate": 16000,
            "dbfs": dbfs,
            "condition": "original",
            "snr_db": None,
            "split": "test",
            "audio_path": rel_path,
            "reference": row["reference"],
            "entities": [],
            "is_regression_set": True,
        })
    print(f"  AISHELL-4 regression built: {len(out_records)} samples")
    return out_records


def select_smoke_ids(records: List[Dict[str, Any]]) -> List[str]:
    rng = random.Random(2026)
    chosen: List[str] = []

    # 1. speechio_musan: 6 (2 orig + 2 10db + 2 5db from test split)
    sio = [r for r in records if r["dataset"] == "speechio_musan" and r["split"] == "test"]
    for cond in ("original", "noise_10db", "noise_5db"):
        pool = [r for r in sio if r["condition"] == cond]
        chosen.extend(r["sample_id"] for r in pool[:2])

    # 2. finch_short: 5 (prioritize entity-bearing samples)
    fs = [r for r in records if r["dataset"] == "finch_short"]
    fs_ent = [r for r in fs if r.get("entities")]
    fs_pool = fs_ent if len(fs_ent) >= 5 else fs
    chosen.extend(r["sample_id"] for r in rng.sample(fs_pool, min(5, len(fs_pool))))

    # 3. finch_long: 5 (cover <=35s and >35s, at least 3 >35s)
    fl = [r for r in records if r["dataset"] == "finch_long"]
    fl_le35 = [r for r in fl if r["duration_s"] <= 35.0]
    fl_35_45 = [r for r in fl if 35.0 < r["duration_s"] <= 45.0]
    fl_45_60 = [r for r in fl if r["duration_s"] > 45.0]
    for grp, k in [(fl_le35, 2), (fl_35_45, 2), (fl_45_60, 1)]:
        if grp:
            chosen.extend(r["sample_id"] for r in grp[:k])
    while len([x for x in chosen if x.startswith("finch_long_")]) < min(5, len(fl)):
        for r in fl:
            if r["sample_id"] not in chosen:
                chosen.append(r["sample_id"])
                break

    # 4. aishell4_test36: 4 (2 <=35s, 2 >35s)
    a4 = [r for r in records if r["dataset"] == "aishell4_test36"]
    a4_le35 = [r for r in a4 if r["duration_s"] <= 35.0]
    a4_gt35 = [r for r in a4 if r["duration_s"] > 35.0]
    chosen.extend(r["sample_id"] for r in a4_le35[:2])
    chosen.extend(r["sample_id"] for r in a4_gt35[:2])

    return chosen


def main() -> None:
    WORKING.mkdir(parents=True, exist_ok=True)
    ensure_cpu_deps()

    speechio_recs, speechio_anchor = build_speechio_musan()
    finch_short_recs, finch_long_recs, finch_meta = build_finch_datasets()
    aishell4_recs = build_aishell4_regression()

    # Order: FIN-CH short -> FIN-CH long -> AISHELL-4 -> SpeechIO+MUSAN
    all_records = finch_short_recs + finch_long_recs + aishell4_recs + speechio_recs

    manifest_path = WORKING / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    smoke_ids = select_smoke_ids(all_records)
    (WORKING / "smoke_ids.json").write_text(
        json.dumps(smoke_ids, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== Computing Audio File & PCM_16 Hashes ===")
    audio_hashes: Dict[str, Dict[str, Any]] = {}
    for r in all_records:
        p = WORKING / r["audio_path"]
        audio_hashes[r["sample_id"]] = {
            "audio_path": r["audio_path"],
            "size_bytes": p.stat().st_size,
            "file_sha256": sha256_file(p),
            "pcm16_sha256": sha256_pcm16_wav(p),
        }
    (WORKING / "audio_hashes.json").write_text(
        json.dumps(audio_hashes, ensure_ascii=False), encoding="utf-8"
    )

    by_dataset: Dict[str, Dict[str, Any]] = {}
    for ds in ("finch_short", "finch_long", "aishell4_test36", "speechio_musan"):
        sub = [r for r in all_records if r["dataset"] == ds]
        by_dataset[ds] = {
            "count": len(sub),
            "total_duration_s": round(sum(r["duration_s"] for r in sub), 2),
            "gt_35s_count": sum(1 for r in sub if r["duration_s"] > 35.0),
            "le_35s_count": sum(1 for r in sub if r["duration_s"] <= 35.0),
        }

    summary = {
        "total_samples": len(all_records),
        "total_duration_s": round(sum(r["duration_s"] for r in all_records), 2),
        "smoke_count": len(smoke_ids),
        "by_dataset": by_dataset,
        "speechio_anchor_check": speechio_anchor,
        "finch_meta": finch_meta,
        "upstream_commits": {
            "speechio_test": SPEECHIO_REV,
            "musan": MUSAN_REV,
            "gigaspeechbench_data": GIGA_REV,
            "aishell4": AISHELL4_REV,
        },
        "manifest_sha256": sha256_file(manifest_path),
    }
    (WORKING / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Benchmark v2 Build Complete ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("ASR_BUILD_BENCHMARK_DONE")


if __name__ == "__main__":
    main()
