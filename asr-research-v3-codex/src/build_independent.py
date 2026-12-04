"""Build reference-blind duration strata from a new original-recording corpus."""
import argparse
import concurrent.futures
import hashlib
import json
import re
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

REPO = "MagicDataTech/multi-stream-spontaneous-conversation-training-datasets_chinese"
REV = "156a68949f65c084ea04710825d21dbdb4ae6519"
HOST = "https://huggingface.co"
ROOT = Path(__file__).resolve().parents[1]
LINE = re.compile(r"^\[(\d+\.\d+),(\d+\.\d+)\]\s+(\S+)\s+(\S+)\s*(.*)$")
NAME = re.compile(r"^(A\d+_S\d+)_0_(G\d+)$")
MARK = re.compile(r"\[[^\]]+\]")


def retry(action):
    for attempt in range(4):
        try:
            return action()
        except (OSError, urllib.error.URLError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def catalog():
    url = f"{HOST}/api/datasets/{REPO}/tree/{REV}/TXT?limit=1000"
    output = []
    while url:
        def fetch():
            with urllib.request.urlopen(url, timeout=40) as response:
                page = json.load(response)
                link = response.headers.get("Link") or ""
            return page, link
        page, link = retry(fetch)
        output.extend(Path(entry["path"]).stem for entry in page
                      if entry.get("type") == "file" and NAME.fullmatch(Path(entry["path"]).stem))
        next_page = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = next_page.group(1) if next_page else None
    return sorted(set(output))


def fetch(cache, stem, kind):
    ext = kind.lower()
    path = cache / f"{stem}.{ext}"
    if path.exists():
        return path
    url = f"{HOST}/datasets/{REPO}/resolve/{REV}/{kind}/{stem}.{ext}"
    def transfer():
        with urllib.request.urlopen(url, timeout=60) as response, path.with_suffix(f".{ext}.part").open("wb") as dest:
            import shutil
            shutil.copyfileobj(response, dest)
        path.with_suffix(f".{ext}.part").replace(path)
        return path
    return retry(transfer)


def parse_labels(path, speaker):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        match = LINE.fullmatch(line.strip())
        if not match:
            raise ValueError(f"{path.name}: {line!r}")
        lo, hi, who, _, text = match.groups()
        # Exclude windows containing markup or introductory calibration.
        ok = who == speaker and text and not MARK.search(text) and float(lo) >= 5
        rows.append((float(lo), float(hi), text, bool(ok)))
    return sorted(rows)


def fetch_range(stem, start, length):
    url = f"{HOST}/datasets/{REPO}/resolve/{REV}/WAV/{stem}.wav"
    end = start + length - 1
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})

    def transfer():
        with urllib.request.urlopen(request, timeout=35) as response:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                raise OSError(f"invalid WAV range response for {stem} at {start}-{end}")
            data = response.read()
        if len(data) != length:
            raise OSError(f"short WAV range for {stem}: {len(data)}/{length}")
        return data

    return retry(transfer)


def wav_layout(header):
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise ValueError("expected standard RIFF WAV")
    pos = 12
    rate = None
    while pos + 8 < len(header):
        tag, size = struct.unpack_from("<4sI", header, pos)
        pos += 8
        if tag == b"fmt ":
            codec, channels, rate, _, stride, bits = struct.unpack_from("<HHIIHH", header, pos)
            if (codec, channels, stride, bits) != (1, 1, 2, 16):
                raise ValueError("expected mono PCM16")
        if tag == b"data" and rate:
            return pos, size // 2, rate
        pos += size + size % 2
    raise ValueError("WAV data chunk absent from first 4096 bytes")


def source_layout(cache, stem):
    path = cache / f"{stem}.riff-header"
    if not path.exists():
        path.write_bytes(fetch_range(stem, 0, 4096))
    return wav_layout(path.read_bytes())


def load_clip(row, layout, cache):
    stem = row["stem"]
    at, frames, sr = layout
    lo, hi = (round(row[key] * sr) for key in ("start_s", "end_s"))
    if not 0 <= lo < hi <= frames:
        raise ValueError(f"invalid annotation range in {stem}: {lo}:{hi}/{frames}")
    path = cache / f"{stem}-{lo}-{hi}.pcm"
    if not path.exists():
        start = at + 2 * lo
        length = 2 * (hi - lo)
        cached_wav = cache / f"{stem}.wav"
        if cached_wav.exists() and cached_wav.stat().st_size >= start + length:
            with cached_wav.open("rb") as source:
                source.seek(start)
                data = source.read(length)
        else:
            data = fetch_range(stem, start, length)
        path.write_bytes(data)
    return np.frombuffer(path.read_bytes(), dtype="<i2").astype(np.float32) / 32768, sr


def candidates(stem, rows, medium=False):
    recording, speaker = NAME.fullmatch(stem).groups()
    for start, (lo, hi, text, ok) in enumerate(rows):
        if not ok:
            continue
        refs = [text]
        for stop in range(start, len(rows)):
            l_next, h_next, t_next, good = rows[stop]
            if stop > start:
                if not good or not (-0.05 <= l_next - hi <= 2.8):
                    break
                hi = h_next
                refs.append(t_next)
            duration = hi - lo
            if duration > (34.0 if medium else 60):
                break
            if (18.0 <= duration <= 34.0 if medium else 5 <= duration <= 18 or 36 <= duration <= 60):
                yield {"recording_id": recording, "speaker_id": speaker, "stem": stem,
                       "start_s": lo, "end_s": hi, "duration_s": round(duration, 4),
                       "reference": "".join(refs), "segments_in_reference": stop - start + 1}


def select(pool, medium=False, excluded=None):
    result = []
    used = defaultdict(list, excluded or {})
    # Keep the largest available number of independent speakers. Use a cap for
    # each speaker and at most two windows of each class per conversation.
    strata = (("medium", lambda x: 18 <= x <= 34, 4),) if medium else (
        ("long", lambda x: x >= 36, 7), ("short", lambda x: x <= 18, 5))
    for kind, predicate, cap in strata:
        by_speaker = defaultdict(list)
        count_recordings = Counter()
        for row in pool:
            if predicate(row["duration_s"]):
                by_speaker[row["speaker_id"]].append(row)

        def rank(x):
            value = f'v3-independent:{x["stem"]}:{x["start_s"]:.3f}:{x["end_s"]:.3f}'
            return hashlib.sha256(value.encode()).hexdigest()

        for speaker_rows in by_speaker.values():
            chosen = 0
            for row in sorted(speaker_rows, key=rank):
                stem, lo, hi = row["stem"], row["start_s"], row["end_s"]
                if count_recordings[row["recording_id"]] >= 2 or any(
                    lo < used_hi and hi > used_lo for used_lo, used_hi in used[stem]
                ):
                    continue
                used[stem].append((lo, hi))
                count_recordings[row["recording_id"]] += 1
                result.append({**row, "duration_stratum": kind})
                chosen += 1
                if chosen == cap:
                    break
    return sorted(result, key=lambda row: (row["recording_id"], row["speaker_id"], row["start_s"]))


def prepare(cache, dest, medium_against=None):
    cache.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    stems = catalog()
    excluded = defaultdict(list)
    if medium_against is not None:
        for line in medium_against.read_text().splitlines():
            row = json.loads(line)
            excluded[row["stem"]].append((row["start_s"], row["end_s"]))
    medium = medium_against is not None
    print(f"{len(stems)} original channels in pinned revision", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        labels = list(executor.map(lambda stem: fetch(cache, stem, "TXT"), stems))
        pool = [entry for stem, label in zip(stems, labels)
                for entry in candidates(stem, parse_labels(label, NAME.fullmatch(stem)[2]), medium=medium)]
        chosen = select(pool, medium=medium, excluded=excluded)
        counts = Counter(row["duration_stratum"] for row in chosen)
        print(f"{dict(counts)} selected across {len({r['recording_id'] for r in chosen})} conversations", flush=True)
        if medium and (counts["medium"] < 12 or len({r["speaker_id"] for r in chosen}) < 4):
            raise RuntimeError(f"Insufficient medium windows for independent validation: {counts}")
        if not medium and (counts["long"] < 12 or len({r["speaker_id"] for r in chosen if r["duration_stratum"] == "long"}) < 4):
            raise RuntimeError(f"Insufficient long single-channel windows for independent validation: {counts}")
        distinct = sorted({row["stem"] for row in chosen})
        print(f"Downloading only the chosen time ranges from {len(distinct)} channels", flush=True)
        layouts = dict(zip(distinct, executor.map(lambda stem: source_layout(cache, stem), distinct)))
        clips = list(executor.map(lambda row: load_clip(row, layouts[row["stem"]], cache), chosen))

    staging = dest / "independent_manifest.part"
    with staging.open("w", encoding="utf-8") as manifest:
        for idx, (row, (wav, sr)) in enumerate(zip(chosen, clips), 1):
            if sr != 16000:
                divisor = int(np.gcd(16000, sr))
                wav = resample_poly(wav, 16000 // divisor, sr // divisor)
            sample_id = f"magic_medium_{idx:03d}" if medium else f"magic_dialogue_{idx:03d}"
            wav_name = f"{sample_id}.wav"
            sf.write(dest / wav_name, wav, 16000, subtype="PCM_16")
            rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64))))
            row.update(sample_id=sample_id, duration_s=round(len(wav) / 16000, 4),
                       audio_path=wav_name, sample_rate=16000,
                       dbfs=round(20 * np.log10(max(rms, 1e-10)), 2),
                       audio_sha256=hashlib.sha256((dest / wav_name).read_bytes()).hexdigest(),
                       dataset="magicdata_duplex", condition="original_channel", split="independent",
                       source_revision=REV)
            manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
    staging.replace(dest / "independent_manifest.jsonl")
    print(hashlib.sha256((dest / "independent_manifest.jsonl").read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--medium-against", type=Path)
    args = parser.parse_args()
    prepare(args.cache, args.out, args.medium_against)
