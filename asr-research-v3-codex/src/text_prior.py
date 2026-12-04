"""Private text-only ASR prior and local challenger via Kaggle Model Proxy."""
import argparse
import concurrent.futures
import hashlib
import json
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from fusion import Text, normalize_strict

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT.parent / "asr-benchmark-v2-kaggle"
SYSTEM = (
    "你研究中文语音转写。你没有听到音频，只比较一个争议片段的文本上下文。保留口语和否定含义。"
    "若两者都自然且无法判断，请选?。可另提一个与A或B发音相近且上下文合理的局部候选；没有就填空字符串。"
    '只输出 JSON 对象 {"pick":"A/B/? 三选一","proposal":"局部候选或空字符串"}。'
)


def panel():
    ids = set(json.loads((ROOT / "jobs/screen_ids.json").read_text()))
    packets = defaultdict(dict)
    for line in (V2 / "results/per_sample.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["sample_id"] in ids:
            packets[row["sample_id"]][row["scheme"]] = row
    groups = defaultdict(list)
    for sid, packet in packets.items():
        g1 = packet["qwen_g1"]
        long = g1["duration_s"] > 35
        alt = packet["qwen_native" if long else "firered_aed"]
        a, b = Text.parse(g1["prediction"]), Text.parse(alt["prediction"])
        for op in Levenshtein.opcodes(a.chars, b.chars):
            i, j, k, m = op.src_start, op.src_end, op.dest_start, op.dest_end
            if op.tag == "equal" or not (3 <= i and j + 3 <= len(a.chars) and max(j-i, m-k) <= 8 and m > k):
                continue
            lo, hi = a.at(i), a.positions[j-1] + 1 if j > i else a.at(i)
            rank = hashlib.sha256(f"asr-v3-llm:{sid}:{i}:{j}".encode()).hexdigest()
            groups[long].append((rank, {"sample_id": sid, "bucket": "long" if long else "short",
                "left": a.raw[a.at(max(0, i-20)):lo], "right": a.raw[hi:a.at(min(len(a.chars), j+20))],
                "lo": lo, "hi": hi, "base": a.raw[lo:hi], "alternate": b.span(k, m),
                "base_sha256": hashlib.sha256(a.raw.encode()).hexdigest()}))
    selected = []
    for group in groups.values():
        seen = set()
        for rank, row in sorted(group, key=lambda x: x[0]):
            if row["sample_id"] not in seen:
                selected.append({**row, "swapped": bool(int(rank[:2], 16) % 2)})
                seen.add(row["sample_id"])
                if len(seen) == 16:
                    break
    return selected


def auth():
    with tempfile.TemporaryDirectory(prefix="asr-v3-kaggle-proxy-") as directory:
        path = Path(directory) / ".env"
        proc = subprocess.run(["kaggle", "benchmarks", "auth", "-y", "--env-file", str(path)],
                              capture_output=True, text=True, timeout=50)
        if proc.returncode:
            raise RuntimeError("Kaggle Model Proxy authentication failed: " + proc.stderr.strip())
        config = dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    endpoint = config["MODEL_PROXY_URL"].rstrip("/")
    parts = urllib.parse.urlparse(endpoint)
    if parts.scheme != "https" or not parts.hostname.endswith((".kaggle.net", ".kaggle.com")):
        raise RuntimeError("Unexpected Kaggle Model Proxy host")
    return endpoint.removesuffix("/openapi").removesuffix("/genai") + "/openapi/chat/completions", config["MODEL_PROXY_API_KEY"]


def query(row, endpoint, key, model):
    swapped = row["swapped"]
    a, b = (row["alternate"], row["base"]) if swapped else (row["base"], row["alternate"])
    context = json.dumps({"前文": row["left"], "候选A": a, "候选B": b, "后文": row["right"]}, ensure_ascii=False)
    data = json.dumps({"model": model, "messages": [{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": context}], "max_tokens": 180, "reasoning_effort": "none"}).encode()
    request = urllib.request.Request(endpoint, data=data, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    started = time.perf_counter()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=40) as handle:
                answer = json.load(handle)
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f"Kaggle proxy HTTP {exc.code}: {exc.read(480).decode(errors='replace')}") from None
            time.sleep(2 ** attempt)
    raw = answer["choices"][0]["message"]["content"] or ""
    obj = re.search(r"\{[^{}]*\}", re.sub(r"<think>.*?</think>", "", raw, flags=re.S))
    try:
        parsed = json.loads(obj[0]) if obj else {}
        pick, proposal = parsed["pick"], parsed["proposal"]
        if pick not in ("A", "B", "?") or not isinstance(proposal, str):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        pick, proposal = "?", ""
    choice = "abstain" if pick == "?" else "base" if (pick == "A") != swapped else "alternate"
    if (not 1 <= len(proposal) <= 10 or not all("\u3400" <= c <= "\u9fff" for c in proposal)
            or normalize_strict(proposal) in {normalize_strict(a), normalize_strict(b)}):
        proposal = ""
    return {**row, "model": answer.get("model", model), "choice": choice, "proposal": proposal,
            "raw": raw, "usage": answer.get("usage"), "latency_seconds": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google/gemini-3.8-flash")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = panel()
    assert len(rows) == 32
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen = {json.loads(l)["sample_id"] for l in args.out.read_text().splitlines()} if args.out.exists() else set()
    pending = [r for r in rows if r["sample_id"] not in seen]
    if not pending:
        return
    url, key = auth()
    first = query(pending[0], url, key, args.model)
    with args.out.open("a", encoding="utf-8") as out:
        out.write(json.dumps(first, ensure_ascii=False) + "\n")
        out.flush()
        print(f"Text-only control model confirmed: {first['model']}", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            for result in executor.map(lambda row: query(row, url, key, args.model), pending[1:]):
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
        print(f"Text-only control archived {len(rows)} cases", flush=True)


if __name__ == "__main__":
    main()
