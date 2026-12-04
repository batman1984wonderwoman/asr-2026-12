"""Direction 2: LLM-as-Hotword-Prompter (Zero-Leakage).

Reads ONLY first-pass G1 transcripts (never reference text), asks a fast LLM
(`google/gemini-3.5-flash-lite` via Kaggle Model Proxy) to predict 3-8 domain/homophone
hotwords that might have been misheard, then:
1) Diagnoses offline recall on actual G1 errors (did it guess '承销', 'token', etc.?).
2) Exports `llm_hints.json` formatted for direct injection into Qwen3-ASR's native `context`
   on Kaggle GPU (2-pass "LLM Prompter -> ASR Re-listen").
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT.parent
V2 = DAILY / "asr-benchmark-v2-kaggle"
sys.path.insert(0, str(V2 / "src"))
from metrics import normalize_strict

SYSTEM_PROMPT = (
    "你是中文语音识别(ASR)的「同音纠偏提词器」。请仔细阅读下面的语音识别初稿，不要重写全文，只做一件事：\n"
    "找出初稿中**可能因同音/近音被听错**的专业术语、财经/行业词、地名、人名、成语或英文专词，给出它们**原本正确的写法**，再补充 2-4 个该话题核心专词。\n"
    "要求：\n"
    "1) 重点怀疑初稿中读音像某个常见行业词但意思怪异、搭配生硬或明显同音误识的词（例如医疗语境把「心电图」听成「新电图」、地理名词听错一字、英文缩写被听成奇怪中文词），推测出它们原本的正确写法；\n"
    "2) 绝对不要把初稿里已经明显听错的生造词原样放进 hotwords；\n"
    "3) hotwords 数量控制在 3-10 个，按可能性从高到低排列。\n"
    '严格只输出一个 JSON 对象：{"topic":"...","suspects":["初稿词->推测原词"],"hotwords":["正确词1","正确词2",...]}'
)


def get_proxy_auth() -> tuple[str, str]:
    with tempfile.TemporaryDirectory(prefix="asr-v4-proxy-") as d:
        p = Path(d) / ".env"
        proc = subprocess.run(
            ["kaggle", "benchmarks", "auth", "-y", "--env-file", str(p)],
            capture_output=True, text=True, timeout=50,
        )
        if proc.returncode != 0:
            raise RuntimeError("Kaggle auth failed: " + proc.stderr.strip())
        cfg = dict(l.split("=", 1) for l in p.read_text().splitlines() if "=" in l)
    base = cfg["MODEL_PROXY_URL"].rstrip("/").removesuffix("/openapi").removesuffix("/genai")
    return base + "/openapi/chat/completions", cfg["MODEL_PROXY_API_KEY"]


def call_prompter(row: dict, url: str, key: str, model: str = "google/gemini-3.5-flash-lite") -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"语音识别初稿：\n{row['prediction']}"},
        ],
        "max_tokens": 220,
        "reasoning_effort": "minimal",
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=35) as h:
                ans = json.load(h)
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f"HTTP {exc.code}: {exc.read(300).decode(errors='replace')}") from None
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    elapsed = time.perf_counter() - t0
    raw = (ans["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", raw, flags=re.S), flags=re.S)
    topic, hotwords = "", []
    if m:
        try:
            obj = json.loads(m.group(0))
            topic = str(obj.get("topic", "")).strip()
            hw = obj.get("hotwords", [])
            if isinstance(hw, list):
                hotwords = [str(w).strip() for w in hw if isinstance(w, str) and 1 <= len(str(w).strip()) <= 16][:8]
        except Exception:
            pass
    usage = ans.get("usage") or {}
    cost = usage.get("cost") or {}
    cost_usd = (int(cost.get("input_tokens_cost_nanodollars", 0)) + int(cost.get("output_tokens_cost_nanodollars", 0))) / 1e9
    return {
        "sample_id": row["sample_id"],
        "dataset": row["dataset"],
        "duration_s": row["duration_s"],
        "topic": topic,
        "hotwords": hotwords,
        "context_str": "、".join(hotwords) if hotwords else "",
        "raw": raw,
        "elapsed_s": round(elapsed, 3),
        "usage": usage,
        "cost_usd": cost_usd,
    }


def main():
    out_dir = ROOT / "results/dir2_hotwords"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Select all 56 long (>35s) + 43 medium (15-35s) = 99 v2 samples
    v2_rows = [json.loads(l) for l in (V2 / "results/per_sample.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    g1_rows = [r for r in v2_rows if r["scheme"] == "qwen_g1" and r["duration_s"] > 15.0]
    g1_rows.sort(key=lambda r: r["sample_id"])
    print(f"Running Direction 2 LLM Hotword Prompter on {len(g1_rows)} v2 clips (43 medium + 56 long)...", flush=True)

    url, key = get_proxy_auth()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(call_prompter, r, url, key) for r in g1_rows]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["sample_id"])

    by_id = {r["sample_id"]: r for r in g1_rows}
    hints_map = {}
    rescued_hits = []
    total_cost = 0.0
    total_lat = 0.0

    with (out_dir / "hotwords_log.jsonl").open("w", encoding="utf-8") as f:
        for res in results:
            total_cost += res["cost_usd"]
            total_lat += res["elapsed_s"]
            hints_map[res["sample_id"]] = res["context_str"]
            ref_n = normalize_strict(by_id[res["sample_id"]]["reference"])
            hyp_n = normalize_strict(by_id[res["sample_id"]]["prediction"])
            # Check if any LLM-suggested hotword appears in reference AND was missed/undercounted in G1!
            hits = []
            for w in res["hotwords"]:
                wn = normalize_strict(w)
                if len(wn) >= 2 and ref_n.count(wn) > hyp_n.count(wn):
                    hits.append(w)
            res["rescued_error_terms"] = hits
            if hits:
                rescued_hits.append((res["sample_id"], res["duration_s"], hits, res["hotwords"]))
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    (out_dir / "llm_hints.json").write_text(json.dumps(hints_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "sample_ids.json").write_text(json.dumps([r["sample_id"] for r in g1_rows], indent=2) + "\n", encoding="utf-8")

    summary = {
        "n_samples": len(results),
        "n_with_hotwords": sum(1 for r in results if r["hotwords"]),
        "n_rescued_error_samples": len(rescued_hits),
        "rescued_examples": [{"sample_id": s, "duration_s": d, "hit_terms": h, "all_hotwords": a} for s, d, h, a in rescued_hits],
        "mean_latency_s": round(total_lat / max(len(results), 1), 3),
        "total_cost_usd": round(total_cost, 6),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Done! {len(results)} clips, total cost ${total_cost:.5f}, mean lat {summary['mean_latency_s']}s")
    print(f"Zero-leakage error-term hits (word in ref but missed by G1): {len(rescued_hits)}/{len(results)} clips!")
    for sid, dur, hits, all_hw in rescued_hits[:15]:
        print(f"  HIT {sid} ({dur:.1f}s): {hits}  (all: {all_hw})")


if __name__ == "__main__":
    main()
