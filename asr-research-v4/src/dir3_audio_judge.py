"""Direction 3: Audio-Native Multimodal LLM Judge vs Text-Only LLM Judge on Local Disagreements.

For every local disagreement span between two ASR candidates (base vs alt) on real unseen WAV files:
- Extracts the ~6-8s audio clip around the estimated character position (or full clip if <= 14s).
- Evaluates HEAD-TO-HEAD using `google/gemini-3.5-flash-lite` via Kaggle Model Proxy:
  1) `text_only_swap`: Gemini sees ONLY text context + Option A/B (with A/B order swap consistency).
  2) `audio_judge_swap`: Gemini HEARS the actual WAV audio slice + Option A/B (with A/B order swap consistency).
  3) `audio_judge_single`: Single-pass audio judge (for latency/cost comparison).
- Reports exact span-level accuracy, full-utterance Strict CER, Win/Tie/Loss, latency, and USD cost.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import io
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT.parent
V2 = DAILY / "asr-benchmark-v2-kaggle"
V3 = DAILY / "asr-research-v3-codex"
sys.path.insert(0, str(V2))
sys.path.insert(0, str(V2 / "src"))
sys.path.insert(0, str(V3 / "src"))
from fusion import Text, normalize_strict
from metrics import eval_sample_metrics

SYSTEM_TEXT = (
    "你是中文语音转写校对专家。你看不到音频，只能看一段局部争议的文字上下文，判断候选 A 和候选 B 哪个更符合原话。"
    "注意保留口语词与否定词。如果两者都合理无法判断，请选 ?。"
    '严格只输出 JSON：{"pick":"A或B或?"}'
)

SYSTEM_AUDIO = (
    "你是中文语音听辨专家。你会听到一段真实中文语音切片，并看到这段话中某一处的两个转写候选（候选 A 与候选 B）。"
    "请你仔细听录音中的实际发音（特别留意同音字、否定词“不/没”、漏字或多余字），判断哪一个候选忠实于录音原声。"
    "不要美化或删减口语词。如果录音听不清或两者无法区分，请选 ?。"
    '严格只输出 JSON：{"pick":"A或B或?"}'
)


@dataclass
class Span:
    idx: int
    lo: int
    hi: int
    char_start: int
    char_end: int
    total_chars: int
    left: str
    right: str
    base: str
    alt: str


def extract_spans(base_raw: str, alt_raw: str) -> list[Span]:
    a, b = Text.parse(base_raw), Text.parse(alt_raw)
    spans = []
    for op in Levenshtein.opcodes(a.chars, b.chars):
        if op.tag == "equal":
            continue
        i, j, k, m = op.src_start, op.src_end, op.dest_start, op.dest_end
        if max(j - i, m - k) > 10:
            continue
        lo = a.at(i)
        hi = a.positions[j - 1] + 1 if j > i else a.at(i)
        left = a.raw[a.at(max(0, i - 18)) : lo]
        right = a.raw[hi : a.at(min(len(a.chars), j + 18))]
        b_txt = a.raw[lo:hi]
        alt_txt = b.span(k, m)
        if normalize_strict(b_txt) == normalize_strict(alt_txt):
            continue
        spans.append(Span(
            idx=len(spans), lo=lo, hi=hi,
            char_start=i, char_end=j, total_chars=max(len(a.chars), 1),
            left=left, right=right, base=b_txt, alt=alt_txt,
        ))
    return spans


def slice_wav_b64(wav: np.ndarray, sr: int, span: Span, pad_s: float = 3.5) -> tuple[str, float]:
    dur = len(wav) / sr
    if dur <= 14.0:
        clip = wav
    else:
        frac = 0.5 * (span.char_start + span.char_end) / span.total_chars
        center_s = dur * frac
        # Adaptive margin: slightly wider window on longer clips to absorb speaking-rate drift
        margin = pad_s + 0.04 * dur
        s0 = max(0, int((center_s - margin) * sr))
        s1 = min(len(wav), int((center_s + margin) * sr))
        clip = wav[s0:s1]
    buf = io.BytesIO()
    sf.write(buf, clip, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii"), len(clip) / sr


def get_proxy_auth() -> tuple[str, str]:
    with tempfile.TemporaryDirectory(prefix="asr-v4-audio-") as d:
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


def query_judge(
    url: str,
    key: str,
    span: Span,
    swapped: bool,
    audio_b64: str | None = None,
    model: str = "google/gemini-3.5-flash-lite",
) -> dict:
    opt_a, opt_b = (span.alt, span.base) if swapped else (span.base, span.alt)
    txt_block = json.dumps(
        {"前文": span.left, "候选A": opt_a if opt_a else "(空/删除)", "候选B": opt_b if opt_b else "(空/删除)", "后文": span.right},
        ensure_ascii=False,
    )
    if audio_b64 is not None:
        user_content = [
            {"type": "text", "text": f"请听这段录音，在上下文中判断候选A和候选B哪个符合原声：\n{txt_block}"},
            {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
        ]
        sys_prompt = SYSTEM_AUDIO
    else:
        user_content = f"请根据上下文判断候选A和候选B哪个更符合原话：\n{txt_block}"
        sys_prompt = SYSTEM_TEXT

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": 50,
        "reasoning_effort": "minimal",
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=45) as h:
                ans = json.load(h)
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise RuntimeError(f"HTTP {exc.code}: {exc.read(300).decode(errors='replace')}") from None
            time.sleep(1.5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    elapsed = time.perf_counter() - t0
    raw = (ans["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r'"pick"\s*:\s*"([AB\?])"', raw)
    pick = m.group(1) if m else "?"
    if pick == "?":
        choice = "abstain"
    else:
        picked_alt = (pick == "A") if swapped else (pick == "B")
        choice = "alt" if picked_alt else "base"
    usage = ans.get("usage") or {}
    cost = usage.get("cost") or {}
    cost_usd = (int(cost.get("input_tokens_cost_nanodollars", 0)) + int(cost.get("output_tokens_cost_nanodollars", 0))) / 1e9
    return {"pick": pick, "choice": choice, "raw": raw, "elapsed_s": round(elapsed, 3), "cost_usd": cost_usd, "usage": usage}


def apply_spans(base_raw: str, spans: list[Span], accept_indices: set[int]) -> str:
    out = []
    cur = 0
    for s in spans:
        if s.idx in accept_indices and s.lo >= cur:
            out.append(base_raw[cur : s.lo])
            out.append(s.alt)
            cur = s.hi
    out.append(base_raw[cur:])
    return "".join(out)


def span_oracle_direction(ref: str, base_raw: str, span: Span) -> str:
    """Check whether applying ONLY this span improves, worsens, or ties strict edits vs reference."""
    e_base = eval_sample_metrics(ref, base_raw)["edits_strict"]
    patched = base_raw[: span.lo] + span.alt + base_raw[span.hi :]
    e_alt = eval_sample_metrics(ref, patched)["edits_strict"]
    if e_alt < e_base:
        return "alt"
    if e_alt > e_base:
        return "base"
    return "tie"


def run_benchmark(
    name: str,
    rows: list[dict],
    base_key: str,
    alt_key: str,
    wav_dirs: list[Path],
    out_dir: Path,
):
    wav_map = {}
    for d in wav_dirs:
        if d.is_dir():
            for w in d.glob("*.wav"):
                wav_map[w.name] = w

    url, key = get_proxy_auth()
    jobs = []
    clip_data = []
    for r in rows:
        s = r["sample"]
        sid = s["sample_id"]
        base_txt = r["choices"][base_key]["prediction"]
        alt_txt = r["choices"][alt_key]["prediction"]
        spans = extract_spans(base_txt, alt_txt)
        wav_path = wav_map[Path(s["audio_path"]).name]
        wav, sr = sf.read(wav_path, dtype="float32")
        clip_data.append({"sample": s, "base": base_txt, "alt": alt_txt, "spans": spans})
        for sp in spans:
            order0 = bool(int(hashlib.sha256(f"{sid}:{sp.idx}".encode()).hexdigest()[:2], 16) % 2)
            audio_b64, clip_s = slice_wav_b64(wav, sr, sp)
            jobs.append((sid, sp, order0, audio_b64, clip_s, s["reference"], base_txt))

    print(f"[{name}] {len(rows)} clips -> {len(jobs)} local disagreement spans ({len(jobs)*4} API calls)...", flush=True)

    def eval_one_span(item):
        sid, sp, order0, audio_b64, clip_s, ref, base_txt = item
        t1 = query_judge(url, key, sp, swapped=order0, audio_b64=None)
        t2 = query_judge(url, key, sp, swapped=not order0, audio_b64=None)
        a1 = query_judge(url, key, sp, swapped=order0, audio_b64=audio_b64)
        a2 = query_judge(url, key, sp, swapped=not order0, audio_b64=audio_b64)
        oracle = span_oracle_direction(ref, base_txt, sp)
        return {
            "sample_id": sid, "span_idx": sp.idx, "base": sp.base, "alt": sp.alt,
            "left": sp.left, "right": sp.right, "clip_s": round(clip_s, 2),
            "oracle": oracle,
            "text_1": t1, "text_2": t2,
            "audio_1": a1, "audio_2": a2,
        }

    span_results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for res in ex.map(eval_one_span, jobs):
            span_results[(res["sample_id"], res["span_idx"])] = res

    # Aggregate metrics across modes
    modes = ["base", "alt", "text_single", "text_swap", "audio_single", "audio_swap"]
    totals = {m: {"edits": 0, "ref_len": 0, "w": 0, "t": 0, "l": 0, "accepted": 0} for m in modes}
    span_acc = {m: {"correct": 0, "wrong": 0, "directional": 0} for m in ("text_single", "text_swap", "audio_single", "audio_swap")}
    cost_text = sum(r["text_1"]["cost_usd"] + r["text_2"]["cost_usd"] for r in span_results.values())
    cost_audio = sum(r["audio_1"]["cost_usd"] + r["audio_2"]["cost_usd"] for r in span_results.values())

    per_clip_out = []
    for cd in clip_data:
        sid = cd["sample"]["sample_id"]
        ref = cd["sample"]["reference"]
        base_txt, alt_txt, spans = cd["base"], cd["alt"], cd["spans"]
        e_base = eval_sample_metrics(ref, base_txt)

        picks = {m: set() for m in ("text_single", "text_swap", "audio_single", "audio_swap")}
        for sp in spans:
            sr_item = span_results[(sid, sp.idx)]
            decisions = {
                "text_single": sr_item["text_1"]["choice"] == "alt",
                "text_swap": sr_item["text_1"]["choice"] == "alt" and sr_item["text_2"]["choice"] == "alt",
                "audio_single": sr_item["audio_1"]["choice"] == "alt",
                "audio_swap": sr_item["audio_1"]["choice"] == "alt" and sr_item["audio_2"]["choice"] == "alt",
            }
            for m, choose_alt in decisions.items():
                if choose_alt:
                    picks[m].add(sp.idx)
                    totals[m]["accepted"] += 1
                if sr_item["oracle"] in ("alt", "base"):
                    span_acc[m]["directional"] += 1
                    pred_dir = "alt" if choose_alt else "base"
                    if pred_dir == sr_item["oracle"]:
                        span_acc[m]["correct"] += 1
                    else:
                        span_acc[m]["wrong"] += 1

        preds = {
            "base": base_txt,
            "alt": alt_txt,
            **{m: apply_spans(base_txt, spans, picks[m]) for m in picks},
        }
        clip_rec = {"sample_id": sid, "ref_len": e_base["ref_len_strict"], "n_spans": len(spans)}
        for m in modes:
            em = eval_sample_metrics(ref, preds[m])
            totals[m]["edits"] += em["edits_strict"]
            totals[m]["ref_len"] += em["ref_len_strict"]
            if em["edits_strict"] < e_base["edits_strict"]:
                totals[m]["w"] += 1
            elif em["edits_strict"] > e_base["edits_strict"]:
                totals[m]["l"] += 1
            else:
                totals[m]["t"] += 1
            clip_rec[f"edits_{m}"] = em["edits_strict"]
        per_clip_out.append(clip_rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{name}_spans.jsonl").open("w", encoding="utf-8") as f:
        for v in span_results.values():
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    summary = {
        "name": name, "n_clips": len(rows), "n_spans": len(jobs),
        "cost_text_usd": round(cost_text, 6), "cost_audio_usd": round(cost_audio, 6),
        "span_accuracy": {
            m: {**v, "acc_pct": round(100.0 * v["correct"] / max(v["directional"], 1), 2)}
            for m, v in span_acc.items()
        },
        "utterance_metrics": {
            m: {
                "edits": v["edits"],
                "cer_pct": round(100.0 * v["edits"] / max(v["ref_len"], 1), 3),
                "delta_vs_base": v["edits"] - totals["base"]["edits"],
                "wtl_vs_base": [v["w"], v["t"], v["l"]],
                "accepted_spans": v["accepted"],
            }
            for m, v in totals.items()
        },
    }
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== [{name}] Summary (clips={len(rows)}, spans={len(jobs)}, text=${cost_text:.5f}, audio=${cost_audio:.5f}) ===")
    for m in modes:
        u = summary["utterance_metrics"][m]
        sa = summary["span_accuracy"].get(m)
        sa_s = f" | span_acc={sa['correct']}/{sa['directional']} ({sa['acc_pct']}%)" if sa else ""
        print(f"  {m:14s}: edits={u['edits']:3d} ({u['cer_pct']:.3f}%) delta={u['delta_vs_base']:+3d} W/T/L={u['wtl_vs_base']} acc_spans={u['accepted_spans']:2d}{sa_s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("v3_existing", "v4_holdout"), default="v3_existing")
    ap.add_argument("--v4-file", type=Path)
    args = ap.parse_args()

    out_dir = ROOT / "results/dir3_audio_judge"
    wav_dirs = [V3 / "data/independent", V3 / "data/independent_medium"]

    if args.source == "v3_existing":
        # 1) 24 unseen independent medium clips: G1 vs speed (0.92x)
        sc_rows = [json.loads(l) for l in (V3 / "results/speed_confirm/per_sample.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ind_med = [r for r in sc_rows if r["sample"]["dataset"] == "magicdata_duplex"]
        run_benchmark("ind24_g1_vs_speed092", ind_med, "g1", "speed", wav_dirs, out_dir)

        # 2) 11 unseen independent long clips from holdout_cpu: G1 vs native
        hc_rows = [json.loads(l) for l in (V3 / "results/holdout_cpu/per_sample.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ind_long = [r for r in hc_rows if r["sample"]["duration_s"] > 35.0]
        run_benchmark("ind11_g1_vs_native", ind_long, "g1", "native", wav_dirs, out_dir)
    else:
        rows = [json.loads(l) for l in args.v4_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        # Run on all 84 independent clips: g1 vs best speed variant, and on 30 long clips: g1 vs native
        run_benchmark("ind84_g1_vs_resample092", rows, "g1", "resample_092", wav_dirs, out_dir)
        run_benchmark("ind84_g1_vs_wsola092", rows, "g1", "wsola_092", wav_dirs, out_dir)
        long30 = [r for r in rows if r["sample"]["duration_s"] > 35.0]
        run_benchmark("ind30_g1_vs_native", long30, "g1", "native", wav_dirs, out_dir)


if __name__ == "__main__":
    main()
