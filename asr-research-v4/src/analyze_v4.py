"""Comprehensive evaluator for ASR Research v4 (Direction 1: Speed, WSOLA, Long Stacking, Adaptive Routing)."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DAILY = ROOT.parent
V2 = DAILY / "asr-benchmark-v2-kaggle"
sys.path.insert(0, str(V2))
sys.path.insert(0, str(V2 / "src"))


def cluster_id(sample: dict) -> str:
    return str(sample.get("recording_id") or sample.get("parent_id") or sample["sample_id"])


def bootstrap_ci(rows: list[dict], method: str, base: str = "g1", n_boot: int = 2000, seed: int = 42) -> list[float]:
    clusters = defaultdict(list)
    for r in rows:
        if method in r["choices"] and base in r["choices"]:
            clusters[cluster_id(r["sample"])].append(r)
    keys = sorted(clusters.keys())
    if len(keys) < 2:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    # Precompute per-cluster (delta_edits, ref_len)
    c_delta = np.array([
        sum(x["choices"][method]["edits_strict"] - x["choices"][base]["edits_strict"] for x in clusters[k])
        for k in keys
    ], dtype=np.float64)
    c_len = np.array([
        sum(x["choices"][base]["ref_len_strict"] for x in clusters[k])
        for k in keys
    ], dtype=np.float64)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    d_sum = c_delta[idx].sum(axis=1)
    l_sum = c_len[idx].sum(axis=1)
    diffs = 100.0 * d_sum / np.maximum(l_sum, 1.0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def summarize_group(rows: list[dict], methods: list[str], base: str = "g1") -> dict:
    out = {}
    for m in methods:
        sub = [r for r in rows if m in r["choices"] and base in r["choices"]]
        if not sub:
            continue
        ref_len = sum(r["choices"][m]["ref_len_strict"] for r in sub)
        edits = sum(r["choices"][m]["edits_strict"] for r in sub)
        sub_c = sum(r["choices"][m]["sub_strict"] for r in sub)
        del_c = sum(r["choices"][m]["del_strict"] for r in sub)
        ins_c = sum(r["choices"][m]["ins_strict"] for r in sub)
        nn_len = sum(r["choices"][m]["ref_len_normnum_v2"] for r in sub)
        nn_ed = sum(r["choices"][m]["edits_normnum_v2"] for r in sub)
        base_ed = sum(r["choices"][base]["edits_strict"] for r in sub)
        w = sum(1 for r in sub if r["choices"][m]["edits_strict"] < r["choices"][base]["edits_strict"])
        t = sum(1 for r in sub if r["choices"][m]["edits_strict"] == r["choices"][base]["edits_strict"])
        l = sum(1 for r in sub if r["choices"][m]["edits_strict"] > r["choices"][base]["edits_strict"])
        dur_sum = sum(r["sample"]["duration_s"] for r in sub)
        lats = [r["choices"][m].get("latency_seconds", 0.0) for r in sub]
        tr_s = [r["choices"][m].get("transform_seconds", 0.0) for r in sub]
        out[m] = {
            "n": len(sub),
            "ref_len": ref_len,
            "edits": edits,
            "sdi": [sub_c, del_c, ins_c],
            "strict_cer_pct": round(100.0 * edits / max(ref_len, 1), 3),
            "normnum_cer_pct": round(100.0 * nn_ed / max(nn_len, 1), 3),
            "delta_edits_vs_g1": edits - base_ed,
            "wtl_vs_g1": [w, t, l],
            "ci95_pp": [0.0, 0.0] if m == base else bootstrap_ci(sub, m, base),
            "mean_lat_s": round(float(np.mean(lats)), 3),
            "p95_lat_s": round(float(np.percentile(lats, 95)), 3),
            "mean_transform_ms": round(1000.0 * float(np.mean(tr_s)), 1),
            "rtf": round(float(np.sum(lats) / max(dur_sum, 1e-3)), 4),
        }
    return out


def print_table(title: str, stats: dict, methods: list[str]):
    print(f"\n=== {title} ===")
    for m in methods:
        if m not in stats:
            continue
        s = stats[m]
        ci = f"[{s['ci95_pp'][0]:+.3f}, {s['ci95_pp'][1]:+.3f}]"
        print(
            f"  {m:16s} n={s['n']:3d}  edits={s['edits']:4d} ({s['strict_cer_pct']:.3f}%)  "
            f"delta={s['delta_edits_vs_g1']:+4d}  S/D/I={str(s['sdi']):15s}  "
            f"W/T/L={str(s['wtl_vs_g1']):12s}  CI={ci:18s}  "
            f"lat={s['mean_lat_s']:.2f}s (tr={s['mean_transform_ms']:.0f}ms) RTF={s['rtf']:.4f}"
        )


def analyze_file(path: Path, out_json: Path | None = None):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    methods = sorted({m for r in rows for m in r["choices"].keys()})
    # Put g1 first for readability
    ordered = [m for m in ("g1", "native", "resample_092", "wsola_092", "resample_086", "wsola_086",
                           "g1_llm_ctx", "g1_llm_ctx_resample092", "g1_llm_ctx_wsola092") if m in methods]
    for m in methods:
        if m not in ordered:
            ordered.append(m)

    strata = {
        "all": rows,
        "short_le15": [r for r in rows if r["sample"]["duration_s"] <= 15.0],
        "medium_15_35": [r for r in rows if 15.0 < r["sample"]["duration_s"] <= 35.0],
        "long_gt35": [r for r in rows if r["sample"]["duration_s"] > 35.0],
    }
    for ds in sorted({r["sample"]["dataset"] for r in rows}):
        strata[f"ds:{ds}"] = [r for r in rows if r["sample"]["dataset"] == ds]
    for cond in ("original", "noise_10db", "noise_5db"):
        sub = [r for r in rows if r["sample"].get("condition") == cond]
        if sub:
            strata[f"cond:{cond}"] = sub

    # Acoustic-feature slices (SNR & speaking rate quartiles)
    snrs = [r["acoustic"]["snr_est_db"] for r in rows if "acoustic" in r]
    rates = [r["acoustic"]["syllable_rate_voiced_hz"] for r in rows if "acoustic" in r]
    if snrs and rates:
        med_rate = float(np.median(rates))
        strata[f"fast_speech(rate>={med_rate:.2f}Hz)"] = [r for r in rows if r["acoustic"]["syllable_rate_voiced_hz"] >= med_rate]
        strata[f"slow_speech(rate<{med_rate:.2f}Hz)"] = [r for r in rows if r["acoustic"]["syllable_rate_voiced_hz"] < med_rate]
        strata["clean_snr(>=15dB)"] = [r for r in rows if r["acoustic"]["snr_est_db"] >= 15.0]
        strata["noisy_snr(<15dB)"] = [r for r in rows if r["acoustic"]["snr_est_db"] < 15.0]

    report = {}
    for k, sub in strata.items():
        if not sub:
            continue
        st = summarize_group(sub, ordered)
        report[k] = st
        print_table(f"{k} (n={len(sub)})", st, ordered)

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    analyze_file(args.jsonl, args.out)


if __name__ == "__main__":
    main()
