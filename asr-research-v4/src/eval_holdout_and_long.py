"""Unified evaluator for ALL 84 Unseen Independent Holdout clips AND ALL 86 Long (>35s) Context clips."""
from __future__ import annotations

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
sys.path.insert(0, str(ROOT / "src"))

from analyze_v4 import bootstrap_ci


def load_jsonl_map(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[r["sample"]["sample_id"]] = r
    return out


def summarize_group(rows: list[dict], methods: list[str], base: str = "g1") -> dict:
    dur_sum = sum(r["sample"]["duration_s"] for r in rows)
    out = {}
    for m in methods:
        ref_s = sum(r["choices"][m]["ref_len_strict"] for r in rows)
        ed_s = sum(r["choices"][m]["edits_strict"] for r in rows)
        ref_n = sum(r["choices"][m]["ref_len_normnum_v2"] for r in rows)
        ed_n = sum(r["choices"][m]["edits_normnum_v2"] for r in rows)
        base_ed = sum(r["choices"][base]["edits_strict"] for r in rows)
        w = sum(1 for r in rows if r["choices"][m]["edits_strict"] < r["choices"][base]["edits_strict"])
        t = sum(1 for r in rows if r["choices"][m]["edits_strict"] == r["choices"][base]["edits_strict"])
        l = sum(1 for r in rows if r["choices"][m]["edits_strict"] > r["choices"][base]["edits_strict"])
        lats = [r["choices"][m]["latency_seconds"] for r in rows]
        ci = [0.0, 0.0] if m == base else bootstrap_ci(rows, m, base)
        out[m] = {
            "n": len(rows),
            "strict_edits": ed_s,
            "strict_cer_pct": round(100.0 * ed_s / max(ref_s, 1), 3),
            "normnum_cer_pct": round(100.0 * ed_n / max(ref_n, 1), 3),
            "delta_vs_base": ed_s - base_ed,
            "wtl_vs_base": [w, t, l],
            "ci95_pp": ci,
            "mean_lat_s": round(float(np.mean(lats)), 3),
            "rtf": round(float(np.sum(lats) / max(dur_sum, 1e-3)), 4),
        }
    return out


def print_block(title: str, stats: dict):
    print(f"=== {title} ===")
    for m, rec in stats.items():
        ci = rec["ci95_pp"]
        print(
            f"  {m:28s} Strict={rec['strict_cer_pct']:.3f}% ({rec['strict_edits']:4d}, {rec['delta_vs_base']:+4d}) "
            f"NormNum={rec['normnum_cer_pct']:.3f}% W/T/L={str(rec['wtl_vs_base']):12s} "
            f"CI=[{ci[0]:+.3f}, {ci[1]:+.3f}] lat={rec['mean_lat_s']:.2f}s"
        )
    print()


def eval_holdout84() -> dict:
    sources = [
        ("holdout_all", ROOT / "results/holdout_all/per_sample.jsonl"),
        ("wave2_holdout", ROOT / "results/wave2_holdout/per_sample.jsonl"),
        ("wave4_holdout", ROOT / "results/wave4_holdout/per_sample.jsonl"),
        ("final_holdout_84", ROOT / "results/final_holdout_84/per_sample.jsonl"),
        ("final_holdout_84_raw", ROOT / "results/final_holdout_84_raw/per_sample.jsonl"),
        ("wave6_msle3_holdout", ROOT / "results/wave6_msle3_holdout/per_sample.jsonl"),
    ]
    merged: dict[str, dict] = {}
    for _, p in sources:
        for sid, row in load_jsonl_map(p).items():
            if sid not in merged:
                merged[sid] = {"sample": row["sample"], "choices": {}}
            for k, v in row["choices"].items():
                # Keep first clean g1, overwrite/add new v4 methods
                if k == "g1" and "g1" in merged[sid]["choices"]:
                    continue
                merged[sid]["choices"][k] = v

    rows = [merged[sid] for sid in sorted(merged)]
    order = [
        "native", "g1", "kaiser_lp_100",
        "wsola_092", "resample_092", "resample_106",
        "hp_rms_092", "hp_rms_092_backctx",
        "msle_raw_100_092", "msle_raw_100_092_backctx",
        "msle_rms_100_092", "msle_rms_100_092_backctx",
        "msle_hp_100_092", "msle_hp_100_092_backctx",
        "msle_hp_092_106", "msle_hp_092_106_backctx",
        "msle_092_106", "msle_092_106_backctx",
        "msle3_raw_092_100_106", "msle3_raw_092_100_106_backctx",
        "msle3_hp_092_100_106", "msle3_hp_092_100_106_backctx",
    ]
    methods = [m for m in order if all(m in r["choices"] for r in rows)]
    strata = [
        (f"ALL Unseen Holdout (n={len(rows)})", lambda r: True),
        ("Unseen Short <=15s (n=27)", lambda r: r["sample"]["duration_s"] <= 15.0),
        ("Unseen Medium 15-35s (n=27)", lambda r: 15.0 < r["sample"]["duration_s"] <= 35.0),
        ("Unseen Long >35s (n=30)", lambda r: r["sample"]["duration_s"] > 35.0),
    ]
    out = {"n": len(rows), "methods": methods, "strata": {}}
    for title, pred in strata:
        sub = [r for r in rows if pred(r)]
        st = summarize_group(sub, methods, base="g1")
        out["strata"][title] = st
        print_block(title, st)
    return out


def eval_long86() -> dict:
    w3 = load_jsonl_map(ROOT / "results/wave3_ctx/per_sample.jsonl")
    w6 = load_jsonl_map(ROOT / "results/wave6_synergy/per_sample.jsonl")
    merged: dict[str, dict] = {}
    for sid, row in w3.items():
        merged[sid] = {"sample": row["sample"], "choices": dict(row["choices"])}
    for sid, row in w6.items():
        if sid in merged:
            merged[sid]["choices"].update(row["choices"])

    rows = [merged[sid] for sid in sorted(merged)]
    order = [
        "g1", "g1_back_ctx_seg0", "g1_llm_ctx_seg0", "g1_llm_ctx_full",
        "msle_hp_100_092", "msle_hp_100_092_llm_seg0", "msle_hp_100_092_llm_full",
        "msle3_hp_092_100_106", "msle3_hp_092_100_106_backctx",
    ]
    methods = [m for m in order if all(m in r["choices"] for r in rows)]
    strata = [
        (f"ALL Long >35s (n={len(rows)})", lambda r: True),
        ("v2 Long >35s (n=56)", lambda r: r["sample"].get("source_pool") == "v2"),
        ("v2 FIN-CH Long >35s (n=40)", lambda r: r["sample"].get("dataset") == "finch_long"),
        ("v2 AISHELL-4 Long >35s (n=16)", lambda r: r["sample"].get("dataset") == "aishell4_test36"),
        ("Unseen MagicData Long >35s (n=30)", lambda r: r["sample"].get("source_pool") == "ind"),
    ]
    out = {"n": len(rows), "methods": methods, "strata": {}}
    for title, pred in strata:
        sub = [r for r in rows if pred(r)]
        st = summarize_group(sub, methods, base="g1")
        out["strata"][title] = st
        print_block(title, st)
    return out


def main():
    summary = {
        "holdout84": eval_holdout84(),
        "long86": eval_long86(),
    }
    out_path = ROOT / "results/holdout84_and_long86_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
