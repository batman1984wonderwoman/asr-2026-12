"""Full 996-sample v2 + 84-sample Independent Holdout unified evaluator (including FIN-CH B-CER & plots)."""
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
try:
    from metrics_bcer import compute_bcer_records
except ImportError:
    compute_bcer_records = None


def load_v2_baselines() -> dict[str, dict[str, dict]]:
    by_id: dict[str, dict[str, dict]] = defaultdict(dict)
    for line in (V2 / "results/per_sample.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by_id[r["sample_id"]][r["scheme"]] = r
    return by_id


def eval_full996():
    v2 = load_v2_baselines()
    manifest = [json.loads(l) for l in (V2 / "data/manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    f_hp_path = ROOT / "results/full996/per_sample.jsonl"
    f_raw_path = ROOT / "results/full996_raw/per_sample.jsonl"
    f_rms_path = ROOT / "results/full996_rms/per_sample.jsonl"
    f_hp = {json.loads(l)["sample"]["sample_id"]: json.loads(l) for l in f_hp_path.read_text(encoding="utf-8").splitlines() if l.strip()} if f_hp_path.is_file() else {}
    f_raw = {json.loads(l)["sample"]["sample_id"]: json.loads(l) for l in f_raw_path.read_text(encoding="utf-8").splitlines() if l.strip()} if f_raw_path.is_file() else {}
    f_rms = {json.loads(l)["sample"]["sample_id"]: json.loads(l) for l in f_rms_path.read_text(encoding="utf-8").splitlines() if l.strip()} if f_rms_path.is_file() else {}

    # Build unified per-sample records
    unified = []
    for row in manifest:
        sid = row["sample_id"]
        ch = {}
        for scheme, alias in (("qwen_native", "qwen_native"), ("qwen_g1", "g1"), ("firered_aed", "firered_aed")):
            if scheme in v2[sid]:
                ch[alias] = v2[sid][scheme]
        if sid in f_hp:
            for k, v in f_hp[sid]["choices"].items():
                ch[k] = v
        if sid in f_raw:
            for k, v in f_raw[sid]["choices"].items():
                ch[k] = v
        if sid in f_rms:
            for k, v in f_rms[sid]["choices"].items():
                ch[k] = v
        unified.append({"sample": row, "choices": ch})

    methods = [
        m for m in (
            "qwen_native", "g1", "firered_aed",
            "resample_092", "resample_092_backctx",
            "hp_rms_092", "hp_rms_092_backctx",
            "msle_hp_100_092", "msle_hp_100_092_backctx",
            "msle_rms_100_092", "msle_rms_100_092_backctx",
            "msle_092_106", "msle_092_106_backctx",
        )
        if all(m in r["choices"] for r in unified)
    ]
    print(f"Unified FULL 996 evaluation across {len(methods)} complete systems: {methods}\n")

    strata = [
        ("ALL 996 (Full v2 Benchmark)", lambda r: True),
        ("Short <=15s (n=897)", lambda r: r["sample"]["duration_s"] <= 15.0),
        ("Medium 15-35s (n=43)", lambda r: 15.0 < r["sample"]["duration_s"] <= 35.0),
        ("Long >35s (n=56)", lambda r: r["sample"]["duration_s"] > 35.0),
        ("SpeechIO+MUSAN (n=600)", lambda r: r["sample"]["dataset"] == "speechio_musan"),
        ("SpeechIO 10dB Noise (n=100)", lambda r: r["sample"].get("condition") == "noise_10db"),
        ("SpeechIO 5dB Noise (n=100)", lambda r: r["sample"].get("condition") == "noise_5db"),
        ("FIN-CH Short (n=300)", lambda r: r["sample"]["dataset"] == "finch_short"),
        ("FIN-CH Long (n=60)", lambda r: r["sample"]["dataset"] == "finch_long"),
        ("AISHELL-4 Far-field (n=36)", lambda r: r["sample"]["dataset"] == "aishell4_test36"),
    ]

    summary = {"methods": methods, "strata": {}, "finch_bcer": {}}
    for title, pred in strata:
        sub = [r for r in unified if pred(r)]
        dur_sum = sum(r["sample"]["duration_s"] for r in sub)
        print(f"=== {title} ===")
        st_out = {}
        for m in methods:
            ref_s = sum(r["choices"][m]["ref_len_strict"] for r in sub)
            ed_s = sum(r["choices"][m]["edits_strict"] for r in sub)
            sub_s = sum(r["choices"][m]["sub_strict"] for r in sub)
            del_s = sum(r["choices"][m]["del_strict"] for r in sub)
            ins_s = sum(r["choices"][m]["ins_strict"] for r in sub)
            ref_n = sum(r["choices"][m]["ref_len_normnum_v2"] for r in sub)
            ed_n = sum(r["choices"][m]["edits_normnum_v2"] for r in sub)
            g1_ed = sum(r["choices"]["g1"]["edits_strict"] for r in sub)
            w = sum(1 for r in sub if r["choices"][m]["edits_strict"] < r["choices"]["g1"]["edits_strict"])
            t = sum(1 for r in sub if r["choices"][m]["edits_strict"] == r["choices"]["g1"]["edits_strict"])
            l = sum(1 for r in sub if r["choices"][m]["edits_strict"] > r["choices"]["g1"]["edits_strict"])
            lats = [r["choices"][m]["latency_seconds"] for r in sub]
            ci = [0.0, 0.0] if m == "g1" else bootstrap_ci(sub, m, "g1")
            rec = {
                "n": len(sub),
                "strict_edits": ed_s,
                "strict_cer_pct": round(100.0 * ed_s / max(ref_s, 1), 3),
                "normnum_cer_pct": round(100.0 * ed_n / max(ref_n, 1), 3),
                "delta_vs_g1": ed_s - g1_ed,
                "sdi": [sub_s, del_s, ins_s],
                "wtl_vs_g1": [w, t, l],
                "ci95_pp": ci,
                "mean_lat_s": round(float(np.mean(lats)), 3),
                "p95_lat_s": round(float(np.percentile(lats, 95)), 3),
                "rtf": round(float(np.sum(lats) / max(dur_sum, 1e-3)), 4),
            }
            st_out[m] = rec
            ci_str = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
            print(
                f"  {m:24s} Strict={rec['strict_cer_pct']:.3f}% ({ed_s:4d}, {rec['delta_vs_g1']:+4d}) "
                f"NormNum={rec['normnum_cer_pct']:.3f}% W/T/L={str(rec['wtl_vs_g1']):14s} "
                f"CI={ci_str:17s} lat={rec['mean_lat_s']:.2f}s (P95={rec['p95_lat_s']:.2f}s) RTF={rec['rtf']:.4f}"
            )
        summary["strata"][title] = st_out
        print()

    # Compute official FIN-CH Short B-CER & Derived FIN-CH Long B-CER
    if compute_bcer_records is not None:
        for ds_name in ("finch_short", "finch_long"):
            sub = [r for r in unified if r["sample"]["dataset"] == ds_name]
            print(f"=== FIN-CH B-CER ({ds_name}, n={len(sub)}) ===")
            b_out = {}
            for m in methods:
                records = [
                    {
                        "sample_id": r["sample"]["sample_id"],
                        "reference": r["sample"]["reference"],
                        "prediction": r["choices"][m]["prediction"],
                        "entities": r["sample"].get("entities") or [],
                    }
                    for r in sub
                ]
                bres = compute_bcer_records(records)
                b_out[m] = {k: v for k, v in bres.items() if k != "per_sample"}
                print(
                    f"  {m:24s} B-CER={bres['b_cer_pct']:.2f}%  HotwordRecall={bres['hotword_recall_pct']:.2f}%  "
                    f"U-CER={bres['u_cer_pct']:.2f}%  Giga-CER={bres['giga_cer_pct']:.2f}%"
                )
            summary["finch_bcer"][ds_name] = b_out
            print()

    out_path = ROOT / "results/full996_unified_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved full unified summary to {out_path}")


if __name__ == "__main__":
    eval_full996()
