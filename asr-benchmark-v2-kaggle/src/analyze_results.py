"""Local Step 7 analysis: aggregate JSONL outputs, compute B-CER, semantic audit, CSV tables, and charts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.kaggle_paths import load_jsonl, write_jsonl
from src.metrics import eval_sample_metrics
from src.metrics_bcer import compute_bcer_records
from src.semantic_audit import audit_sample_semantics, detect_g1_context_effect

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"


def _micro_cer(rows: List[Dict[str, Any]], mode: str = "normnum_v2") -> float:
    ref_k = "ref_len_strict" if mode == "strict" else "ref_len_normnum_v2"
    ed_k = "edits_strict" if mode == "strict" else "edits_normnum_v2"
    tot_r = sum(int(r[ref_k]) for r in rows)
    tot_e = sum(int(r[ed_k]) for r in rows)
    return round(tot_e / max(1, tot_r) * 100.0, 4)


def _dur_bucket(d: float) -> str:
    if d < 15.0:
        return "01_1-15s"
    if d <= 35.0:
        return "02_15-35s"
    if d <= 45.0:
        return "03_35-45s"
    return "04_45-60s"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_jsonl(DATA_DIR / "manifest.jsonl")
    manifest_ids = [r["sample_id"] for r in manifest]
    n_total = len(manifest)

    rows_a = load_jsonl(RESULTS_DIR / "qwen_eval" / "qwen_a_per_sample.jsonl")
    rows_b = load_jsonl(RESULTS_DIR / "qwen_eval" / "qwen_b_per_sample.jsonl")
    rows_c = load_jsonl(RESULTS_DIR / "firered_eval" / "firered_c_per_sample.jsonl")

    qwen_meta = json.loads((RESULTS_DIR / "qwen_eval" / "qwen_eval_meta.json").read_text(encoding="utf-8"))
    fr_meta = json.loads((RESULTS_DIR / "firered_eval" / "firered_eval_meta.json").read_text(encoding="utf-8"))

    by_scheme: Dict[str, Dict[str, Dict[str, Any]]] = {
        "qwen_native": {r["sample_id"]: r for r in rows_a},
        "qwen_g1": {r["sample_id"]: r for r in rows_b},
        "firered_aed": {r["sample_id"]: r for r in rows_c},
    }

    for sname, mp in by_scheme.items():
        assert set(mp.keys()) == set(manifest_ids), (
            f"1:1 alignment mismatch for {sname}: {len(mp)} vs {n_total}"
        )

    # Verify local metric consistency and save unified per_sample.jsonl
    unified_rows: List[Dict[str, Any]] = []
    for sname in ("qwen_native", "qwen_g1", "firered_aed"):
        for sid in manifest_ids:
            r = dict(by_scheme[sname][sid])
            check_m = eval_sample_metrics(r["reference"], r["prediction"])
            assert r["edits_strict"] == check_m["edits_strict"], f"Strict CER mismatch {sname}/{sid}"
            assert r["edits_normnum_v2"] == check_m["edits_normnum_v2"], f"NormNum v2 mismatch {sname}/{sid}"
            r["dur_bucket"] = _dur_bucket(float(r["duration_s"]))
            unified_rows.append(r)

    write_jsonl(RESULTS_DIR / "per_sample.jsonl", unified_rows)
    print(f"Verified 1:1 alignment & metrics across {len(unified_rows)} rows ({n_total} x 3 schemes).")

    # --- 1. B-CER Breakdown (FIN-CH Short Official vs FIN-CH Long Derived) ---
    bcer_rows: List[Dict[str, Any]] = []
    bcer_lookup: Dict[tuple[str, str], Dict[str, Any]] = {}
    for sname in ("qwen_native", "qwen_g1", "firered_aed"):
        for ds, label in [("finch_short", "Official FIN-CH Short"), ("finch_long", "Derived FIN-CH Long")]:
            sub = [by_scheme[sname][sid] for sid in manifest_ids if by_scheme[sname][sid]["dataset"] == ds]
            res = compute_bcer_records(sub)
            bcer_lookup[(sname, ds)] = res
            bcer_rows.append({
                "scheme": sname,
                "dataset": ds,
                "metric_type": label,
                "n_samples": res["n_samples"],
                "entity_sample_count": res["entity_sample_count"],
                "total_entity_mentions": res["total_entity_mentions"],
                "b_ref_chars": res["b_ref_chars"],
                "u_ref_chars": res["u_ref_chars"],
                "giga_cer_pct": res["giga_cer_pct"],
                "u_cer_pct": res["u_cer_pct"],
                "b_cer_pct": res["b_cer_pct"],
                "hotword_recall_pct": res["hotword_recall_pct"],
                "tp": res["hotword"]["tp"],
                "fp": res["hotword"]["fp"],
                "fn": res["hotword"]["fn"],
                "tn": res["hotword"]["tn"],
            })
    pd.DataFrame(bcer_rows).to_csv(RESULTS_DIR / "bcer_breakdown.csv", index=False)

    # --- 2. Overall Summary Table (12 core metrics) ---
    summary_rows: List[Dict[str, Any]] = []
    for sname in ("qwen_native", "qwen_g1", "firered_aed"):
        items = [by_scheme[sname][sid] for sid in manifest_ids]
        lats = [float(x["latency_seconds"]) for x in items]
        tot_dur = sum(float(x["duration_s"]) for x in items)
        tot_lat = sum(lats)

        sio = [x for x in items if x["dataset"] == "speechio_musan"]
        fs = [x for x in items if x["dataset"] == "finch_short"]
        fl = [x for x in items if x["dataset"] == "finch_long"]
        a4 = [x for x in items if x["dataset"] == "aishell4_test36"]
        gt35 = [x for x in items if float(x["duration_s"]) > 35.0]

        if sname in ("qwen_native", "qwen_g1"):
            vram_alloc = qwen_meta["peak_vram_allocated_gb"]
            vram_resv = qwen_meta["peak_vram_reserved_gb"]
        else:
            vram_alloc = fr_meta["peak_vram_allocated_gb"]
            vram_resv = fr_meta["peak_vram_reserved_gb"]

        anom_missing = sum(1 for x in items if x.get("missing_output"))
        anom_empty = sum(1 for x in items if x.get("empty_output") or not str(x["prediction"]).strip())
        anom_trunc = sum(
            1 for x in items
            if x.get("truncation") or any(ev.get("type") == "hit_max_tokens" for ev in x.get("events", []) if isinstance(ev, dict))
        )
        anom_exc = sum(
            1 for x in items
            if x.get("exception") or any(str(ev.get("type", "")).startswith("exception") for ev in x.get("events", []) if isinstance(ev, dict))
        )

        summary_rows.append({
            "scheme": sname,
            "n_samples": len(items),
            "overall_strict_cer_pct": _micro_cer(items, "strict"),
            "overall_normnum_cer_v2_pct": _micro_cer(items, "normnum_v2"),
            "speechio_normnum_v2_pct": _micro_cer(sio, "normnum_v2"),
            "finch_short_normnum_v2_pct": _micro_cer(fs, "normnum_v2"),
            "finch_short_bcer_pct": bcer_lookup[(sname, "finch_short")]["b_cer_pct"],
            "finch_short_hw_recall_pct": bcer_lookup[(sname, "finch_short")]["hotword_recall_pct"],
            "finch_long_normnum_v2_pct": _micro_cer(fl, "normnum_v2"),
            "finch_long_derived_bcer_pct": bcer_lookup[(sname, "finch_long")]["b_cer_pct"],
            "aishell4_reg_normnum_v2_pct": _micro_cer(a4, "normnum_v2"),
            "gt35s_normnum_v2_pct": _micro_cer(gt35, "normnum_v2"),
            "mean_latency_s": round(float(np.mean(lats)), 4),
            "p95_latency_s": round(float(np.quantile(lats, 0.95)), 4),
            "rtf_equiv": round(tot_lat / max(tot_dur, 0.05), 4),
            "gt35s_mean_latency_s": round(float(np.mean([float(x["latency_seconds"]) for x in gt35])), 4) if gt35 else 0.0,
            "peak_vram_alloc_gb": vram_alloc,
            "peak_vram_reserved_gb": vram_resv,
            "missing_output": anom_missing,
            "empty_output": anom_empty,
            "truncation": anom_trunc,
            "exception": anom_exc,
        })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(RESULTS_DIR / "summary.csv", index=False)

    # --- 3. Duration Breakdown + G1 Win/Tie/Loss ---
    dur_rows: List[Dict[str, Any]] = []
    for sname in ("qwen_native", "qwen_g1", "firered_aed"):
        items = [by_scheme[sname][sid] for sid in manifest_ids]
        for bkt in sorted({_dur_bucket(float(x["duration_s"])) for x in items}):
            sub = [x for x in items if _dur_bucket(float(x["duration_s"])) == bkt]
            dur_rows.append({
                "scheme": sname,
                "dur_bucket": bkt,
                "n_samples": len(sub),
                "total_dur_s": round(sum(float(x["duration_s"]) for x in sub), 2),
                "strict_cer_pct": _micro_cer(sub, "strict"),
                "normnum_cer_v2_pct": _micro_cer(sub, "normnum_v2"),
                "mean_latency_s": round(float(np.mean([float(x["latency_seconds"]) for x in sub])), 4),
                "rtf": round(sum(float(x["latency_seconds"]) for x in sub) / max(0.05, sum(float(x["duration_s"]) for x in sub)), 4),
            })
        for grp_label, pred_fn in [
            ("<=35s", lambda x: float(x["duration_s"]) <= 35.0),
            (">35s", lambda x: float(x["duration_s"]) > 35.0),
        ]:
            sub = [x for x in items if pred_fn(x)]
            dur_rows.append({
                "scheme": sname,
                "dur_bucket": grp_label,
                "n_samples": len(sub),
                "total_dur_s": round(sum(float(x["duration_s"]) for x in sub), 2),
                "strict_cer_pct": _micro_cer(sub, "strict"),
                "normnum_cer_v2_pct": _micro_cer(sub, "normnum_v2"),
                "mean_latency_s": round(float(np.mean([float(x["latency_seconds"]) for x in sub])), 4),
                "rtf": round(sum(float(x["latency_seconds"]) for x in sub) / max(0.05, sum(float(x["duration_s"]) for x in sub)), 4),
            })
    pd.DataFrame(dur_rows).to_csv(RESULTS_DIR / "duration_breakdown.csv", index=False)

    # G1 Win/Tie/Loss vs A on >35s and FireRed vs A/B
    gt35_ids = [sid for sid in manifest_ids if float(by_scheme["qwen_native"][sid]["duration_s"]) > 35.0]
    g1_wtl = {"improved": 0, "tied": 0, "degraded": 0, "net_edits": 0}
    c_vs_a_wtl = {"improved": 0, "tied": 0, "degraded": 0, "net_edits": 0}
    for sid in gt35_ids:
        ea = int(by_scheme["qwen_native"][sid]["edits_normnum_v2"])
        eb = int(by_scheme["qwen_g1"][sid]["edits_normnum_v2"])
        ec = int(by_scheme["firered_aed"][sid]["edits_normnum_v2"])
        if eb < ea:
            g1_wtl["improved"] += 1
        elif eb > ea:
            g1_wtl["degraded"] += 1
        else:
            g1_wtl["tied"] += 1
        g1_wtl["net_edits"] += (eb - ea)

        if ec < ea:
            c_vs_a_wtl["improved"] += 1
        elif ec > ea:
            c_vs_a_wtl["degraded"] += 1
        else:
            c_vs_a_wtl["tied"] += 1
        c_vs_a_wtl["net_edits"] += (ec - ea)

    # --- 4. Condition & Paired Noise Breakdown ---
    cond_rows: List[Dict[str, Any]] = []
    paired_pids = {
        r["parent_sample_id"]
        for r in manifest
        if r["dataset"] == "speechio_musan" and r["condition"] == "noise_5db"
    }
    for sname in ("qwen_native", "qwen_g1", "firered_aed"):
        items = [by_scheme[sname][sid] for sid in manifest_ids]
        for ds in ("finch_short", "finch_long", "aishell4_test36", "speechio_musan"):
            sub_ds = [x for x in items if x["dataset"] == ds]
            for cond in sorted({x["condition"] for x in sub_ds}):
                sub = [x for x in sub_ds if x["condition"] == cond]
                cond_rows.append({
                    "scheme": sname,
                    "group": f"{ds}:{cond}",
                    "n_samples": len(sub),
                    "strict_cer_pct": _micro_cer(sub, "strict"),
                    "normnum_cer_v2_pct": _micro_cer(sub, "normnum_v2"),
                    "mean_latency_s": round(float(np.mean([float(x["latency_seconds"]) for x in sub])), 4),
                })
        # Paired 100 SpeechIO subset across original / noise_10db / noise_5db
        for cond in ("original", "noise_10db", "noise_5db"):
            sub = [
                x for x in items
                if x["dataset"] == "speechio_musan"
                and x["parent_sample_id"] in paired_pids
                and x["condition"] == cond
            ]
            cond_rows.append({
                "scheme": sname,
                "group": f"speechio_paired100:{cond}",
                "n_samples": len(sub),
                "strict_cer_pct": _micro_cer(sub, "strict"),
                "normnum_cer_v2_pct": _micro_cer(sub, "normnum_v2"),
                "mean_latency_s": round(float(np.mean([float(x["latency_seconds"]) for x in sub])), 4),
            })
    pd.DataFrame(cond_rows).to_csv(RESULTS_DIR / "condition_breakdown.csv", index=False)

    # --- 5. Special Experiments: RMS & Batch ---
    rms_path = RESULTS_DIR / "special_eval" / "special_rms_details.jsonl"
    if rms_path.is_file():
        rms_details = load_jsonl(rms_path)
        rms_df = pd.DataFrame(rms_details)
        rms_agg = []
        for (model, grp, vol_cond, fe), sub in rms_df.groupby(["model", "rms_group", "vol_condition", "frontend"]):
            sub_list = sub.to_dict("records")
            rms_agg.append({
                "model": model,
                "rms_group": grp,
                "vol_condition": vol_cond,
                "frontend": fe,
                "n_samples": len(sub),
                "mean_input_dbfs": round(float(sub["input_dbfs"].mean()), 2),
                "mean_output_dbfs": round(float(sub["output_dbfs"].mean()), 2),
                "mean_gain_db": round(float(sub["gain_db"].mean()), 2),
                "mean_fe_ms": round(float(sub["fe_ms"].mean()), 3),
                "strict_cer_pct": _micro_cer(sub_list, "strict"),
                "normnum_cer_v2_pct": _micro_cer(sub_list, "normnum_v2"),
                "empty_outputs": int(sub.get("empty_output", pd.Series([False]*len(sub))).sum()) if "empty_output" in sub else int((sub["prediction"].str.strip() == "").sum()),
            })
        pd.DataFrame(rms_agg).to_csv(RESULTS_DIR / "special_rms.csv", index=False)

    batch_path = RESULTS_DIR / "special_eval" / "special_batch_results.json"
    if batch_path.is_file():
        batch_data = json.loads(batch_path.read_text(encoding="utf-8"))
        pd.DataFrame(batch_data).to_csv(RESULTS_DIR / "special_batch.csv", index=False)

    # --- 6. Semantic Audit & Compliance Cases ---
    semantic_cases: List[Dict[str, Any]] = []
    for sid in manifest_ids:
        ra = by_scheme["qwen_native"][sid]
        rb = by_scheme["qwen_g1"][sid]
        rc = by_scheme["firered_aed"][sid]
        ents = ra.get("entities", [])

        aud_a = audit_sample_semantics(ra["reference"], ra["prediction"], entities=ents)
        aud_b = audit_sample_semantics(rb["reference"], rb["prediction"], entities=ents)
        aud_c = audit_sample_semantics(rc["reference"], rc["prediction"], entities=ents)
        g1_eff = detect_g1_context_effect(ra, rb)

        if aud_a["has_semantic_risk"] or aud_b["has_semantic_risk"] or aud_c["has_semantic_risk"] or g1_eff is not None:
            semantic_cases.append({
                "sample_id": sid,
                "dataset": ra["dataset"],
                "condition": ra["condition"],
                "duration_s": ra["duration_s"],
                "reference": ra["reference"],
                "entities": ents,
                "qwen_native": {"text": ra["prediction"], "edits_v2": ra["edits_normnum_v2"], **aud_a},
                "qwen_g1": {"text": rb["prediction"], "edits_v2": rb["edits_normnum_v2"], **aud_b},
                "firered_aed": {"text": rc["prediction"], "edits_v2": rc["edits_normnum_v2"], **aud_c},
                "g1_context_effect": g1_eff,
                "max_edits_spread": max(
                    abs(ra["edits_normnum_v2"] - rc["edits_normnum_v2"]),
                    abs(rb["edits_normnum_v2"] - rc["edits_normnum_v2"]),
                    abs(ra["edits_normnum_v2"] - rb["edits_normnum_v2"]),
                ),
            })
    write_jsonl(RESULTS_DIR / "semantic_cases.jsonl", semantic_cases)

    # --- 7. Figures ---
    rms_df_out = pd.read_csv(RESULTS_DIR / "special_rms.csv") if (RESULTS_DIR / "special_rms.csv").is_file() else pd.DataFrame()
    batch_df_out = pd.read_csv(RESULTS_DIR / "special_batch.csv") if (RESULTS_DIR / "special_batch.csv").is_file() else pd.DataFrame()
    _generate_figures(sum_df, pd.DataFrame(dur_rows), pd.DataFrame(bcer_rows), pd.DataFrame(cond_rows), rms_df_out, batch_df_out)

    analysis_meta = {
        "total_samples": n_total,
        "gt35_count": len(gt35_ids),
        "g1_vs_a_gt35_wtl": g1_wtl,
        "firered_vs_a_gt35_wtl": c_vs_a_wtl,
        "semantic_cases_total": len(semantic_cases),
    }
    (RESULTS_DIR / "analysis_summary.json").write_text(
        json.dumps(analysis_meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Analysis complete:", json.dumps(analysis_meta, ensure_ascii=False))


def _generate_figures(
    sum_df: pd.DataFrame,
    dur_df: pd.DataFrame,
    bcer_df: pd.DataFrame,
    cond_df: pd.DataFrame,
    rms_df: pd.DataFrame = pd.DataFrame(),
    batch_df: pd.DataFrame = pd.DataFrame(),
) -> None:
    plt.rcParams["axes.unicode_minus"] = False

    # Fig 1: NormNum CER v2 across datasets
    fig, ax = plt.subplots(figsize=(9, 5))
    datasets_cols = [
        ("overall_normnum_cer_v2_pct", "Overall"),
        ("speechio_normnum_v2_pct", "SpeechIO+MUSAN"),
        ("finch_short_normnum_v2_pct", "FIN-CH Short"),
        ("finch_long_normnum_v2_pct", "FIN-CH Long"),
        ("aishell4_reg_normnum_v2_pct", "AISHELL-4 Reg36"),
    ]
    x = np.arange(len(datasets_cols))
    w = 0.25
    colors = {"qwen_native": "#4C78A8", "qwen_g1": "#F58518", "firered_aed": "#54A24B"}
    labels = {"qwen_native": "A: Qwen3-1.7B Native", "qwen_g1": "B: Qwen3-1.7B + G1", "firered_aed": "C: FireRedASR2-AED"}
    for idx, sname in enumerate(["qwen_native", "qwen_g1", "firered_aed"]):
        row = sum_df[sum_df["scheme"] == sname].iloc[0]
        vals = [float(row[col]) for col, _ in datasets_cols]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=labels[sname], color=colors[sname])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in datasets_cols])
    ax.set_ylabel("NormNum CER v2 (%)")
    ax.set_title("ASR Benchmark v2: NormNum CER v2 Across Subsets")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cer_by_dataset.png", dpi=160)
    plt.close(fig)

    # Fig 2: Duration buckets
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bkts = ["01_1-15s", "02_15-35s", "03_35-45s", "04_45-60s"]
    bkt_labels = ["1-15s", "15-35s", "35-45s", "45-60s"]
    x2 = np.arange(len(bkts))
    for idx, sname in enumerate(["qwen_native", "qwen_g1", "firered_aed"]):
        sub = dur_df[(dur_df["scheme"] == sname) & (dur_df["dur_bucket"].isin(bkts))].set_index("dur_bucket")
        vals = [float(sub.loc[b, "normnum_cer_v2_pct"]) if b in sub.index else 0.0 for b in bkts]
        ax.plot(x2, vals, marker="o", linewidth=2, label=labels[sname], color=colors[sname])
    ax.set_xticks(x2)
    ax.set_xticklabels(bkt_labels)
    ax.set_ylabel("NormNum CER v2 (%)")
    ax.set_title("ASR Benchmark v2: Accuracy vs Audio Duration")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cer_by_duration.png", dpi=160)
    plt.close(fig)

    # Fig 3: FIN-CH B-CER vs U-CER
    fig, ax = plt.subplots(figsize=(8, 4.8))
    groups = [("finch_short", "Short (Official B-CER)"), ("finch_long", "Long (Derived B-CER)")]
    x3 = np.arange(len(groups))
    for idx, sname in enumerate(["qwen_native", "qwen_g1", "firered_aed"]):
        vals = []
        for ds, _ in groups:
            sub = bcer_df[(bcer_df["scheme"] == sname) & (bcer_df["dataset"] == ds)]
            vals.append(float(sub.iloc[0]["b_cer_pct"]) if len(sub) else 0.0)
        bars = ax.bar(x3 + (idx - 1) * w, vals, width=w, label=labels[sname], color=colors[sname])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x3)
    ax.set_xticklabels([g[1] for g in groups])
    ax.set_ylabel("B-CER (%)")
    ax.set_title("FIN-CH Financial Entity B-CER Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "finch_bcer.png", dpi=160)
    plt.close(fig)

    # Fig 4: Paired 100 SpeechIO Noise Robustness
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    nconds = ["speechio_paired100:original", "speechio_paired100:noise_10db", "speechio_paired100:noise_5db"]
    nlabels = ["Original (Clean)", "Noise 10dB", "Noise 5dB"]
    x4 = np.arange(len(nconds))
    for sname in ["qwen_native", "firered_aed"]:
        sub = cond_df[(cond_df["scheme"] == sname) & (cond_df["group"].isin(nconds))].set_index("group")
        vals = [float(sub.loc[c, "normnum_cer_v2_pct"]) if c in sub.index else 0.0 for c in nconds]
        ax.plot(x4, vals, marker="s", linewidth=2, label=labels[sname], color=colors[sname])
    ax.set_xticks(x4)
    ax.set_xticklabels(nlabels)
    ax.set_ylabel("NormNum CER v2 (%)")
    ax.set_title("SpeechIO 100-Pair MUSAN Noise Robustness")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "noise_robustness.png", dpi=160)
    plt.close(fig)

    # Fig 5: Batch throughput & Peak VRAM
    if not batch_df.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        bs_list = [1, 4, 8]
        xb = np.arange(len(bs_list))
        for idx, (mkey, mlbl, col) in enumerate([
            ("qwen_native", "Qwen3-ASR-1.7B (FP16)", "#4C78A8"),
            ("firered_aed", "FireRedASR2-AED (FP32)", "#54A24B"),
        ]):
            sub = batch_df[batch_df["model"] == mkey].set_index("batch_size")
            tp = [float(sub.loc[b, "throughput_x"]) if b in sub.index else 0.0 for b in bs_list]
            vram = [float(sub.loc[b, "peak_vram_allocated_gb"]) if b in sub.index else 0.0 for b in bs_list]
            anom = [int(sub.loc[b, "anomalies"]) if b in sub.index else 0 for b in bs_list]
            bars1 = ax1.bar(xb + (idx - 0.5) * 0.35, tp, width=0.35, label=mlbl, color=col)
            for b, a in zip(bars1, anom):
                lbl_txt = f"{b.get_height():.1f}x" + (f"\n(OOM:{a})" if a > 0 else "")
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, lbl_txt, ha="center", va="bottom", fontsize=8)
            bars2 = ax2.bar(xb + (idx - 0.5) * 0.35, vram, width=0.35, label=mlbl, color=col)
            for b in bars2:
                ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)
        ax1.set_xticks(xb)
        ax1.set_xticklabels([f"bs={b}" for b in bs_list])
        ax1.set_ylabel("Throughput (Audio Sec / Wall Sec)")
        ax1.set_title("Batch Throughput on 32 Samples (T4 15GB)")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.set_xticks(xb)
        ax2.set_xticklabels([f"bs={b}" for b in bs_list])
        ax2.set_ylabel("Peak VRAM Allocated (GB)")
        ax2.set_title("Batch Peak VRAM Allocated on T4 (14.56 GB Cap)")
        ax2.axhline(14.56, color="red", linestyle=":", linewidth=1.2, label="T4 14.56 GB")
        ax2.legend(fontsize=8)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "batch_throughput.png", dpi=160)
        plt.close(fig)

    # Fig 6: RMS Volume Normalization
    if not rms_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        cond_pairs = [
            ("normal_vol", "original", "Normal\n(-17.2 dBFS)"),
            ("normal_vol", "att_25db", "Normal -25dB\n(-42.2 dBFS)"),
            ("natural_low_vol", "original", "Far-Field Low\n(-42.1 dBFS)"),
            ("natural_low_vol", "att_25db", "Far-Field -25dB\n(-67.1 dBFS)"),
        ]
        xr = np.arange(len(cond_pairs))
        w4 = 0.2
        series = [
            ("qwen_native", "raw", "Qwen Raw", "#4C78A8"),
            ("qwen_native", "rms_norm", "Qwen + RMS(-20dBFS)", "#72B7B2"),
            ("firered_aed", "raw", "FireRed Raw", "#54A24B"),
            ("firered_aed", "rms_norm", "FireRed + RMS(-20dBFS)", "#EECA3B"),
        ]
        for idx, (mkey, fe, lbl, col) in enumerate(series):
            vals = []
            for grp, vc, _ in cond_pairs:
                sub = rms_df[(rms_df["model"] == mkey) & (rms_df["rms_group"] == grp) & (rms_df["vol_condition"] == vc) & (rms_df["frontend"] == fe)]
                vals.append(float(sub.iloc[0]["normnum_cer_v2_pct"]) if len(sub) else 0.0)
            ax.bar(xr + (idx - 1.5) * w4, vals, width=w4, label=lbl, color=col)
        ax.set_xticks(xr)
        ax.set_xticklabels([c[2] for c in cond_pairs])
        ax.set_ylabel("NormNum CER v2 (%)")
        ax.set_title("RMS Volume Normalization Impact (30 Non-P1 Parents)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "rms_effects.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
