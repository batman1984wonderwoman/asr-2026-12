"""Generate publication-quality summary figures for ASR Research v4."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_fig1_pareto(full996: dict):
    all996 = full996["strata"]["ALL 996 (Full v2 Benchmark)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    specs = [
        ("qwen_native", "Qwen Native", "#777777", "o", 70, (2.20, 3.515), (9.5, 3.520)),
        ("g1", "Qwen G1 (v2 Prod)", "#2B5B84", "s", 95, (2.25, 3.465), (9.5, 3.475)),
        ("firered_aed", "FireRedASR2-AED\n(no punct)", "#D95F02", "^", 105, (3.80, 3.435), (19.0, 3.455)),
        ("resample_092", "v4 Single 0.92x (Fastest)", "#1B9E77", "D", 85, (2.35, 3.385), (10.5, 3.410)),
        ("msle_hp_100_092", "v4 MSLE [1.0, 0.92]\n(Default Champion)", "#E7298A", "*", 250, (2.55, 3.338), (9.5, 3.350)),
        ("msle_hp_100_092_backctx", "v4 MSLE + BackCtx\n(Max Accuracy)", "#7570B3", "P", 130, (2.55, 3.285), (12.0, 3.290)),
        ("msle_092_106", "v4 MSLE [0.92, 1.067]", "#A6761D", "v", 75, (2.35, 3.425), (10.5, 3.442)),
    ]

    for key, label, color, marker, size, xy1, xy2 in specs:
        if key not in all996:
            continue
        r = all996[key]
        is_champ = "Champion" in label
        ax1.scatter(r["mean_lat_s"], r["strict_cer_pct"], c=color, marker=marker, s=size, zorder=5, edgecolors="white", linewidths=0.7)
        ax1.annotate(
            f"{label} ({r['strict_cer_pct']:.3f}%, {r['mean_lat_s']:.2f}s)",
            xy=(r["mean_lat_s"], r["strict_cer_pct"]),
            xytext=xy1, fontsize=8.3, color=color, fontweight="bold" if is_champ else "normal",
            arrowprops={"arrowstyle": "-", "color": color, "alpha": 0.55, "lw": 0.9},
        )
        ax2.scatter(r["p95_lat_s"], r["normnum_cer_pct"], c=color, marker=marker, s=size, zorder=5, edgecolors="white", linewidths=0.7)
        ax2.annotate(
            f"{label} ({r['normnum_cer_pct']:.3f}%, P95={r['p95_lat_s']:.2f}s)",
            xy=(r["p95_lat_s"], r["normnum_cer_pct"]),
            xytext=xy2, fontsize=8.3, color=color, fontweight="bold" if is_champ else "normal",
            arrowprops={"arrowstyle": "-", "color": color, "alpha": 0.55, "lw": 0.9},
        )

    # Highlight Pareto frontier on left panel
    pareto_keys = ["resample_092", "msle_hp_100_092", "msle_hp_100_092_backctx"]
    px = [all996[k]["mean_lat_s"] for k in pareto_keys if k in all996]
    py = [all996[k]["strict_cer_pct"] for k in pareto_keys if k in all996]
    ax1.plot(px, py, linestyle="--", color="#E7298A", alpha=0.55, linewidth=1.6, label="v4 Qwen3-ASR Pareto Frontier")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    ax1.set_title("Full 996 v2: Strict CER vs Mean Latency")
    ax1.set_xlabel("Mean Latency per Utterance (seconds, lower is better)")
    ax1.set_ylabel("Strict CER (%, lower is better)")
    ax1.set_xlim(1.55, 4.95)
    ax1.set_ylim(3.26, 3.56)

    ax2.set_title("Full 996 v2: NormNum CER vs P95 Tail Latency")
    ax2.set_xlabel("P95 Latency per Utterance (seconds, lower is better)")
    ax2.set_ylabel("NormNum CER (%, lower is better)")
    ax2.set_xlim(3.5, 27.5)
    ax2.set_ylim(3.26, 3.56)

    fig.suptitle("ASR Research v4 — Full 996-Sample v2 Benchmark (Zero Training, Zero External Weights)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_full996_pareto.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_breakdown(full996: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.55, 1.0]})

    buckets = [
        ("SpeechIO 10dB\n(n=100)", "SpeechIO 10dB Noise (n=100)"),
        ("SpeechIO 5dB\n(n=100)", "SpeechIO 5dB Noise (n=100)"),
        ("FIN-CH Short\n(n=300)", "FIN-CH Short (n=300)"),
        ("FIN-CH Long\n(n=60)", "FIN-CH Long (n=60)"),
        ("AISHELL-4\n(n=36)", "AISHELL-4 Far-field (n=36)"),
    ]
    models = [
        ("resample_092", "v4 Single 0.92x", "#1B9E77"),
        ("msle_hp_100_092", "v4 MSLE [1.0, 0.92]", "#E7298A"),
        ("msle_hp_100_092_backctx", "v4 MSLE + BackCtx", "#7570B3"),
        ("msle_092_106_backctx", "v4 MSLE [0.92, 1.067]+BC", "#A6761D"),
    ]

    x = np.arange(len(buckets))
    w = 0.19
    for i, (mkey, mlabel, color) in enumerate(models):
        vals = [full996["strata"][skey][mkey]["delta_vs_g1"] for _, skey in buckets]
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w, label=mlabel, color=color, alpha=0.9)
        for b, v in zip(bars, vals):
            va = "top" if v < 0 else "bottom"
            dy = -0.6 if v < 0 else 0.5
            ax1.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+d}", ha="center", va=va, fontsize=7.8, fontweight="bold")

    ax1.axhline(0, color="#222222", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([b[0] for b in buckets], fontsize=9)
    ax1.set_ylabel("Strict Edit Delta vs Frozen G1 (negative = fewer errors)")
    ax1.set_title("Per-Scenario Error Reduction on Full 996 v2", pad=26)
    ax1.set_ylim(-25, 11)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=8.1, frameon=True)

    # Right panel: FIN-CH Long B-CER (Entity/Hotword Error Rate)
    bcer_long = full996["finch_bcer"]["finch_long"]
    b_models = [
        ("g1", "Frozen G1", "#2B5B84"),
        ("firered_aed", "FireRedASR2", "#D95F02"),
        ("resample_092", "Single 0.92x", "#1B9E77"),
        ("msle_hp_100_092", "MSLE [1.0, 0.92]", "#E7298A"),
        ("msle_092_106_backctx", "MSLE [0.92, 1.067]\n+ BackCtx", "#A6761D"),
        ("msle_hp_100_092_backctx", "MSLE [1.0, 0.92]\n+ BackCtx", "#7570B3"),
    ]
    labels = [m[1] for m in b_models]
    bvals = [bcer_long[m[0]]["b_cer_pct"] for m in b_models]
    colors = [m[2] for m in b_models]
    y = np.arange(len(b_models))
    bars2 = ax2.barh(y, bvals, color=colors, alpha=0.9, height=0.6)
    for b, v in zip(bars2, bvals):
        ax2.text(v + 0.08, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=9, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("FIN-CH Long Entity B-CER (%, lower is better)")
    ax2.set_title("Financial Entity B-CER on FIN-CH Long (n=60)")
    ax2.set_xlim(0, 5.7)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_full996_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_holdout84(h_data: dict):
    all84 = h_data["strata"][f"ALL Unseen Holdout (n={h_data['n']})"]
    order = [
        ("native", "Qwen Native (unsegmented)", "#888888"),
        ("g1", "Frozen G1 Baseline", "#2B5B84"),
        ("kaiser_lp_100", "Kaiser Lowpass Control (1.0x)", "#AAAAAA"),
        ("wsola_092", "WSOLA Pitch-Preserving 0.92x", "#BC80BD"),
        ("resample_092", "Single-Pass Resample 0.92x", "#1B9E77"),
        ("msle_hp_100_092", "MSLE HP+RMS [1.00, 0.92]", "#E7298A"),
        ("msle_hp_100_092_backctx", "MSLE HP+RMS [1.00, 0.92] + BackCtx", "#7570B3"),
        ("msle3_hp_092_100_106_backctx", "3-View MSLE HP [0.92, 1.0, 1.067] + BC", "#33A02C"),
        ("msle3_raw_092_100_106_backctx", "3-View MSLE Raw [0.92, 1.0, 1.067] + BC", "#1F78B4"),
        ("msle_hp_092_106_backctx", "MSLE HP+RMS [0.92, 1.067] + BackCtx", "#E6AB02"),
        ("msle_rms_100_092_backctx", "MSLE RMS-only [1.00, 0.92] + BackCtx", "#66A61E"),
        ("msle_092_106_backctx", "MSLE Raw [0.92, 1.067] + BackCtx", "#D95F02"),
    ]
    rows = [(k, lbl, col) for k, lbl, col in order if k in all84]

    fig, ax = plt.subplots(figsize=(10.5, 0.52 * len(rows) + 1.6))
    y = np.arange(len(rows))
    deltas = [all84[k]["strict_cer_pct"] - all84["g1"]["strict_cer_pct"] for k, _, _ in rows]
    lo_err = [max(0.0, d - all84[k]["ci95_pp"][0]) for d, (k, _, _) in zip(deltas, rows)]
    hi_err = [max(0.0, all84[k]["ci95_pp"][1] - d) for d, (k, _, _) in zip(deltas, rows)]
    colors = [c for _, _, c in rows]

    bars = ax.barh(y, deltas, xerr=[lo_err, hi_err], color=colors, alpha=0.88, height=0.62, capsize=3, error_kw={"elinewidth": 1.1, "ecolor": "#333333"})
    ax.axvline(0, color="#222222", linewidth=1.1)
    for i, (k, _, _) in enumerate(rows):
        r = all84[k]
        sig = " *" if (k != "g1" and r["ci95_pp"][1] < 0) else ""
        txt = f"{r['strict_cer_pct']:.3f}% ({r['delta_vs_base']:+d} edits){sig}"
        xpos = max(r["ci95_pp"][1], deltas[i]) + 0.025 if deltas[i] >= 0 else min(r["ci95_pp"][0], deltas[i]) - 0.025
        ha = "left" if deltas[i] >= 0 else "right"
        ax.text(xpos, i, txt, va="center", ha=ha, fontsize=8.6, fontweight="bold" if sig else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl, _ in rows], fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("Strict CER Change vs Frozen G1 (percentage points, with 95% bootstrap CI; * = statistically significant)")
    ax.set_title(f"Completely Unseen Independent MagicData Holdout (n={h_data['n']}, Zero Leakage)")
    ax.set_xlim(-0.78, 0.45)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_unseen_holdout84.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_long86(l_data: dict):
    fin = l_data["strata"]["v2 FIN-CH Long >35s (n=40)"]
    ind = l_data["strata"]["Unseen MagicData Long >35s (n=30)"]
    candidates = [
        ("g1", "Frozen G1\nBase", "#2B5B84"),
        ("g1_back_ctx_seg0", "G1 + Zero-LLM\nBack-Ctx", "#1B9E77"),
        ("g1_llm_ctx_seg0", "G1 + LLM\nSeg0", "#66A61E"),
        ("g1_llm_ctx_full", "G1 + LLM\nFull", "#D95F02"),
        ("msle_hp_100_092", "MSLE\n[1.0,0.92]", "#E7298A"),
        ("msle_hp_100_092_llm_seg0", "MSLE+LLM\nSeg0", "#E6AB02"),
        ("msle_hp_100_092_llm_full", "MSLE+LLM\nFull", "#7570B3"),
        ("msle3_hp_092_100_106_backctx", "3-View\n+BackCtx", "#1F78B4"),
    ]
    rows = [(k, lbl, col) for k, lbl, col in candidates if k in fin]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.1))
    x = np.arange(len(rows))
    colors = [c for _, _, c in rows]
    labels = [lbl for _, lbl, _ in rows]

    for ax, st, title, ylim in (
        (ax1, fin, "Financial Long Audio: FIN-CH Long >35s (n=40)", (1.35, 2.02)),
        (ax2, ind, "Unseen Conversational Long: MagicData >35s (n=30)", (3.40, 4.08)),
    ):
        vals = [st[k]["strict_cer_pct"] for k, _, _ in rows]
        dels = [st[k]["delta_vs_base"] for k, _, _ in rows]
        bars = ax.bar(x, vals, color=colors, alpha=0.9, width=0.62)
        for b, v, d in zip(bars, vals, dels):
            ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.02, f"{v:.3f}%\n({d:+d})", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax.axhline(st["g1"]["strict_cer_pct"], color="#2B5B84", linestyle=":", linewidth=1.2, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.2)
        ax.set_ylabel("Strict CER (%, lower is better)")
        ax.set_title(title)
        ax.set_ylim(*ylim)

    fig.suptitle("Long-Audio (>35s) Context Engineering: Zero-LLM Back-Context vs LLM Hotword Prompter", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_long86_context.png", bbox_inches="tight")
    plt.close(fig)


def main():
    full996 = load_json(ROOT / "results/full996_unified_summary.json")
    hl = load_json(ROOT / "results/holdout84_and_long86_summary.json")
    plot_fig1_pareto(full996)
    plot_fig2_breakdown(full996)
    plot_fig3_holdout84(hl["holdout84"])
    plot_fig4_long86(hl["long86"])
    print("Generated 4 figures in", FIG_DIR)


if __name__ == "__main__":
    main()
