"""Produce a static figure of the measured benchmark and candidate headroom."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    history = json.loads((ROOT / "results/history.json").read_text())
    specs = [
        ("le35", "Short and medium clips", "940 clips"),
        ("gt35", "Long clips activating G1", "56 clips"),
    ]
    methods = [
        ("Native Qwen", lambda x: x["qwen_native"]["strict_cer_pct"], "#8b9db0"),
        ("Frozen G1", lambda x: x["qwen_g1"]["strict_cer_pct"], "#275d8c"),
        ("FireRed", lambda x: x["firered_aed"]["strict_cer_pct"], "#70a690"),
        ("Oracle: Native + G1", lambda x: x["oracle_qwen_native+qwen_g1_strict"]["cer_pct"], "#d5a857"),
        ("Oracle: all three", lambda x: x["oracle_qwen_native+qwen_g1+firered_aed_strict"]["cer_pct"], "#c47748"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True, layout="constrained")
    fig.set_facecolor("#ffffff")
    fig.get_layout_engine().set(rect=(0, 0.08, 1, 0.92))
    fig.suptitle("Transcription complementarity on the frozen v2 benchmark", fontweight="bold", fontsize=15)
    for ax, (key, title, count) in zip(axes, specs):
        group = history[key]
        values = [metric(group) for _, metric, _ in methods]
        bars = ax.barh(range(len(values)), values, color=[m[2] for m in methods], height=0.64)
        ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=4, color="#233b4a", fontsize=10)
        ax.set_title(f"{title}\n{count}", loc="left", fontweight="bold", fontsize=11)
        ax.set_xlim(0, 4.20)
        ax.set_xlabel("Strict character error rate")
        ax.set_yticks(range(len(methods)), [m[0] for m in methods])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e8ecf0")
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.text(0.5, 0.025, "Oracle uses references to choose one complete hypothesis per clip.",
             ha="center", fontsize=9, color="#4e5e6d")
    out = ROOT / "results/history_oracle.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.18)
    print(out)


if __name__ == "__main__":
    main()
