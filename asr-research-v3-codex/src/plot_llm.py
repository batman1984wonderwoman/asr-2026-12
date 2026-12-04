"""Plot the paired long-audio error deltas for verified text proxies."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    blocks = [
        ("Gemini 3.5 Flash-Lite · minimal", "llm_gemini_screen", "#217974"),
        ("GPT-5.4 mini · none", "llm_gpt_long", "#335d89"),
    ]
    methods = {
        "direct": "Direct transcript correction",
        "single": "Choose from local edits, one order",
        "consensus": "Require agreement after swapping A/B",
        "guarded": "Agreement + semantic guard",
    }
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.10, 1, 0.90))
    positions = np.arange(len(methods))
    for idx, (label, directory, color) in enumerate(blocks):
        data = json.loads((ROOT / "results" / directory / "comparison.json").read_text())["gt35"]
        delta = [data[key]["strict_delta_vs_g1"] for key in methods]
        bars = ax.barh(positions + (idx - 0.5) * 0.36, delta, height=0.33, color=color, label=label)
        ax.bar_label(bars, labels=[f"{number:+d}" for number in delta], padding=5, color=color, fontweight="bold")
    ax.axvline(0, color="#4b4b4b", lw=1)
    ax.set_xlim(-25, 49)
    ax.set_yticks(positions, list(methods.values()))
    ax.invert_yaxis()
    ax.set_xlabel("Change in Strict edit count vs. G1  (negative is better)")
    ax.set_title("How the same ASR edits behave under two text proxies", loc="left", fontweight="bold", fontsize=14)
    ax.grid(axis="x", alpha=0.16)
    ax.set_axisbelow(True)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False)
    fig.text(0.5, 0.028, "Same 56 observed long clips. G1 = 375 errors. Accepting all guarded edits without LLM = 383.",
             ha="center", fontsize=9, color="#42505c")
    fig.savefig(ROOT / "results/llm_long_comparison.png", dpi=180)
    print(ROOT / "results/llm_long_comparison.png")


if __name__ == "__main__":
    main()
