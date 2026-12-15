"""Plot the eleven historical experiments from research/evaluation/experiment_results.json.

Only existing values are plotted; nothing is recomputed. Usage (repo root):
    python scripts/plot_experiment_comparison.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "research" / "evaluation" / "experiment_results.json"
OUTPUT = ROOT / "docs" / "assets" / "experiment_comparison.png"

# Model names as listed in the project documentation.
NAMES = {
    "Exp_01": "LightGBM", "Exp_02": "XGBoost\n+ KMeans", "Exp_03": "PyTorch\nMLP",
    "Exp_04": "Cluster +\nConquer", "Exp_05": "VAE +\nCatBoost", "Exp_06": "XGBOD",
    "Exp_07": "DART +\nUMAP", "Exp_08": "ASL +\nLightGBM", "Exp_09": "SupMin +\nTabM",
    "Exp_10": "CleanLab\n+ Stack", "Exp_11": "Hybrid",
}
METRICS = [
    ("ok_recall", "Recall OK (selection criterion)", "#1f4e79"),
    ("ok_f1", "F1 OK", "#6fa8dc"),
    ("f1_macro", "F1 macro", "#999999"),
]
SELECTED = "Exp_05"


def main():
    results = json.loads(RESULTS.read_text())
    keys = sorted(results)
    x = np.arange(len(keys))
    width = 0.26

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=160)
    for i, (metric, label, color) in enumerate(METRICS):
        values = [results[k][metric] for k in keys]
        ax.bar(x + (i - 1) * width, values, width, label=label, color=color)
        for xi, v in zip(x, values):
            ax.text(xi + (i - 1) * width, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)

    selected = keys.index(SELECTED)
    ax.axvspan(selected - 0.48, selected + 0.48, color="#f4b183", alpha=0.25, zorder=0)
    ax.text(selected, 0.68, "selected", ha="center", fontsize=8, color="#b45f06")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{k.replace('_', ' ')}\n{NAMES[k]}" for k in keys], fontsize=8)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("Score on the historical hold-out split")
    ax.set_title("PLUTO: historical results of the eleven experiments", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.01, 0.01, "Source: research/evaluation/experiment_results.json (historical values, not re-run).",
             fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    print(f"Saved {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
