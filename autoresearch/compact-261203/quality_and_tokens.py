"""Plot observed reader tokens and correct answers from settled, matched cases."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
SERIES = [
    ("Mem0", "mem0", "#185784", "D"),
    ("Cognee", "cognee", "#835365", "s"),
    ("Previous GluoMem SDK", "native_character", "#72787d", "o"),
    ("CPU lexical · 4 KiB", "lexical_adjacent_4096", "#db8b18", "P"),
    ("Semantic SDK · 2 KiB", "product_semantic_2048", "#00785b", "^"),
    ("Semantic SDK · 4 KiB", "product_semantic_4096", "#00785b", "*"),
]


def main():
    groups = json.loads((ROOT / "lexical-adjacent/results.json").read_text())["groups"]
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.6), sharex=True, sharey=True)
    for axis, (group, n) in zip(axes, [("conv-44", 48), ("conv-47", 150)], strict=True):
        axis.set_title(f"{group}  ·  {n} questions", loc="left", fontsize=12)
        for label, arm, color, marker in SERIES:
            stats = groups[group]["arms"][arm]
            answer = stats["effective_usage"]["answer"]
            tokens = (answer["input_tokens"] + answer["output_tokens"]) / n
            accuracy = stats["correct"] / n
            axis.scatter(
                tokens,
                accuracy,
                color=color,
                marker=marker,
                s=150 if marker == "*" else 78,
                label=label,
                zorder=3,
            )
        axis.set_xlim(380, 1440)
        axis.set_ylim(0.30, 0.82)
        axis.set_xticks([500, 750, 1000, 1250])
        axis.yaxis.set_major_formatter(PercentFormatter(1, 0))
        axis.grid(color="#dce2df", linewidth=0.65)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Correct answers")
    figure.supxlabel("Measured reader tokens per question", fontsize=11, y=0.17)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    figure.suptitle(
        "Answer quality and reader cost on two LoCoMo histories",
        x=0.085,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    figure.subplots_adjust(left=0.085, right=0.97, bottom=0.30, top=0.80, wspace=0.12)
    figure.savefig(ROOT / "quality-and-tokens.png", dpi=180, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
