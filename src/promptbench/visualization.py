"""Matplotlib visualizations for PromptBench benchmark comparisons."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from promptbench.benchmark import BenchmarkComparison  # noqa: E402


def _save_strategy_comparison(comparison: BenchmarkComparison, out_path: Path) -> Path:
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    zs_vals = [
        comparison.zero_shot.accuracy,
        comparison.zero_shot.macro_precision,
        comparison.zero_shot.macro_recall,
        comparison.zero_shot.macro_f1,
    ]
    fs_vals = [
        comparison.few_shot.accuracy,
        comparison.few_shot.macro_precision,
        comparison.few_shot.macro_recall,
        comparison.few_shot.macro_f1,
    ]

    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.8))
    try:
        ax.bar(x - width / 2, zs_vals, width, label="Zero-Shot")
        ax.bar(x + width / 2, fs_vals, width, label="Few-Shot")
        ax.set_ylabel("Score (0.0 to 1.0)")
        ax.set_title(f"Strategy Comparison ({comparison.metadata.model})")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0.0, 1.05)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
    finally:
        plt.close(fig)
    return out_path


def _save_per_class_f1(comparison: BenchmarkComparison, out_path: Path) -> Path:
    labels = list(comparison.zero_shot.labels)
    zs_f1 = [comparison.zero_shot.per_class[lbl].f1 for lbl in labels]
    fs_f1 = [comparison.few_shot.per_class[lbl].f1 for lbl in labels]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    try:
        ax.bar(x - width / 2, zs_f1, width, label="Zero-Shot")
        ax.bar(x + width / 2, fs_f1, width, label="Few-Shot")
        ax.set_ylabel("F1 Score (0.0 to 1.0)")
        ax.set_title("Per-Class F1 Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, 1.05)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
    finally:
        plt.close(fig)
    return out_path


def _save_confusion_matrices(comparison: BenchmarkComparison, out_path: Path) -> Path:
    labels = list(comparison.zero_shot.labels)
    matrices = [
        ("Zero-Shot", np.array(comparison.zero_shot.confusion_matrix)),
        ("Few-Shot", np.array(comparison.few_shot.confusion_matrix)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    try:
        vmax = max(
            int(matrices[0][1].max()) if matrices[0][1].size else 1,
            int(matrices[1][1].max()) if matrices[1][1].size else 1,
            1,
        )
        for ax, (title, mat) in zip(axes, matrices):
            ax.imshow(mat, cmap="Blues", vmin=0, vmax=vmax)
            ax.set_title(f"{title} Confusion Matrix")
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=20, ha="right")
            ax.set_yticklabels(labels)
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("Actual Label")
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, str(int(mat[i, j])), ha="center", va="center", color="black")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
    finally:
        plt.close(fig)
    return out_path


def _save_efficiency_comparison(comparison: BenchmarkComparison, out_path: Path) -> Path:
    strategies = ["Zero-Shot", "Few-Shot"]
    fig, (ax_lat, ax_cost) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    try:
        zs_lat = (
            comparison.zero_shot.stats.average_latency_ms
            if comparison.zero_shot.successful_predictions > 0
            else None
        )
        fs_lat = (
            comparison.few_shot.stats.average_latency_ms
            if comparison.few_shot.successful_predictions > 0
            else None
        )
        if zs_lat is not None and fs_lat is not None:
            ax_lat.bar(strategies, [zs_lat, fs_lat])
            ax_lat.set_ylim(bottom=0.0)
        else:
            ax_lat.text(0.5, 0.5, "Latency unavailable", ha="center", va="center")
            ax_lat.set_xlim(0, 1)
            ax_lat.set_ylim(0, 1)
        ax_lat.set_ylabel("Average Latency (ms)")
        ax_lat.set_title("Latency Comparison")

        zs_cost = comparison.zero_shot_cost.estimated_total_usd
        fs_cost = comparison.few_shot_cost.estimated_total_usd
        if zs_cost is not None and fs_cost is not None:
            ax_cost.bar(strategies, [zs_cost, fs_cost])
            ax_cost.set_ylim(bottom=0.0)
        else:
            ax_cost.text(0.5, 0.5, "Estimated cost unavailable", ha="center", va="center")
            ax_cost.set_xlim(0, 1)
            ax_cost.set_ylim(0, 1)
        ax_cost.set_ylabel("Estimated Total Cost (USD)")
        ax_cost.set_title("Estimated API Cost")

        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
    finally:
        plt.close(fig)
    return out_path


def generate_benchmark_charts(
    comparison: BenchmarkComparison,
    output_dir: str | Path = "reports/figures",
) -> dict[str, Path]:
    """Generate all four benchmark comparison charts and return their file paths."""
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    return {
        "strategy_comparison": _save_strategy_comparison(
            comparison, target_dir / "strategy_comparison.png"
        ),
        "per_class_f1": _save_per_class_f1(comparison, target_dir / "per_class_f1.png"),
        "confusion_matrices": _save_confusion_matrices(
            comparison, target_dir / "confusion_matrices.png"
        ),
        "efficiency_comparison": _save_efficiency_comparison(
            comparison, target_dir / "efficiency_comparison.png"
        ),
    }
