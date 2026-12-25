from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter

from diagvul.split.pipeline import SPLIT_SCHEMA_VERSION, SPLITS


SPLIT_COLORS = {
    "train": "#4C78A8",
    "valid": "#F2CF5B",
    "test": "#E45756",
}
LABEL_COLORS = {"vul": "#E45756", "nonvul": "#72B7B2"}
OVERVIEW_FILENAMES = (
    "01_split_label_distribution.png",
    "02_vul_issue_distribution.png",
    "03_single_issue_cwe_coverage.png",
    "04_single_issue_cwe_top20.png",
    "05_nonvul_risk_surface_distribution.png",
    "06_source_distribution.png",
    "07_atomic_constraint_distribution.png",
    "summary.json",
)


def _thousands(value: float, _: int) -> str:
    return f"{int(value):,}"


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _annotate_counts(ax: plt.Axes, bars: Any, *, minimum: int = 1) -> None:
    for bar in bars:
        value = int(round(bar.get_height()))
        if value < minimum:
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_y() + bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )


def _plot_label_distribution(summary: dict[str, Any], path: Path) -> None:
    counts = summary["counts"]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    bottom = [0, 0, 0]
    for label in ("nonvul", "vul"):
        values = [int(counts[split][label]) for split in SPLITS]
        bars = ax.bar(
            SPLITS,
            values,
            bottom=bottom,
            color=LABEL_COLORS[label],
            label="Non-vul" if label == "nonvul" else "Vul",
        )
        for index, bar in enumerate(bars):
            if label == "vul":
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bottom[index] + values[index] / 2,
                    f"{values[index]:,}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                    fontweight="bold",
                )
        bottom = [bottom[index] + values[index] for index in range(3)]
    for index, total in enumerate(bottom):
        ax.text(index, total, f"{total:,}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Release v1 after 80/10/10 split")
    ax.set_ylabel("Samples")
    ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
    ax.legend(frameon=False)
    _save(fig, path)


def _plot_issue_distribution(summary: dict[str, Any], path: Path) -> None:
    counts = summary["vul_issue_counts"]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    width = 0.36
    positions = list(range(len(SPLITS)))
    for offset, issue_class, color in (
        (-width / 2, "single", "#4C78A8"),
        (width / 2, "multi", "#B279A2"),
    ):
        values = [int(counts[split][issue_class]) for split in SPLITS]
        bars = ax.bar(
            [position + offset for position in positions],
            values,
            width=width,
            color=color,
            label=f"{issue_class.title()} issue",
        )
        _annotate_counts(ax, bars)
    ax.set_xticks(positions, SPLITS)
    ax.set_title("Vulnerable samples by issue class")
    ax.set_ylabel("Vulnerable samples")
    ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
    ax.legend(frameon=False)
    _save(fig, path)


def _plot_cwe_coverage(summary: dict[str, Any], path: Path) -> None:
    coverage = summary["single_issue_cwe"]["coverage"]
    values = [int(coverage[split]) for split in SPLITS]
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    bars = ax.bar(SPLITS, values, color=[SPLIT_COLORS[split] for split in SPLITS])
    _annotate_counts(ax, bars)
    ax.axhline(
        int(summary["single_issue_cwe"]["total_classes"]),
        color="#555555",
        linestyle="--",
        linewidth=1,
        label="All single-issue CWE classes",
    )
    ax.set_ylim(0, int(summary["single_issue_cwe"]["total_classes"]) * 1.12)
    ax.set_title("Single-issue CWE coverage")
    ax.set_ylabel("Distinct CWE classes")
    ax.legend(frameon=False, loc="lower left")
    _save(fig, path)


def _plot_top_cwes(summary: dict[str, Any], path: Path) -> None:
    distribution = summary["single_issue_cwe"]["distribution"]
    totals = {
        cwe: sum(int(distribution[split][cwe]) for split in SPLITS)
        for cwe in distribution["train"]
    }
    top = sorted(totals, key=lambda cwe: (-totals[cwe], cwe))[:20]
    fig, ax = plt.subplots(figsize=(12.5, 6.2))
    bottom = [0] * len(top)
    for split in SPLITS:
        values = [int(distribution[split][cwe]) for cwe in top]
        ax.bar(
            top,
            values,
            bottom=bottom,
            color=SPLIT_COLORS[split],
            label=split.title(),
        )
        bottom = [bottom[index] + values[index] for index in range(len(top))]
    ax.set_yscale("log")
    ax.set_title("Top 20 single-issue CWE classes by sample count")
    ax.set_ylabel("Samples (log scale)")
    ax.tick_params(axis="x", rotation=55)
    ax.legend(frameon=False)
    _save(fig, path)


def _plot_normalized_distribution(
    distribution: dict[str, dict[str, int]],
    path: Path,
    *,
    title: str,
    top_n: int | None = None,
) -> None:
    categories = list(distribution["train"])
    totals = {
        category: sum(int(distribution[split][category]) for split in SPLITS)
        for category in categories
    }
    categories.sort(key=lambda category: (-totals[category], category))
    if top_n is not None and len(categories) > top_n:
        kept = categories[:top_n]
        remainder = categories[top_n:]
        values_by_split = {
            split: {
                **{category: int(distribution[split][category]) for category in kept},
                "Other": sum(int(distribution[split][category]) for category in remainder),
            }
            for split in SPLITS
        }
        categories = [*kept, "Other"]
    else:
        values_by_split = distribution

    width = 0.24
    positions = list(range(len(categories)))
    fig_width = max(9.0, len(categories) * 0.72)
    fig, ax = plt.subplots(figsize=(fig_width, 5.8))
    for index, split in enumerate(SPLITS):
        total = sum(int(value) for value in values_by_split[split].values())
        percentages = [
            100.0 * int(values_by_split[split][category]) / total
            for category in categories
        ]
        ax.bar(
            [position + (index - 1) * width for position in positions],
            percentages,
            width=width,
            color=SPLIT_COLORS[split],
            label=split.title(),
        )
    ax.set_xticks(positions, categories, rotation=48, ha="right")
    ax.set_title(title)
    ax.set_ylabel("Share within split")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
    ax.legend(frameon=False)
    _save(fig, path)


def _plot_atomic_constraints(summary: dict[str, Any], path: Path) -> None:
    distribution = summary["atomic_constraints"]["edge_split_distribution"]
    types = list(distribution)
    labels = {
        "secvuleval_fixed_pair": "SecVulEval explicit",
        "crossvul_bad_good_pair": "CrossVul explicit",
        "pair_lineage_leakage": "Pair lineage guard",
        "fixed_code_exact_leakage_guard": "Fixed-code exact guard",
        "near_clone_leakage_guard": "Near-clone guard",
    }
    width = 0.24
    positions = list(range(len(types)))
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    for index, split in enumerate(SPLITS):
        values = [int(distribution[value][split]) for value in types]
        bars = ax.bar(
            [position + (index - 1) * width for position in positions],
            values,
            width=width,
            color=SPLIT_COLORS[split],
            label=split.title(),
        )
        _annotate_counts(ax, bars)
    ax.set_xticks(positions, [labels.get(value, value) for value in types])
    ax.tick_params(axis="x", rotation=18)
    ax.set_title("Atomic leakage constraints by split")
    ax.set_ylabel("Constraint edges")
    ax.legend(frameon=False)
    _save(fig, path)


def render_split_overview(
    *,
    summary_path: Path,
    output_dir: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    summary_path = Path(summary_path)
    output_dir = Path(output_dir)
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("schema_version") != SPLIT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported split summary schema: {summary.get('schema_version')!r}."
        )
    existing = [output_dir / name for name in OVERVIEW_FILENAMES if (output_dir / name).exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"Post-split overview already contains outputs: {[str(path) for path in existing]}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    _plot_label_distribution(summary, output_dir / OVERVIEW_FILENAMES[0])
    _plot_issue_distribution(summary, output_dir / OVERVIEW_FILENAMES[1])
    _plot_cwe_coverage(summary, output_dir / OVERVIEW_FILENAMES[2])
    _plot_top_cwes(summary, output_dir / OVERVIEW_FILENAMES[3])
    _plot_normalized_distribution(
        summary["nonvul_risk_surface"],
        output_dir / OVERVIEW_FILENAMES[4],
        title="Non-vul risk-surface composition",
    )
    _plot_normalized_distribution(
        summary["source_distribution"],
        output_dir / OVERVIEW_FILENAMES[5],
        title="Source-dataset composition",
        top_n=12,
    )
    _plot_atomic_constraints(summary, output_dir / OVERVIEW_FILENAMES[6])
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "ok": True,
        "summary": str(output_dir / "summary.json"),
        "charts": [str(output_dir / name) for name in OVERVIEW_FILENAMES[:-1]],
    }
