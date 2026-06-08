"""Visualization utilities for trajectory and metric outputs."""

from __future__ import annotations

from pathlib import Path

from windows_compat import patch_platform_machine

patch_platform_machine()

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


FIGURE_DPI = 160


def _plot_trajectories(trajectories: pd.DataFrame, title: str, output_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    for aircraft_id, group in trajectories.groupby("id"):
        group = group.sort_values("time_step")
        ax.plot(group["x"], group["y"], linewidth=1.6, label=aircraft_id)
        ax.scatter(group.iloc[0]["x"], group.iloc[0]["y"], s=25, marker="o")
        ax.scatter(group.iloc[-1]["x"], group.iloc[-1]["y"], s=25, marker="x")
    ax.set_title(title)
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.axis("equal")
    ax.legend(ncol=2, fontsize=7, frameon=False)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_conflict_pairs(
    trajectories: pd.DataFrame,
    conflicts: pd.DataFrame,
    output_path: str | Path = "figures/conflict_pairs.png",
) -> None:
    initial = trajectories.sort_values(["id", "time_step"]).groupby("id", as_index=False).first()
    conflict_rows = conflicts[conflicts["conflict_flag"] == True]

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(initial["x"], initial["y"], s=45, color="#1f77b4")
    for row in initial.itertuples(index=False):
        ax.text(row.x + 65, row.y + 65, row.id, fontsize=8)

    for row in conflict_rows.itertuples(index=False):
        a = initial[initial["id"] == row.aircraft_id_1].iloc[0]
        b = initial[initial["id"] == row.aircraft_id_2].iloc[0]
        color = {"high": "#d62728", "medium": "#ff7f0e", "low": "#bcbd22"}.get(row.risk_level, "#999999")
        ax.plot([a["x"], b["x"]], [a["y"], b["y"]], color=color, linewidth=1.2, alpha=0.75)

    ax.set_title("Detected Conflict Pairs Before Avoidance")
    ax.set_xlabel("x position (m)")
    ax.set_ylabel("y position (m)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.axis("equal")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_metrics(metrics: pd.DataFrame, output_path: str | Path = "figures/metrics_compare.png") -> None:
    row = metrics.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["Before", "After"], [row["num_conflicts_before"], row["num_conflicts_after"]], color=["#d95f02", "#1b9e77"])
    axes[0].set_title("Conflict Count")
    axes[0].set_ylabel("pairs")
    axes[1].bar(["Before", "After"], [row["min_separation_before"], row["min_separation_after"]], color=["#7570b3", "#66a61e"])
    axes[1].set_title("Minimum CPA Separation")
    axes[1].set_ylabel("meters")
    fig.suptitle(f"Best strategy: {row['strategy_name']} | Reduction: {row['conflict_reduction_rate']:.1%}")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_strategy_compare(metrics_v0_2: pd.DataFrame, output_path: str | Path = "figures/metrics_v0_2_compare.png") -> None:
    metrics_v0_2 = metrics_v0_2.sort_values("conflict_reduction_rate", ascending=False)
    labels = metrics_v0_2["strategy_name"]
    x = range(len(labels))
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    axes[0].bar(x, metrics_v0_2["conflict_reduction_rate"], color="#1b9e77")
    axes[0].set_ylabel("reduction rate")
    axes[0].set_ylim(0, max(1.0, float(metrics_v0_2["conflict_reduction_rate"].max()) * 1.1))
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)

    axes[1].bar(x, metrics_v0_2["num_conflicts_after"], color="#d95f02")
    axes[1].set_ylabel("remaining conflicts")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)

    axes[2].bar(x, metrics_v0_2["min_separation_after"], color="#7570b3")
    axes[2].set_ylabel("min separation (m)")
    axes[2].set_xticks(list(x))
    axes[2].set_xticklabels(labels, rotation=30, ha="right")
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.suptitle("v0.2 Strategy Comparison")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


def plot_strategy_tradeoff(metrics_v0_2: pd.DataFrame, output_path: str | Path = "figures/strategy_tradeoff.png") -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        metrics_v0_2["average_path_deviation"],
        metrics_v0_2["conflict_reduction_rate"],
        s=90,
        c=metrics_v0_2["num_conflicts_after"],
        cmap="viridis_r",
    )
    for row in metrics_v0_2.itertuples(index=False):
        ax.text(row.average_path_deviation + 50, row.conflict_reduction_rate, row.strategy_name, fontsize=8)
    ax.set_title("Path Deviation vs Conflict Reduction")
    ax.set_xlabel("average path deviation proxy (m)")
    ax.set_ylabel("conflict reduction rate")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI)
    plt.close(fig)


def generate_visualizations(
    trajectories_before: pd.DataFrame | str | Path = "outputs/trajectories_before.csv",
    trajectories_after: pd.DataFrame | str | Path = "outputs/trajectories_after.csv",
    conflicts_before: pd.DataFrame | str | Path = "outputs/conflicts_before.csv",
    metrics: pd.DataFrame | str | Path = "outputs/metrics.csv",
    metrics_v0_2: pd.DataFrame | str | Path | None = None,
    trajectory_iterative_after: pd.DataFrame | str | Path | None = None,
) -> None:
    if not isinstance(trajectories_before, pd.DataFrame):
        trajectories_before = pd.read_csv(trajectories_before)
    if not isinstance(trajectories_after, pd.DataFrame):
        trajectories_after = pd.read_csv(trajectories_after)
    if not isinstance(conflicts_before, pd.DataFrame):
        conflicts_before = pd.read_csv(conflicts_before)
    if not isinstance(metrics, pd.DataFrame):
        metrics = pd.read_csv(metrics)

    _plot_trajectories(trajectories_before, "Aircraft Trajectories Before Avoidance", "figures/trajectory_before.png")
    _plot_trajectories(trajectories_after, "Aircraft Trajectories After Avoidance", "figures/trajectory_after.png")
    plot_conflict_pairs(trajectories_before, conflicts_before)
    plot_metrics(metrics)

    if metrics_v0_2 is not None:
        if not isinstance(metrics_v0_2, pd.DataFrame):
            metrics_v0_2 = pd.read_csv(metrics_v0_2)
        plot_strategy_compare(metrics_v0_2)
        plot_strategy_tradeoff(metrics_v0_2)
    if trajectory_iterative_after is not None:
        if not isinstance(trajectory_iterative_after, pd.DataFrame):
            trajectory_iterative_after = pd.read_csv(trajectory_iterative_after)
        _plot_trajectories(trajectory_iterative_after, "Iterative Hybrid Avoidance Trajectories", "figures/trajectory_iterative_after.png")


if __name__ == "__main__":
    generate_visualizations(metrics_v0_2="outputs/metrics_v0_2.csv")
