"""One-command pipeline for low-altitude conflict detection and avoidance demo v0.2."""

from __future__ import annotations

from pathlib import Path

from windows_compat import patch_platform_machine

patch_platform_machine()

import pandas as pd

from avoidance import STRATEGIES, apply_strategy
from conflict_detection import detect_conflicts
from evaluate import evaluate_metrics, select_best_strategy
from generate_scenarios import generate_scenarios
from visualize import generate_visualizations


SAFETY_DISTANCE = 500.0
TIME_HORIZON = 90.0


def ensure_directories() -> None:
    Path("outputs").mkdir(parents=True, exist_ok=True)
    Path("figures").mkdir(parents=True, exist_ok=True)


def _save_strategy_outputs(
    strategy_name: str,
    trajectories: pd.DataFrame,
    conflicts: pd.DataFrame,
    best_strategy: str,
) -> None:
    if strategy_name == "iterative_hybrid_avoidance":
        trajectories.to_csv("outputs/trajectories_iterative_after.csv", index=False)
    if strategy_name == best_strategy:
        trajectories.to_csv("outputs/trajectories_after.csv", index=False)
        conflicts.to_csv("outputs/conflicts_after.csv", index=False)


def main() -> None:
    ensure_directories()

    trajectories_before = generate_scenarios(output_path="outputs/trajectories_before.csv")
    conflicts_before = detect_conflicts(
        trajectories_before,
        output_path="outputs/conflicts_before.csv",
        safety_distance=SAFETY_DISTANCE,
        time_horizon=TIME_HORIZON,
    )

    strategy_results: dict[str, tuple[pd.DataFrame, pd.DataFrame, float]] = {}
    metric_rows: list[pd.DataFrame] = []
    for strategy_name in STRATEGIES:
        trajectories_after, conflicts_after, runtime_seconds = apply_strategy(
            strategy_name,
            trajectories_before,
            conflicts_before,
            safety_distance=SAFETY_DISTANCE,
            time_horizon=TIME_HORIZON,
        )
        strategy_results[strategy_name] = (trajectories_after, conflicts_after, runtime_seconds)
        metric_rows.append(
            evaluate_metrics(
                trajectories_before,
                trajectories_after,
                conflicts_before,
                conflicts_after,
                runtime_seconds=runtime_seconds,
                output_path="outputs/_latest_strategy_metrics_tmp.csv",
                strategy_name=strategy_name,
            )
        )

    metrics_v0_2 = pd.concat(metric_rows, ignore_index=True)
    metrics_v0_2.to_csv("outputs/metrics_v0_2.csv", index=False)
    Path("outputs/_latest_strategy_metrics_tmp.csv").unlink(missing_ok=True)

    best_strategy = select_best_strategy(metrics_v0_2)
    for strategy_name, (trajectories_after, conflicts_after, _) in strategy_results.items():
        _save_strategy_outputs(strategy_name, trajectories_after, conflicts_after, best_strategy)

    best_trajectories, best_conflicts, best_runtime = strategy_results[best_strategy]
    best_metrics = evaluate_metrics(
        trajectories_before,
        best_trajectories,
        conflicts_before,
        best_conflicts,
        runtime_seconds=best_runtime,
        output_path="outputs/metrics.csv",
        strategy_name=best_strategy,
    )

    iterative_trajectories = strategy_results["iterative_hybrid_avoidance"][0]
    generate_visualizations(
        trajectories_before,
        best_trajectories,
        conflicts_before,
        best_metrics,
        metrics_v0_2,
        iterative_trajectories,
    )

    row = best_metrics.iloc[0]
    print("Low-altitude conflict avoidance demo v0.2 completed")
    print(f"Best strategy: {best_strategy}")
    print(f"Conflicts: {int(row['num_conflicts_before'])} -> {int(row['num_conflicts_after'])}")
    print(f"Reduction rate: {row['conflict_reduction_rate']:.2%}")
    print(f"Minimum separation: {row['min_separation_before']:.2f} m -> {row['min_separation_after']:.2f} m")
    print(f"Remaining high-risk conflicts: {int(row['remaining_high_risk_conflicts'])}")
    print("Strategy comparison saved to outputs/metrics_v0_2.csv")


if __name__ == "__main__":
    main()
