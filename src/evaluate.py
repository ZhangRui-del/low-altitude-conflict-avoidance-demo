"""Evaluate conflict avoidance metrics."""

from __future__ import annotations

from pathlib import Path

from windows_compat import patch_platform_machine

patch_platform_machine()

import numpy as np
import pandas as pd


def _load_df(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    return data if isinstance(data, pd.DataFrame) else pd.read_csv(data)


def _num_conflicts(conflicts: pd.DataFrame) -> int:
    return int(conflicts["conflict_flag"].astype(bool).sum())


def _min_separation(conflicts: pd.DataFrame) -> float:
    if conflicts.empty:
        return float("nan")
    return float(conflicts["closest_point_distance"].min())


def _remaining_high_risk(conflicts: pd.DataFrame) -> int:
    active = conflicts[conflicts["conflict_flag"].astype(bool)]
    return int((active["risk_level"] == "high").sum())


def _aircraft_specs(trajectories: pd.DataFrame) -> pd.DataFrame:
    return trajectories.sort_values(["id", "time_step"]).groupby("id", as_index=False).first()


def _path_deviation(before: pd.DataFrame, after: pd.DataFrame) -> float:
    before_specs = _aircraft_specs(before)
    after_specs = _aircraft_specs(after)
    merged = before_specs.merge(after_specs, on="id", suffixes=("_before", "_after"))
    heading_delta = np.radians(merged["heading_after"] - merged["heading_before"])
    route_len = np.hypot(
        merged["goal_x_before"] - merged["start_x_before"],
        merged["goal_y_before"] - merged["start_y_before"],
    )
    lateral_proxy = np.abs(np.sin(heading_delta)) * route_len
    return float(lateral_proxy.mean())


def _delay_cost(before: pd.DataFrame, after: pd.DataFrame) -> float:
    before_specs = _aircraft_specs(before)
    after_specs = _aircraft_specs(after)
    merged = before_specs.merge(after_specs, on="id", suffixes=("_before", "_after"))
    route_len = np.hypot(
        merged["goal_x_before"] - merged["start_x_before"],
        merged["goal_y_before"] - merged["start_y_before"],
    )
    eta_before = route_len / merged["speed_before"].clip(lower=1e-6)
    eta_after = route_len / merged["speed_after"].clip(lower=1e-6)
    return float(np.maximum(0.0, eta_after - eta_before).mean())


def evaluate_metrics(
    trajectories_before: pd.DataFrame | str | Path,
    trajectories_after: pd.DataFrame | str | Path,
    conflicts_before: pd.DataFrame | str | Path,
    conflicts_after: pd.DataFrame | str | Path,
    runtime_seconds: float,
    output_path: str | Path = "outputs/metrics.csv",
    strategy_name: str = "hybrid_heading_speed",
) -> pd.DataFrame:
    trajectories_before = _load_df(trajectories_before)
    trajectories_after = _load_df(trajectories_after)
    conflicts_before = _load_df(conflicts_before)
    conflicts_after = _load_df(conflicts_after)

    before_count = _num_conflicts(conflicts_before)
    after_count = _num_conflicts(conflicts_after)
    reduction = 0.0 if before_count == 0 else (before_count - after_count) / before_count
    min_before = _min_separation(conflicts_before)
    min_after = _min_separation(conflicts_after)
    safety_improvement = 0.0 if not np.isfinite(min_before) or min_before <= 0 else (min_after - min_before) / min_before

    metrics = pd.DataFrame(
        [
            {
                "strategy_name": strategy_name,
                "num_conflicts_before": before_count,
                "num_conflicts_after": after_count,
                "conflict_reduction_rate": reduction,
                "min_separation_before": min_before,
                "min_separation_after": min_after,
                "average_path_deviation": _path_deviation(trajectories_before, trajectories_after),
                "average_delay_cost": _delay_cost(trajectories_before, trajectories_after),
                "runtime_seconds": float(runtime_seconds),
                "safety_improvement_ratio": safety_improvement,
                "remaining_high_risk_conflicts": _remaining_high_risk(conflicts_after),
            }
        ]
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_path, index=False)
    return metrics


def select_best_strategy(metrics: pd.DataFrame) -> str:
    scored = metrics.copy()
    deviation_scale = max(float(scored["average_path_deviation"].max()), 1.0)
    delay_scale = max(float(scored["average_delay_cost"].max()), 1.0)
    scored["selection_score"] = (
        100.0 * scored["conflict_reduction_rate"]
        + 0.015 * scored["min_separation_after"]
        - 6.0 * scored["remaining_high_risk_conflicts"]
        - 8.0 * scored["average_path_deviation"] / deviation_scale
        - 4.0 * scored["average_delay_cost"] / delay_scale
    )
    scored = scored.sort_values(
        ["selection_score", "num_conflicts_after", "remaining_high_risk_conflicts"],
        ascending=[False, True, True],
    )
    return str(scored.iloc[0]["strategy_name"])


if __name__ == "__main__":
    evaluate_metrics(
        "outputs/trajectories_before.csv",
        "outputs/trajectories_after.csv",
        "outputs/conflicts_before.csv",
        "outputs/conflicts_after.csv",
        runtime_seconds=0.0,
    )
