"""Lightweight geometric and iterative avoidance strategies."""

from __future__ import annotations

import math
import time
from pathlib import Path

from windows_compat import patch_platform_machine

patch_platform_machine()

import numpy as np
import pandas as pd

from conflict_detection import active_conflicts, detect_conflicts, sort_conflicts_by_risk
from generate_scenarios import DEFAULT_DURATION, DEFAULT_DT, simulate_trajectories


MIN_SPEED = 40.0
MAX_SPEED = 88.0


def _normalize_heading(degrees: float) -> float:
    return ((degrees + 180.0) % 360.0) - 180.0


def _load_df(data: pd.DataFrame | str | Path) -> pd.DataFrame:
    return data if isinstance(data, pd.DataFrame) else pd.read_csv(data)


def _initial_specs(trajectories: pd.DataFrame) -> pd.DataFrame:
    specs = trajectories.sort_values(["id", "time_step"]).groupby("id", as_index=False).first()
    return specs[["id", "start_x", "start_y", "goal_x", "goal_y", "speed", "heading"]].copy()


def _route_length(specs: pd.DataFrame) -> pd.Series:
    return np.hypot(specs["goal_x"] - specs["start_x"], specs["goal_y"] - specs["start_y"])


def _ensure_adjustment_columns(specs: pd.DataFrame, strategy_name: str) -> pd.DataFrame:
    specs = specs.copy()
    if "heading_adjustment_deg" not in specs.columns:
        specs["heading_adjustment_deg"] = 0.0
    if "speed_adjustment" not in specs.columns:
        specs["speed_adjustment"] = 0.0
    if "avoidance_strategy" not in specs.columns:
        specs["avoidance_strategy"] = strategy_name
    specs["avoidance_strategy"] = strategy_name
    return specs


def _adjust_heading(specs: pd.DataFrame, aircraft_id: str, delta_deg: float) -> None:
    idx = specs["id"] == aircraft_id
    specs.loc[idx, "heading"] = specs.loc[idx, "heading"].map(lambda h: _normalize_heading(float(h) + delta_deg))
    specs.loc[idx, "heading_adjustment_deg"] = specs.loc[idx, "heading_adjustment_deg"] + delta_deg


def _adjust_speed(specs: pd.DataFrame, aircraft_id: str, factor: float) -> None:
    idx = specs["id"] == aircraft_id
    old_speed = float(specs.loc[idx, "speed"].iloc[0])
    new_speed = max(MIN_SPEED, min(MAX_SPEED, old_speed * factor))
    specs.loc[idx, "speed"] = new_speed
    specs.loc[idx, "speed_adjustment"] = specs.loc[idx, "speed_adjustment"] + (new_speed - old_speed)


def _simulate_with_adjustments(specs: pd.DataFrame, duration: int, dt: float) -> pd.DataFrame:
    adjustment_cols = ["id", "heading_adjustment_deg", "speed_adjustment", "avoidance_strategy"]
    trajectories = simulate_trajectories(specs, duration=duration, dt=dt)
    return trajectories.merge(specs[adjustment_cols], on="id", how="left")


def _conflict_counts(conflicts: pd.DataFrame) -> dict[str, int]:
    active = conflicts[conflicts["conflict_flag"].astype(bool)]
    return active["aircraft_id_1"].value_counts().add(active["aircraft_id_2"].value_counts(), fill_value=0).astype(int).to_dict()


def build_priorities(specs: pd.DataFrame, conflicts: pd.DataFrame | None = None) -> dict[str, float]:
    lengths = _route_length(specs)
    norm_length = lengths / max(float(lengths.max()), 1.0)
    norm_speed = specs["speed"] / max(float(specs["speed"].max()), 1.0)
    counts = _conflict_counts(conflicts) if conflicts is not None else {}
    max_count = max(counts.values(), default=1)
    priorities: dict[str, float] = {}
    for idx, row in specs.iterrows():
        count_score = counts.get(row["id"], 0) / max_count
        id_score = 1.0 / (idx + 1)
        priorities[row["id"]] = float(0.35 * norm_speed.loc[idx] + 0.25 * norm_length.loc[idx] + 0.25 * count_score + 0.15 * id_score)
    return priorities


def heading_adjustment(specs: pd.DataFrame, conflicts: pd.DataFrame, max_turn_deg: float = 22.0) -> pd.DataFrame:
    adjusted = _ensure_adjustment_columns(specs, "heading_adjustment")
    turn_by_id = {aircraft_id: 0.0 for aircraft_id in adjusted["id"]}
    for row in active_conflicts(conflicts).itertuples(index=False):
        severity = {"high": 1.0, "medium": 0.75, "low": 0.45}.get(row.risk_level, 0.35)
        turn = max_turn_deg * severity
        turn_by_id[row.aircraft_id_1] = turn_by_id.get(row.aircraft_id_1, 0.0) + turn
        turn_by_id[row.aircraft_id_2] = turn_by_id.get(row.aircraft_id_2, 0.0) - turn
    for aircraft_id, turn in turn_by_id.items():
        _adjust_heading(adjusted, aircraft_id, max(-max_turn_deg, min(max_turn_deg, turn)))
    return adjusted


def speed_adjustment(
    specs: pd.DataFrame,
    conflicts: pd.DataFrame,
    max_speed_delta: float = 12.0,
    min_speed: float = MIN_SPEED,
    max_speed: float = MAX_SPEED,
) -> pd.DataFrame:
    adjusted = _ensure_adjustment_columns(specs, "speed_adjustment")
    delta_by_id = {aircraft_id: 0.0 for aircraft_id in adjusted["id"]}
    for row in active_conflicts(conflicts).itertuples(index=False):
        severity = {"high": 1.0, "medium": 0.7, "low": 0.4}.get(row.risk_level, 0.3)
        delta = max_speed_delta * severity
        delta_by_id[row.aircraft_id_1] = delta_by_id.get(row.aircraft_id_1, 0.0) - delta
        delta_by_id[row.aircraft_id_2] = delta_by_id.get(row.aircraft_id_2, 0.0) + 0.6 * delta
    for aircraft_id, delta in delta_by_id.items():
        idx = adjusted["id"] == aircraft_id
        old_speed = float(adjusted.loc[idx, "speed"].iloc[0])
        clipped_delta = max(-max_speed_delta, min(max_speed_delta, delta))
        new_speed = max(min_speed, min(max_speed, old_speed + clipped_delta))
        adjusted.loc[idx, "speed"] = new_speed
        adjusted.loc[idx, "speed_adjustment"] = adjusted.loc[idx, "speed_adjustment"] + (new_speed - old_speed)
    return adjusted


def hybrid_avoidance(specs: pd.DataFrame, conflicts: pd.DataFrame) -> pd.DataFrame:
    adjusted = heading_adjustment(specs, conflicts)
    adjusted = speed_adjustment(adjusted, conflicts)
    adjusted["avoidance_strategy"] = "hybrid_heading_speed"
    return adjusted


def priority_based_avoidance(specs: pd.DataFrame, conflicts: pd.DataFrame) -> pd.DataFrame:
    adjusted = _ensure_adjustment_columns(specs, "priority_based_avoidance")
    priorities = build_priorities(adjusted, conflicts)
    for row in active_conflicts(conflicts).itertuples(index=False):
        low = row.aircraft_id_1 if priorities[row.aircraft_id_1] <= priorities[row.aircraft_id_2] else row.aircraft_id_2
        sign = 1.0 if low == row.aircraft_id_1 else -1.0
        severity = {"high": 1.0, "medium": 0.75, "low": 0.5}.get(row.risk_level, 0.4)
        _adjust_heading(adjusted, low, sign * 18.0 * severity)
        _adjust_speed(adjusted, low, 0.88 if row.time_to_closest_point < 45.0 else 0.94)
    return adjusted


def _candidate_specs(base: pd.DataFrame, aircraft_id: str, action: tuple[str, float]) -> pd.DataFrame:
    candidate = base.copy()
    kind, value = action
    if kind == "heading":
        _adjust_heading(candidate, aircraft_id, value)
    elif kind == "speed_factor":
        _adjust_speed(candidate, aircraft_id, value)
    else:
        raise ValueError(f"Unsupported action: {kind}")
    return candidate


def _candidate_cost(
    before_specs: pd.DataFrame,
    candidate_specs: pd.DataFrame,
    conflicts: pd.DataFrame,
    target_pair: tuple[str, str],
) -> float:
    pair_mask = (
        ((conflicts["aircraft_id_1"] == target_pair[0]) & (conflicts["aircraft_id_2"] == target_pair[1]))
        | ((conflicts["aircraft_id_1"] == target_pair[1]) & (conflicts["aircraft_id_2"] == target_pair[0]))
    )
    target_risk = float(conflicts.loc[pair_mask, "risk_score"].max()) if pair_mask.any() else 0.0
    active_count = int(conflicts["conflict_flag"].astype(bool).sum())
    merged = before_specs.merge(candidate_specs, on="id", suffixes=("_before", "_after"))
    heading_delta = np.abs(merged["heading_adjustment_deg_after"] - merged["heading_adjustment_deg_before"]).mean()
    delay = np.maximum(0.0, merged["speed_before"] - merged["speed_after"]).mean()
    speedup = np.maximum(0.0, merged["speed_after"] - merged["speed_before"]).mean()
    return float(120.0 * active_count + target_risk + 0.8 * heading_delta + 1.8 * delay + 0.6 * speedup)


def minimal_cost_candidate_avoidance(
    specs: pd.DataFrame,
    conflicts: pd.DataFrame,
    safety_distance: float = 500.0,
    time_horizon: float = 90.0,
    duration: int = DEFAULT_DURATION,
    dt: float = DEFAULT_DT,
) -> pd.DataFrame:
    adjusted = _ensure_adjustment_columns(specs, "minimal_cost_candidate_avoidance")
    priorities = build_priorities(adjusted, conflicts)
    actions = [("heading", d) for d in (-30.0, -20.0, -10.0, 10.0, 20.0, 30.0)] + [
        ("speed_factor", 0.80),
        ("speed_factor", 0.90),
        ("speed_factor", 1.10),
    ]
    for row in active_conflicts(conflicts).head(12).itertuples(index=False):
        target = row.aircraft_id_1 if priorities[row.aircraft_id_1] <= priorities[row.aircraft_id_2] else row.aircraft_id_2
        best_specs = adjusted
        best_cost = float("inf")
        for action in actions:
            candidate = _candidate_specs(adjusted, target, action)
            traj = _simulate_with_adjustments(candidate, duration, dt)
            candidate_conflicts = detect_conflicts(traj, output_path=None, safety_distance=safety_distance, time_horizon=time_horizon)
            cost = _candidate_cost(adjusted, candidate, candidate_conflicts, (row.aircraft_id_1, row.aircraft_id_2))
            if cost < best_cost:
                best_cost = cost
                best_specs = candidate
        adjusted = best_specs
    adjusted["avoidance_strategy"] = "minimal_cost_candidate_avoidance"
    return adjusted


def iterative_hybrid_avoidance(
    specs: pd.DataFrame,
    conflicts: pd.DataFrame,
    max_iterations: int = 5,
    safety_distance: float = 500.0,
    time_horizon: float = 90.0,
    duration: int = DEFAULT_DURATION,
    dt: float = DEFAULT_DT,
) -> pd.DataFrame:
    adjusted = _ensure_adjustment_columns(specs, "iterative_hybrid_avoidance")
    current_conflicts = sort_conflicts_by_risk(conflicts)
    priorities = build_priorities(adjusted, current_conflicts)
    for iteration in range(max_iterations):
        active = active_conflicts(current_conflicts)
        if active.empty:
            break
        row = active.iloc[0]
        a, b = row["aircraft_id_1"], row["aircraft_id_2"]
        low = a if priorities[a] <= priorities[b] else b
        high = b if low == a else a
        sign = 1.0 if low == a else -1.0
        severity = {"high": 1.0, "medium": 0.75, "low": 0.5}.get(row["risk_level"], 0.4)
        _adjust_heading(adjusted, low, sign * (12.0 + 4.0 * iteration) * severity)
        _adjust_speed(adjusted, low, 0.90 if row["time_to_closest_point"] < 50.0 else 0.95)
        if row["risk_level"] == "high":
            _adjust_heading(adjusted, high, -sign * 6.0)
        trajectories = _simulate_with_adjustments(adjusted, duration, dt)
        current_conflicts = detect_conflicts(trajectories, output_path=None, safety_distance=safety_distance, time_horizon=time_horizon)
    adjusted["avoidance_strategy"] = "iterative_hybrid_avoidance"
    return adjusted


def apply_strategy(
    strategy_name: str,
    trajectories_before: pd.DataFrame,
    conflicts_before: pd.DataFrame,
    safety_distance: float = 500.0,
    time_horizon: float = 90.0,
    duration: int = DEFAULT_DURATION,
    dt: float = DEFAULT_DT,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    start = time.perf_counter()
    specs = _ensure_adjustment_columns(_initial_specs(trajectories_before), strategy_name)
    if strategy_name == "no_avoidance_baseline":
        adjusted_specs = specs.copy()
        adjusted_specs["avoidance_strategy"] = strategy_name
    elif strategy_name == "heading_adjustment":
        adjusted_specs = heading_adjustment(specs, conflicts_before)
    elif strategy_name == "speed_adjustment":
        adjusted_specs = speed_adjustment(specs, conflicts_before)
    elif strategy_name == "hybrid_heading_speed":
        adjusted_specs = hybrid_avoidance(specs, conflicts_before)
    elif strategy_name == "iterative_hybrid_avoidance":
        adjusted_specs = iterative_hybrid_avoidance(specs, conflicts_before, 5, safety_distance, time_horizon, duration, dt)
    elif strategy_name == "priority_based_avoidance":
        adjusted_specs = priority_based_avoidance(specs, conflicts_before)
    elif strategy_name == "minimal_cost_candidate_avoidance":
        adjusted_specs = minimal_cost_candidate_avoidance(specs, conflicts_before, safety_distance, time_horizon, duration, dt)
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")
    trajectories_after = _simulate_with_adjustments(adjusted_specs, duration, dt)
    conflicts_after = detect_conflicts(trajectories_after, output_path=None, safety_distance=safety_distance, time_horizon=time_horizon)
    return trajectories_after, conflicts_after, time.perf_counter() - start


def apply_avoidance(
    trajectories_before: pd.DataFrame | str | Path,
    conflicts_before: pd.DataFrame | str | Path,
    trajectories_after_path: str | Path = "outputs/trajectories_after.csv",
    conflicts_after_path: str | Path = "outputs/conflicts_after.csv",
    safety_distance: float = 500.0,
    time_horizon: float = 90.0,
    duration: int = DEFAULT_DURATION,
    dt: float = DEFAULT_DT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    trajectories_before = _load_df(trajectories_before)
    conflicts_before = _load_df(conflicts_before)
    trajectories_after, conflicts_after, _ = apply_strategy(
        "hybrid_heading_speed", trajectories_before, conflicts_before, safety_distance, time_horizon, duration, dt
    )
    Path(trajectories_after_path).parent.mkdir(parents=True, exist_ok=True)
    trajectories_after.to_csv(trajectories_after_path, index=False)
    conflicts_after.to_csv(conflicts_after_path, index=False)
    return trajectories_after, conflicts_after


STRATEGIES = [
    "no_avoidance_baseline",
    "heading_adjustment",
    "speed_adjustment",
    "hybrid_heading_speed",
    "iterative_hybrid_avoidance",
    "priority_based_avoidance",
    "minimal_cost_candidate_avoidance",
]


if __name__ == "__main__":
    apply_avoidance("outputs/trajectories_before.csv", "outputs/conflicts_before.csv")
