"""CPA/TCPA conflict detection for 2D aircraft trajectories."""

from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path

from windows_compat import patch_platform_machine

patch_platform_machine()

import numpy as np
import pandas as pd


DEFAULT_SAFETY_DISTANCE = 500.0
DEFAULT_TIME_HORIZON = 90.0
RISK_LEVEL_WEIGHT = {"none": 0.0, "low": 1.0, "medium": 2.0, "high": 3.0}


def _risk_level(distance: float, tcpa: float, safety_distance: float, time_horizon: float) -> str:
    if distance <= 0.6 * safety_distance and 0 <= tcpa <= 0.5 * time_horizon:
        return "high"
    if distance <= safety_distance and 0 <= tcpa <= time_horizon:
        return "medium"
    if distance <= 1.5 * safety_distance and 0 <= tcpa <= time_horizon:
        return "low"
    return "none"


def _risk_score(distance: float, tcpa: float, safety_distance: float, time_horizon: float, level: str) -> float:
    if tcpa < 0 or tcpa > time_horizon:
        return 0.0
    distance_pressure = max(0.0, (1.5 * safety_distance - distance) / (1.5 * safety_distance))
    time_pressure = max(0.0, (time_horizon - tcpa) / time_horizon)
    return float(RISK_LEVEL_WEIGHT[level] * 100.0 + 45.0 * distance_pressure + 25.0 * time_pressure)


def _state_from_trajectories(trajectories: pd.DataFrame) -> pd.DataFrame:
    first = trajectories.sort_values(["id", "time_step"]).groupby("id", as_index=False).first()
    required = {"id", "x", "y", "speed", "heading"}
    missing = required - set(first.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return first


def compute_pair_cpa(row_a: pd.Series, row_b: pd.Series) -> dict[str, float | str | bool]:
    ax, ay = float(row_a["x"]), float(row_a["y"])
    bx, by = float(row_b["x"]), float(row_b["y"])
    ah = math.radians(float(row_a["heading"]))
    bh = math.radians(float(row_b["heading"]))
    av = float(row_a["speed"])
    bv = float(row_b["speed"])

    rel_pos = np.array([bx - ax, by - ay], dtype=float)
    vel_a = np.array([av * math.cos(ah), av * math.sin(ah)], dtype=float)
    vel_b = np.array([bv * math.cos(bh), bv * math.sin(bh)], dtype=float)
    rel_vel = vel_b - vel_a
    rel_speed_sq = float(np.dot(rel_vel, rel_vel))

    tcpa = 0.0 if rel_speed_sq < 1e-9 else -float(np.dot(rel_pos, rel_vel)) / rel_speed_sq
    closest = rel_pos + rel_vel * tcpa
    cpa_distance = float(np.linalg.norm(closest))
    return {
        "aircraft_id_1": str(row_a["id"]),
        "aircraft_id_2": str(row_b["id"]),
        "closest_point_distance": cpa_distance,
        "time_to_closest_point": float(tcpa),
    }


def sort_conflicts_by_risk(conflicts: pd.DataFrame) -> pd.DataFrame:
    if conflicts.empty:
        return conflicts.copy()
    return conflicts.sort_values(
        ["conflict_flag", "risk_score", "time_to_closest_point", "closest_point_distance"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)


def active_conflicts(conflicts: pd.DataFrame) -> pd.DataFrame:
    return sort_conflicts_by_risk(conflicts[conflicts["conflict_flag"].astype(bool)].copy())


def detect_conflicts(
    trajectories: pd.DataFrame | str | Path,
    output_path: str | Path | None = "outputs/conflicts_before.csv",
    safety_distance: float = DEFAULT_SAFETY_DISTANCE,
    time_horizon: float = DEFAULT_TIME_HORIZON,
) -> pd.DataFrame:
    if not isinstance(trajectories, pd.DataFrame):
        trajectories = pd.read_csv(trajectories)

    states = _state_from_trajectories(trajectories)
    rows: list[dict[str, float | str | bool]] = []
    for row_a_idx, row_b_idx in combinations(states.index, 2):
        result = compute_pair_cpa(states.loc[row_a_idx], states.loc[row_b_idx])
        tcpa = float(result["time_to_closest_point"])
        cpa_distance = float(result["closest_point_distance"])
        in_window = 0.0 <= tcpa <= time_horizon
        level = _risk_level(cpa_distance, tcpa, safety_distance, time_horizon)
        result["conflict_flag"] = bool(cpa_distance <= safety_distance and in_window)
        result["risk_level"] = level
        result["risk_score"] = _risk_score(cpa_distance, tcpa, safety_distance, time_horizon, level)
        rows.append(result)

    conflicts = sort_conflicts_by_risk(pd.DataFrame(rows))
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        conflicts.to_csv(output_path, index=False)
    return conflicts


if __name__ == "__main__":
    detect_conflicts("outputs/trajectories_before.csv")
