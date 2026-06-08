"""Generate reproducible multi-aircraft 2D trajectory scenarios."""

from __future__ import annotations

import math
from pathlib import Path

from windows_compat import patch_platform_machine

patch_platform_machine()

import numpy as np
import pandas as pd


DEFAULT_NUM_AIRCRAFT = 12
DEFAULT_SEED = 42
DEFAULT_DURATION = 120
DEFAULT_DT = 1.0


def _heading_degrees(start_x: float, start_y: float, goal_x: float, goal_y: float) -> float:
    return math.degrees(math.atan2(goal_y - start_y, goal_x - start_x))


def _build_aircraft_specs(num_aircraft: int, seed: int) -> pd.DataFrame:
    """Create aircraft specs with several intentional crossing routes."""
    rng = np.random.default_rng(seed)
    specs: list[dict[str, float | str]] = []

    # Six deterministic crossing/opposing routes around the operating area center.
    base_routes = [
        ("AC01", -5000, 0, 5000, 0, 70),
        ("AC02", 5000, 80, -5000, 80, 68),
        ("AC03", 0, -5000, 0, 5000, 72),
        ("AC04", 120, 5000, 120, -5000, 69),
        ("AC05", -4500, -4500, 4500, 4500, 75),
        ("AC06", 4500, -4400, -4400, 4500, 74),
        ("AC07", -5200, 1800, 5200, -1400, 65),
        ("AC08", 5200, -1700, -5200, 1300, 67),
    ]

    for aircraft_id, sx, sy, gx, gy, speed in base_routes[: min(num_aircraft, len(base_routes))]:
        heading = _heading_degrees(sx, sy, gx, gy)
        specs.append(
            {
                "id": aircraft_id,
                "start_x": float(sx),
                "start_y": float(sy),
                "goal_x": float(gx),
                "goal_y": float(gy),
                "speed": float(speed),
                "heading": float(heading),
            }
        )

    # Additional aircraft are random but still goal-directed across the map.
    for idx in range(len(specs) + 1, num_aircraft + 1):
        angle = rng.uniform(0, 2 * math.pi)
        radius = rng.uniform(4200, 5600)
        sx = radius * math.cos(angle)
        sy = radius * math.sin(angle)
        gx = -sx + rng.normal(0, 350)
        gy = -sy + rng.normal(0, 350)
        speed = rng.uniform(55, 78)
        heading = _heading_degrees(sx, sy, gx, gy)
        specs.append(
            {
                "id": f"AC{idx:02d}",
                "start_x": sx,
                "start_y": sy,
                "goal_x": gx,
                "goal_y": gy,
                "speed": speed,
                "heading": heading,
            }
        )

    return pd.DataFrame(specs)


def simulate_trajectories(specs: pd.DataFrame, duration: int = DEFAULT_DURATION, dt: float = DEFAULT_DT) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    time_values = np.arange(0, duration + dt, dt)

    for aircraft in specs.to_dict("records"):
        heading_rad = math.radians(float(aircraft["heading"]))
        vx = float(aircraft["speed"]) * math.cos(heading_rad)
        vy = float(aircraft["speed"]) * math.sin(heading_rad)
        for t in time_values:
            rows.append(
                {
                    "id": aircraft["id"],
                    "time_step": int(t),
                    "x": float(aircraft["start_x"]) + vx * t,
                    "y": float(aircraft["start_y"]) + vy * t,
                    "start_x": float(aircraft["start_x"]),
                    "start_y": float(aircraft["start_y"]),
                    "goal_x": float(aircraft["goal_x"]),
                    "goal_y": float(aircraft["goal_y"]),
                    "speed": float(aircraft["speed"]),
                    "heading": float(aircraft["heading"]),
                }
            )
    return pd.DataFrame(rows)


def generate_scenarios(
    output_path: str | Path = "outputs/trajectories_before.csv",
    num_aircraft: int = DEFAULT_NUM_AIRCRAFT,
    seed: int = DEFAULT_SEED,
    duration: int = DEFAULT_DURATION,
    dt: float = DEFAULT_DT,
) -> pd.DataFrame:
    specs = _build_aircraft_specs(num_aircraft=num_aircraft, seed=seed)
    trajectories = simulate_trajectories(specs=specs, duration=duration, dt=dt)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trajectories.to_csv(output_path, index=False)
    return trajectories


if __name__ == "__main__":
    generate_scenarios()
