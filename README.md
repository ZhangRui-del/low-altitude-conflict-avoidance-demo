# Low-Altitude Conflict Detection and Avoidance Simulation Demo v0.2

## Project Goal

This project is a lightweight, reproducible demo for low-altitude multi-aircraft conflict detection and avoidance. It creates simulated 2D aircraft trajectories, detects pairwise conflicts with CPA/TCPA, runs multiple avoidance strategies, evaluates before/after safety-cost metrics, and exports CSV files plus visualization figures.

This is an independent demo project. It uses simulated data only and does not contain formal paper experiment data.

## v0.2 Updates

v0.2 upgrades the project from single-round avoidance to multi-strategy decision evaluation:

- Added risk-score sorting for CPA/TCPA conflict records.
- Added `iterative_hybrid_avoidance`, a multi-round detect-avoid-redetect loop.
- Added `priority_based_avoidance`, where lower-priority aircraft adjust first and higher-priority aircraft preserve route stability.
- Added `minimal_cost_candidate_avoidance`, which evaluates candidate heading and speed actions and selects the lowest-cost action.
- Added multi-strategy comparison output in `outputs/metrics_v0_2.csv`.
- Added strategy comparison figures and tradeoff visualization.

The v0.1 trajectory generation, CPA/TCPA detection, heading adjustment, speed adjustment, hybrid avoidance, evaluation, and visualization functions are retained.

## Relation to DJI Decision and Planning Algorithm Roles

Low-altitude UAV operation requires real-time prediction, risk assessment, rule-based or optimization-based decision making, and trajectory adjustment under safety constraints. This demo maps to core decision/planning capabilities:

- Multi-agent trajectory generation and state representation.
- Pairwise conflict prediction with closest-point geometry.
- Risk-level and risk-score based conflict prioritization.
- Iterative decision loops for conflict mitigation.
- Priority-aware route preservation for high-priority aircraft.
- Safety-cost tradeoff evaluation across multiple avoidance policies.
- Visualization for communicating planning behavior and residual risk.

The project remains intentionally explainable and lightweight. It is suitable as a portfolio prototype before adding higher-fidelity aircraft dynamics, airspace constraints, optimization solvers, or real telemetry.

## CPA/TCPA Conflict Detection

CPA means Closest Point of Approach. For two aircraft, the detector computes relative position and relative velocity, then estimates when their relative distance is smallest.

TCPA means Time to Closest Point of Approach. If TCPA is within the prediction time horizon and the CPA distance is smaller than the configured safety distance, the aircraft pair is flagged as a conflict.

Each aircraft pair includes:

- `closest_point_distance`: predicted minimum separation distance.
- `time_to_closest_point`: predicted time until closest approach.
- `conflict_flag`: whether CPA distance and TCPA satisfy the conflict condition.
- `risk_level`: `high`, `medium`, `low`, or `none`.
- `risk_score`: numeric severity score for sorting conflicts.

Conflicts are sorted by active conflict flag, risk score, smaller TCPA, and smaller CPA distance, so downstream avoidance can process the most urgent pair first.

## Avoidance Strategies

The demo compares seven strategies:

- `no_avoidance_baseline`: no action, used as the reference baseline.
- `heading_adjustment`: bounded heading offsets for conflict aircraft.
- `speed_adjustment`: speed changes to split arrival time at the conflict point.
- `hybrid_heading_speed`: v0.1 default strategy combining heading and speed adjustment.
- `iterative_hybrid_avoidance`: repeatedly detects conflicts, selects the highest-priority conflict pair, applies heading/speed adjustment, and redetects conflicts. Default maximum iterations is 5.
- `priority_based_avoidance`: assigns priorities from speed, route length, conflict count, and id order; lower-priority aircraft adjust first.
- `minimal_cost_candidate_avoidance`: tries candidate actions including left/right heading changes of 10/20/30 degrees, deceleration by 10/20 percent, and acceleration by 10 percent; selects the action with the lowest combined cost.

The candidate-action cost considers path deviation, delay cost, speed-up cost, remaining conflict count, and residual risk score.

These are rule-based geometric strategies. The project does not use reinforcement learning, DRL, GNN, deep learning, external APIs, downloaded datasets, or formal paper data.

## Multi-Strategy Experiment Setting

The main pipeline runs all strategies on the same reproducible simulated scenario:

- Default aircraft count: 12.
- Fixed random seed: 42.
- 2D point-mass constant-velocity trajectory model.
- Safety distance: 500 m.
- Prediction horizon: 90 s.
- Short single-run experiment only, no long training or long simulation campaign.

The best strategy is selected by a simple score combining conflict reduction, minimum separation, remaining high-risk conflicts, path deviation, and delay cost. The code does not claim all conflicts are eliminated unless the measured result is actually zero.

## Project Structure

```text
low_altitude_conflict_avoidance_demo/
  README.md
  requirements.txt
  .gitignore
  src/
    generate_scenarios.py
    conflict_detection.py
    avoidance.py
    evaluate.py
    visualize.py
    main.py
  outputs/
  figures/
```

## Environment Dependencies

Use the existing virtual environment if available:

```powershell
D:\python_project\low_altitude_conflict_avoidance_demo\.venv
```

Install dependencies only if needed:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Core dependencies:

- numpy
- pandas
- matplotlib
- pillow

## Run Command

From the project root:

```powershell
python src/main.py
```

If `python` does not point to the project virtual environment, use:

```powershell
.\.venv\Scripts\python.exe src/main.py
```

## Output Files

CSV outputs:

- `outputs/trajectories_before.csv`: simulated trajectories before avoidance.
- `outputs/conflicts_before.csv`: CPA/TCPA conflict detection before avoidance.
- `outputs/trajectories_after.csv`: trajectories after the selected best v0.2 strategy.
- `outputs/conflicts_after.csv`: conflicts after the selected best v0.2 strategy.
- `outputs/metrics.csv`: main result for the selected best strategy.
- `outputs/metrics_v0_2.csv`: all strategy comparison results.
- `outputs/trajectories_iterative_after.csv`: optional trajectory output for iterative hybrid avoidance.

Figure outputs:

- `figures/trajectory_before.png`: trajectory plot before avoidance.
- `figures/trajectory_after.png`: trajectory plot after the selected best strategy.
- `figures/conflict_pairs.png`: detected conflict-pair sketch before avoidance.
- `figures/metrics_compare.png`: before/after comparison chart for the selected best strategy.
- `figures/metrics_v0_2_compare.png`: multi-strategy comparison of reduction rate, remaining conflicts, and minimum separation.
- `figures/strategy_tradeoff.png`: path deviation versus conflict reduction tradeoff.
- `figures/trajectory_iterative_after.png`: iterative hybrid strategy trajectory plot.

## Metric Definitions

- `strategy_name`: strategy evaluated in the row.
- `num_conflicts_before`: number of detected conflict pairs before avoidance.
- `num_conflicts_after`: number of detected conflict pairs after avoidance.
- `conflict_reduction_rate`: relative reduction in conflict count.
- `min_separation_before`: minimum CPA separation before avoidance.
- `min_separation_after`: minimum CPA separation after avoidance.
- `average_path_deviation`: route-length-scaled lateral deviation proxy caused by heading changes.
- `average_delay_cost`: average positive ETA increase caused by speed reduction.
- `runtime_seconds`: wall-clock runtime for that strategy.
- `safety_improvement_ratio`: relative improvement of minimum CPA separation.
- `remaining_high_risk_conflicts`: number of remaining active conflicts classified as high risk.

## Resume-Ready Project Description

Built a low-altitude multi-UAV conflict detection and avoidance simulation demo using Python. Implemented reproducible multi-aircraft trajectory generation, CPA/TCPA-based pairwise conflict prediction, risk-score sorting, iterative detect-avoid-redetect decision loops, priority-based avoidance, minimum-cost candidate action selection, multi-strategy safety-cost evaluation, and visual analytics. The demo demonstrates decision and planning fundamentals including trajectory prediction, geometric risk assessment, conflict prioritization, route adjustment, and quantitative evaluation with fully simulated data.

## Data Declaration

This project uses simulated data only. It does not include formal paper experiment data, proprietary flight data, or downloaded external datasets.
