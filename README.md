# Agnirath Solar Car — Strategy Module Recruitment 2026-2027

This repository contains the code for the Agnirath Strategy Module recruitment application 2026-2027. The repository is organized by section, with the Final Challenge being the primary deliverable.

## Structure

```
agnirath-strategy-2026/
│
├── final_challenge/
│   ├── final_challenge_osrm.py
│   ├── final_challenge_final_data.py
│   ├── final_challenge_physics.py
│   ├── final_challenge_ipopt_optimizer.py
│   ├── final_challenge_simulate.py
│   ├── data/
│   │   └── final_race_telemetry.csv
│   └── plots/
│       ├── plot_velocity.png
│       ├── plot_soc.png
│       ├── plot_acceleration.png
│       ├── plot_solar.png
│       ├── plot_power_balance.png
│       └── plot_coasting.png
│
├── taming_the_telemetry/
│   ├── telemetry_q1_p3.py
│   ├── telemetry_q3_p1.py
│   ├── telemetry_q4.py
│   ├── plot_coasting.png
│   └── telemetry_A.csv
│
├── staying_in_control/
│   └── control_q2.py
│
└── strategists_crucible/
    └── crucible_q2_p2.py
```

## Sections

**Taming the Telemetry** — Data cleaning pipeline for raw telemetry CSV, vectorized optimal velocity finder, and coasting analysis to estimate Cd and Crr via least squares curve fitting.

**Staying in Control** — PID controller implementation for CartPole balancing using the Gymnasium environment.

**Strategist's Crucible** — Newton-Raphson numerical solver for the Blind Loop Dilemma, finding the maximum feasible loops and optimal velocity given time and energy constraints.

**Final Challenge** — Full predictive race strategy simulator for Day 2 of the Sasol Solar Challenge. Uses CasADi + IPOPT with a multiple shooting formulation for the base route and Newton-Raphson for loop optimization. A detailed breakdown is in `final_challenge/README.md`.

## Dependencies

```bash
pip install numpy pandas scipy casadi srtm.py requests matplotlib gymnasium
```
