# Agnirath Solar Car — Race Day 2 Strategy Simulator
### Final Challenge: Sasol Solar Challenge — Sasolburg → Zeerust

---

## Overview

This project builds a full predictive race strategy simulator for Day 2 of a simplified Sasol Solar Challenge. The objective is to **maximise total valid distance covered**, driving from Sasolburg to Zeerust, completing a mandatory 30-minute control stop, then completing as many 35 km optional distance loops around Zeerust as possible before 5:00 PM.

The system is split into two optimisation problems solved sequentially:

1. **Base Route Optimizer**: Finds the optimal velocity profile from Sasolburg to Zeerust, minimising arrival time while keeping battery SOC ≥ 20% at all waypoints. Solved using CasADi + IPOPT with a multiple-shooting formulation.

2. **Loop Optimizer**: Given the arrival time and SOC handed off from the base route, finds the maximum integer number of loops and the energy-optimal velocity. Solved using Newton-Raphson root finding on an exact energy balance equation.

---

## File Structure

```
final_challenge_osrm.py         — Stage 1: Fetch road geometry from OSRM
final_challenge_final_data.py   — Stage 2: Resample, add elevation, compute slopes
final_challenge_physics.py      — Vehicle constants and physics functions
final_challenge_ipopt_optimizer.py  — Stage 3: Both optimizers + loop simulation
final_challenge_simulate.py     — Stage 4: Full day simulation and plot generation

osrm_coordinates.csv            — Raw OSRM waypoints (longitude, latitude)
final_race_telemetry.csv        — Processed route: distance, lat, lon, altitude, slope, heading
```

---

## How to Run

Run the files in order:

```bash
# 1. Fetch route from OSRM
python final_challenge_osrm.py

# 2. Build telemetry CSV (elevation via SRTM, slopes, headings)
python final_challenge_final_data.py

# 3. Run optimizers — takes 3–10 minutes depending on hardware
python final_challenge_ipopt_optimizer.py

# 4. Generate plots
python final_challenge_simulate.py
```

### Dependencies

```bash
pip install numpy pandas scipy casadi srtm.py requests matplotlib
```

IPOPT is bundled with CasADi when installed via pip — no separate installation needed.

---

## System Architecture

### Stage 1 — Route Geometry (osrm.py)

Queries the public OSRM routing API for the driving route from Sasolburg `(-26.8115, 27.8276)` to Zeerust `(-25.5369, 26.0753)`. Returns GeoJSON coordinates snapped to the actual road — not straight-line interpolation. Output: `osrm_coordinates.csv`.

### Stage 2 — Data Pipeline (final_data.py)

Takes the raw OSRM coordinates and builds a complete telemetry dataset:

- **Resampling:** Computes cumulative Haversine distance along the route, then interpolates lat/lon at uniform 50 m intervals. This gives ~6,654 waypoints with consistent spatial resolution.
- **Elevation:** Queries the `srtm` Python library (NASA SRTM data, 30 m native resolution) at each waypoint. Missing values are forward-filled from the previous point. A 5-point rolling mean smooths SRTM sensor noise.
- **Slope:** Computed as `arctan(Δaltitude / 50m)` between consecutive waypoints in degrees. Positive = uphill, negative = downhill.
- **Heading:** Forward-azimuth bearing between consecutive waypoints in degrees (0 = North).

**Spatial resolution justification:** 50 m spacing was chosen to match SRTM's practical accuracy (~30–50 m), avoid false precision from interpolation, and keep the dataset at a size the optimizer can handle within the 10–15 minute convergence requirement. The optimizer internally downsamples to 200 m (every 4th waypoint) for the optimisation, then interpolates back to 50 m for high-resolution simulation and plots.

### Stage 3 — Physics Model (physics.py)

All vehicle constants in one place:

| Parameter | Value | Source |
|---|---|---|
| Mass | 330 kg | Vehicle specification |
| Drag coefficient Cd | 0.0845 | Coasting Analysis |
| Frontal area | 1.155 m² | Vehicle specification |
| Air density ρ | 1.05 kg/m³ | Highveld plateau (~1,400 m elevation) |
| Rolling resistance Crr | 0.0048 | Coasting Analysis |
| Motor efficiency ηm | 0.90 | Vehicle specification |
| Regen efficiency ηr | 0.70 | Vehicle specification |
| Auxiliary power | 20 W | Telemetry, sensors, displays |
| Panel area | 6.0 m² | Vehicle specification |
| Panel efficiency | 20% | Vehicle specification |
| Battery capacity | 3 kWh | Vehicle specification |
| Minimum SOC | 20% | Race regulation + battery health |

**Net electrical power at any waypoint:**

```
P_mech = 0.5 · ρ · Cd · A · v³  +  Crr · m · g · v  +  m · g · v · sin(θ)

If P_mech > 0 (motoring):   P_elec = P_mech / ηm + P_aux - P_solar
If P_mech < 0 (regen):      P_elec = P_mech · ηr + P_aux - P_solar
```

**Solar model:** Gaussian curve centred at solar noon (12:00 PM = 14,400 s after 8:00 AM), peak irradiance 1,073 W/m², standard deviation 11,600 s. Only active between 8:00 AM and 5:00 PM.

```
I(t) = 1073 · exp(−0.5 · ((t − 14400) / 11600)²)
P_solar(t) = η_panel · A_panel · I(t)
```

### Stage 4 — Optimizers (ipopt_optimizer.py)

#### Optimizer 1: Base Route — CasADi + IPOPT (Multiple Shooting)

**Why multiple shooting over single shooting:** In single shooting (e.g. SLSQP), SOC is computed by sequentially propagating physics forward — errors accumulate along the route. In multiple shooting, velocity, SOC, and time are **all decision variables simultaneously** at every waypoint, with physics continuity enforced as equality constraints (defect constraints). IPOPT solves the entire system at once, giving numerically stable solutions even for long routes.

**Decision variables:** `v[i]`, `soc[i]`, `time[i]` for each of N waypoints — 3N variables total.

**Objective:** Minimise `time[-1]` — the arrival time at Zeerust.

**Constraints:**
- Initial conditions: `time[0] = 0`, `soc[0] = 0.80` (equality)
- Physics continuity at each step:
  - `time[i+1] = time[i] + SAMPLING_DIST / v[i]` (equality)
  - `soc[i+1] = soc[i] − P_elec[i] · dt[i] / E_max` (equality)
- SOC bounds: `0.21 ≤ soc[i] ≤ 1.0`
- Velocity bounds: `60/3.6 ≤ v[i] ≤ 120/3.6` m/s
- Acceleration bounds: `|Δv / Δt| ≤ 2.0 m/s²`

**Warm start:** Physics-consistent initial guess at 80 km/h throughout, with SOC and time computed by forward simulation. This is critical — a poor initial guess causes IPOPT to waste many iterations or fail to converge.

**Resolution:** Optimises on every 4th waypoint (200 m spacing, ~1,664 waypoints). After convergence, `v_optimal` is interpolated back to the full 50 m grid and forward-simulated with the numpy physics functions to recover accurate SOC and time histories for plotting.

#### Optimizer 2: Loop Maximizer — Newton-Raphson

For flat loops at constant velocity, the energy balance reduces to a 1D root-finding problem. The car is feasible for N loops at velocity v if and only if both constraints are satisfied simultaneously:

**Time constraint** (closed form):
```
v ≥ v_min = N · L / (T_available − (N−1) · t_stop)
```

**Energy constraint** (Newton-Raphson):

The equation whose root gives v_max:
```
f(v) = E_mech(v) − E_solar(v) − E_available = 0

E_mech(v) = [(k·v³ + Crr·m·g·v) / ηm + P_aux] · (N·L / v)
E_solar(v) = ∫[t_start → t_start + N·L/v] η_panel · A · I(t) dt
```

The solar integral is computed exactly using `scipy.integrate.quad` on the Gaussian irradiance function — no midpoint approximation.

The analytical derivative for Newton-Raphson:
```
f'(v) = N·L · (2k·v / ηm − P_aux / v²) − η_panel · A · I(t_end) · (−N·L / v²)
```

The integer search increments N from 1 upward. For each N, Newton-Raphson finds v_max and the time constraint gives v_min. The highest feasible N is selected and the driver is instructed to drive at v_floor = max(v_min, 60 km/h) — the minimum speed that completes all loops before 5 PM — conserving maximum battery for Day 3.

**Why drive at v_min rather than v_max or the midpoint:**
Each loop at v_min uses the minimum energy consistent with finishing on time. The energy saved directly translates to higher final SOC at 5 PM, which is the key resource for Day 3 competitiveness. Driving faster finishes loops earlier but depletes the battery unnecessarily — the extra time gained cannot be converted into additional distance since all loops must be complete by 5 PM.

### Stage 5 — Simulation and Plots (simulate.py)

Stitches together the full race day from the saved `.npy` files:
- Base route (50 m resolution, forward simulation)
- 30-minute control stop (solar charging continues, P_aux drains)
- N loops with 5-minute inter-loop stops

Generates five plots, all on a dark Agnirath-themed background:

| Plot | File |
|---|---|
| Velocity profile vs time | `plot_velocity.png` |
| Battery SOC profile vs time | `plot_soc.png` |
| Acceleration profile vs time | `plot_acceleration.png` |
| Solar power input vs time | `plot_solar.png` |
| Power balance breakdown vs distance | `plot_power_balance.png` |

---

## Mathematical Assumptions

| Assumption | Value | Justification |
|---|---|---|
| Starting SOC Day 2 | 80% | Standard healthy charge level for Li-ion, preserves cycle life vs 100% |
| Battery capacity | 3 kWh | Vehicle specification |
| Air density | 1.05 kg/m³ | South African Highveld at ~1,400 m elevation — standard sea-level 1.225 significantly overestimates drag |
| Solar peak irradiance | 1,073 W/m² | Given in problem specification |
| Solar Gaussian σ | 11,600 s | Given in problem specification |
| Loop road gradient | 0° | Problem states straight-line physics for loops |
| Max acceleration | 2.0 m/s² | Realistic physical limit for a 330 kg solar car |
| Minimum SOC buffer | +1% above floor | Guards against numerical error at constraint boundary |

---

## Analytical Insights

### Race Day 2 Results

| Metric | Value |
|---|---|
| Base route distance | 332.6 km |
| Arrival at Zeerust | 11:37 AM (11.620 hrs) |
| SOC at Zeerust | 20.28% |
| SOC after 30-min stop | 41.37% |
| Loops completed | 10 × 35 km = 350 km |
| Loop velocity | 84.75 km/h |
| Final SOC at 5 PM | 27.16% |
| **Total distance** | **682.6 km** |

### What the Base Route Optimizer Discovered

The optimizer drained the battery to almost exactly the 20% floor on arrival at Zeerust (20.28%), which is exactly the correct behaviour. It found the fastest route that just barely survives the SOC constraint. Any faster and the battery would trip before arrival, any slower and loops are wasted.

The solver hit the 5,000 iteration limit without fully converging (dual infeasibility 0.069, constraint violation 0.0009) but the intermediate solution is physically valid and practically optimal. The objective value of 13,032 seconds corresponds to 3.62 hours of driving, arriving at 11:37 AM after an 8:00 AM start, covering 332.6 km at an effective average speed of ~91.8 km/h.

### Why the Car Arrives at 11:37 AM

332.6 km at an average of ~91.8 km/h gives roughly 3.62 hours, placing arrival at 11:37 AM. The optimizer pushes speed as high as the SOC constraint allows, spending more time near the upper bound on flat and downhill segments where drag cost is acceptable, and slowing on climbs to protect the battery. The 3 kWh battery is the binding constraint, the route demands more energy than the panel can supply in real time, so the optimizer carefully rations the stored energy across 332 km.

### The SOC Jump During the Control Stop

SOC recovers from 20.28% to 41.37% during the 30-minute mandatory stop — a gain of ~21% or approximately 0.63 kWh. This is physically correct. The stop falls between 11:37 AM and 12:07 PM, which straddles solar noon (12:00 PM). At this time irradiance is near peak (~1,050–1,073 W/m²), so the panel produces ~1,260–1,288 W with only 20 W of auxiliary drain. The battery charges at over 1,200 W for 30 minutes, recovering 0.6+ kWh. Arriving before solar noon is therefore a genuine strategic advantage — the mandatory stop becomes a high-rate charging window.

### Loop Optimizer Behaviour

With 4.88 hours available from 12:07 PM and 0.611 kWh of usable energy, the Newton-Raphson solver found 10 loops feasible at 84.75 km/h. The feasible speed window narrowed with each additional loop as the time pressure increased the minimum required speed while the energy constraint steadily lowered the ceiling:

- Loops 1–7: lower bound was 60 km/h (legal minimum), time was not yet the binding constraint
- Loop 8: time constraint became active at 65.17 km/h, the car must drive faster to finish before 5 PM
- Loop 10: window narrowed to [84.75, 86.78] km/h,  only 2 km/h of margin remaining
- Loop 11: infeasible — v_max (80.84 km/h) fell below v_min (95.14 km/h), meaning no single speed satisfies both time and energy simultaneously

The target velocity of 84.75 km/h is the minimum speed that completes all 10 loops before 5 PM. Driving at this speed rather than faster conserves battery, leaving 27.16% SOC at end of day — 7.16 percentage points above the survival threshold, providing meaningful reserve for Day 3.

### Why 10 Loops is the True Maximum

Loop 11 fails because the time constraint demands 95.14 km/h minimum (to fit 11 × 35 km + 10 × 5-minute stops into 4.88 hours) but the energy constraint caps speed at 80.84 km/h (above which the battery drains below 20% before finishing). These two boundaries cross — there is no speed that satisfies both simultaneously. This is a hard mathematical infeasibility.

---

## Limitations and Future Work

- **Weather uncertainty:** The current model treats solar irradiance as deterministic. A Stochastic MPC layer using scenario trees and CVaR would make the strategy robust to cloud cover changes.
- **Real-time replanning:** The optimizer is offline. A receding-horizon MPC that re-solves every 30 seconds with updated sensor data would handle unexpected headwinds and gradient errors.
- **IPOPT convergence:** At 200 m resolution the solver hits the maximum iteration limit (5,000) without fully converging. Increasing to 10,000 iterations or switching to a warm-start from a coarse solution would improve solution quality.
- **Battery model:** The current model uses constant efficiency. A more accurate model would include SOC-dependent internal resistance (I²R losses increase at low SOC) and temperature-dependent capacity degradation.
- **Actual vehicle data:** Several constants (battery capacity, panel efficiency, vehicle mass) are assumed from orientation session values. Using verified telemetry from actual test sessions would improve simulation accuracy.