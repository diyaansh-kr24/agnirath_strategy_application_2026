import numpy as np
import pandas as pd
import casadi as ca
from scipy.integrate import quad
from final_challenge_physics import (
    MASS, CRR, CD, A_FRONTAL, RHO,
    ETA_MOTOR, ETA_REGEN, P_AUX,
    PANEL_AREA, PANEL_EFF, E_MAX, SOC_MIN,
    calculate_power, calculate_soc_update,
    calculate_irradiance
)

RACE_START_S  = 0
RACE_END_S    = 32400       # 9 hours in seconds
CONTROL_STOP  = 1800        # 30 minutes stop at Zeerust for control checks
LOOP_STOP_S   = 300         # 5 minutes stop between loops for data recording
LOOP_DIST_M   = 35000       # 35 km per loop
V_MIN         = 60  / 3.6
V_MAX         = 120 / 3.6
SOC_INITIAL   = 0.8
SAMPLING_DIST = 200         # Every 4th waypoint for computation
ORIGINAL_DIST = 50          # Original telemetry spacing
ACC_MAX       = 2.0         # m/s² 


# ==========================================================
# OPTIMIZER 1 — BASE ROUTE (CasADi + IPOPT, multiple shooting)
# ==========================================================

def casadi_irradiance(t):
    # same Gaussian as physics.py but in CasADi symbolic form for autodiff
    return 1073 * ca.exp(-0.5 * ((t - 14400) / 11600) ** 2)

def optimize_base_route(df_opt, df_full):
    slopes = df_opt["gradient_deg"].values
    N      = len(df_opt)
    print(f"Optimizing on {N} waypoints at {SAMPLING_DIST}m spacing")

    # v, soc, time are all decision variables — multiple shooting
    v    = ca.MX.sym('v',    N)
    soc  = ca.MX.sym('soc',  N)
    time = ca.MX.sym('time', N)
    X    = ca.vertcat(v, soc, time)

    dt         = SAMPLING_DIST / v
    irradiance = casadi_irradiance(time)
    P_solar    = PANEL_EFF * PANEL_AREA * irradiance
    P_drag     = 0.5 * RHO * CD * A_FRONTAL * v ** 3
    P_rolling  = CRR * MASS * 9.81 * v
    slopes_rad = ca.MX(np.radians(slopes))
    P_grade    = MASS * 9.81 * v * ca.sin(slopes_rad)
    P_mech     = P_drag + P_rolling + P_grade

    P_elec = ca.if_else(
        P_mech > 0,
        P_mech / ETA_MOTOR + P_AUX - P_solar,
        P_mech * ETA_REGEN + P_AUX - P_solar
    )
    soc_drop = (P_elec * dt) / E_MAX

    # defect constraints force physics to be continuous between waypoints
    time_defect = time[1:] - (time[:-1] + dt[:-1])
    soc_defect  = soc[1:]  - (soc[:-1]  - soc_drop[:-1])

    # temporal acceleration
    accel = (v[1:] - v[:-1]) / dt[:-1]

    g_vec = ca.vertcat(
        time[0] - RACE_START_S,
        soc[0]  - SOC_INITIAL,
        time_defect,
        soc_defect,
        accel
    )

    nlp  = {'x': X, 'f': time[-1], 'g': g_vec}
    opts = {
        'ipopt.linear_solver'  : 'mumps',
        'ipopt.max_iter'       : 5000,
        'ipopt.tol'            : 1e-4,
        'ipopt.acceptable_tol' : 1e-2,
        'ipopt.acceptable_iter': 10,
        'ipopt.mu_strategy'    : 'adaptive',
        'ipopt.print_level'    : 3,
    }
    solver = ca.nlpsol('solver', 'ipopt', nlp, opts)

    # bounds
    lbx = [V_MIN] * N + [SOC_MIN + 0.01] * N + [0.0]     * N
    ubx = [V_MAX] * N + [1.0]            * N + [100000.0] * N

    #  initial guess
    v_guess  = 80 / 3.6
    soc_g, t_g = [], []
    soc_curr = SOC_INITIAL
    t_curr   = float(RACE_START_S)
    for i in range(N):
        soc_g.append(soc_curr)
        t_g.append(t_curr)
        dt_val    = SAMPLING_DIST / v_guess
        p_mech    = (0.5*RHO*CD*A_FRONTAL*v_guess**3
                     + CRR*MASS*9.81*v_guess
                     + MASS*9.81*v_guess*np.sin(np.radians(slopes[i])))
        p_elec    = (p_mech/ETA_MOTOR) + P_AUX - PANEL_EFF*PANEL_AREA*800
        soc_curr  = np.clip(soc_curr - (p_elec*dt_val)/E_MAX, SOC_MIN, 1.0)
        t_curr   += dt_val
    x0 = [v_guess]*N + soc_g + t_g

    n_eq = 2 + 2*(N-1)
    lbg  = [0.0]*n_eq + [-ACC_MAX]*(N-1)
    ubg  = [0.0]*n_eq + [ ACC_MAX]*(N-1)

    print("Solving with IPOPT")
    sol    = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
    status = solver.stats()['return_status']
    print(f"Solver status: {status}")

    v_opt_ds     = sol['x'].full().flatten()[:N]
    arrival_time = float(sol['f'])

    # interpolate back to full 50m resolution
    dist_opt  = np.arange(N)          * SAMPLING_DIST
    dist_full = np.arange(len(df_full)) * ORIGINAL_DIST
    v_optimal = np.interp(dist_full, dist_opt, v_opt_ds)

    slopes_full   = df_full["gradient_deg"].values
    soc_hist_full = np.zeros(len(df_full))
    t_hist_full   = np.zeros(len(df_full))
    soc_curr      = SOC_INITIAL
    t_curr        = float(RACE_START_S)

    for i in range(len(df_full)):
        dt       = ORIGINAL_DIST / max(v_optimal[i], 0.1)
        P_elec   = calculate_power(v_optimal[i], t_curr, slopes_full[i])
        soc_curr = calculate_soc_update(soc_curr, P_elec, dt)
        t_curr  += dt
        soc_hist_full[i] = soc_curr
        t_hist_full[i]   = t_curr

    soc_at_zeerust = soc_hist_full[-1]
    print(f"Arrival        : {8 + arrival_time/3600:.3f} hrs")
    print(f"SOC at Zeerust : {soc_at_zeerust*100:.2f}%")

    return v_optimal, arrival_time, soc_at_zeerust, soc_hist_full, t_hist_full


# ==========================================================
# OPTIMIZER 2 — LOOPS (Newton-Raphson) — identical to SLSQP version
# ==========================================================

def solar_energy_collected(t_start, t_end):
    t_start = max(t_start, 0)
    t_end   = min(t_end, 32400)
    if t_end <= t_start:
        return 0.0
    integral, _ = quad(calculate_irradiance, t_start, t_end)
    return PANEL_EFF * PANEL_AREA * integral

def optimize_loops(arrival_time, soc_at_zeerust):
    t_loop_start = arrival_time + CONTROL_STOP
    T_available  = RACE_END_S - t_loop_start
    E_available  = (soc_at_zeerust - (SOC_MIN + 0.01)) * E_MAX
    k            = 0.5 * RHO * CD * A_FRONTAL
    Crr_force    = CRR * MASS * 9.81

    def f(v, N):
        t_drive         = (N * LOOP_DIST_M) / v
        t_total_elapsed = t_drive + (N - 1) * LOOP_STOP_S
        t_end           = t_loop_start + t_total_elapsed
        E_solar         = solar_energy_collected(t_loop_start, min(t_end, RACE_END_S))
        P_mech_only     = (k * v**3 + Crr_force * v) / ETA_MOTOR
        E_mech          = (P_mech_only * t_drive) + (P_AUX * t_total_elapsed)
        return E_mech - E_solar - E_available

    def f_prime(v, N):
        t_drive     = (N * LOOP_DIST_M) / v
        t_end       = t_loop_start + t_drive
        dE_mech_dv  = N * LOOP_DIST_M * ((2*k*v)/ETA_MOTOR - P_AUX/v**2)
        I_t_end     = calculate_irradiance(min(t_end, RACE_END_S))
        dE_solar_dv = PANEL_EFF * PANEL_AREA * I_t_end * (-(N*LOOP_DIST_M)/v**2)
        return dE_mech_dv - dE_solar_dv

    def newton_raphson_vmax(N, tolerance=1e-5):
        # initial guess from simplified energy balance ignoring solar
        v = np.clip((E_available*ETA_MOTOR/(N*LOOP_DIST_M*k))**0.5, V_MIN, V_MAX)
        for _ in range(100):
            fv, fpv = f(v, N), f_prime(v, N)
            if abs(fpv) < 1e-9:
                break
            v_new = np.clip(v - fv/fpv, V_MIN, V_MAX)
            if abs(v_new - v) < tolerance:
                return v_new
            v = v_new
        return v

    print(f"\nLoop phase starts : {8 + t_loop_start/3600:.3f} hrs")
    print(f"Time available    : {T_available/3600:.3f} hrs")
    print(f"Energy available  : {E_available/3.6e6:.3f} kWh")

    optimal_N, v_target, N = 0, 0, 1
    while True:
        time_for_driving = T_available - (N-1)*LOOP_STOP_S
        if time_for_driving <= 0:
            print(f"N={N}: infeasible — stops exceed time budget")
            break
        v_min, v_max = (N*LOOP_DIST_M)/time_for_driving, newton_raphson_vmax(N)
        v_floor, v_ceiling = max(v_min, V_MIN), min(v_max, V_MAX)
        if v_floor <= v_ceiling:
            print(f"N={N}: feasible [{v_floor*3.6:.2f}, {v_ceiling*3.6:.2f}] km/h")
            optimal_N, v_target = N, v_floor
            N += 1
        else:
            print(f"N={N}: infeasible. v_max={v_max*3.6:.2f} < v_min={v_min*3.6:.2f} km/h")
            break

    print("-" * 50)
    print(f"Optimal loops   : {optimal_N}")
    print(f"Target velocity : {v_target*3.6:.2f} km/h")
    return optimal_N, v_target

def simulate_loop_phase(arrival_time, soc_at_start_of_loops, N_loops, v_loop):
    if N_loops == 0 or v_loop == 0:
        return np.array([]), np.array([])

    t_arrays, soc_arrays = [], []
    curr_soc = soc_at_start_of_loops
    t_curr   = arrival_time + CONTROL_STOP

    for loop_idx in range(N_loops):
        n_steps  = max(int(LOOP_DIST_M / ORIGINAL_DIST), 1)
        dt_drive = ORIGINAL_DIST / max(v_loop, 0.1)
        t_drive_arr, soc_drive_arr = [], []

        for _ in range(n_steps):
            p_solar  = PANEL_EFF * PANEL_AREA * calculate_irradiance(t_curr)
            p_mech   = 0.5*RHO*CD*A_FRONTAL*v_loop**3 + CRR*MASS*9.81*v_loop
            p_elec   = p_mech/ETA_MOTOR + P_AUX - p_solar
            curr_soc = np.clip(curr_soc - (p_elec*dt_drive)/E_MAX, SOC_MIN, 1.0)
            t_curr  += dt_drive
            t_drive_arr.append(t_curr)
            soc_drive_arr.append(curr_soc)

        t_arrays.append(np.array(t_drive_arr))
        soc_arrays.append(np.array(soc_drive_arr))

        if loop_idx < N_loops - 1:
            t_stop_arr, soc_stop_arr = np.linspace(t_curr, t_curr+LOOP_STOP_S, 20), []
            for i, t_s in enumerate(t_stop_arr):
                if i == 0:
                    soc_stop_arr.append(curr_soc)
                    continue
                dt_s     = t_stop_arr[i] - t_stop_arr[i-1]
                p_solar  = PANEL_EFF * PANEL_AREA * calculate_irradiance(t_s)
                curr_soc = np.clip(curr_soc - ((P_AUX-p_solar)*dt_s)/E_MAX, SOC_MIN, 1.0)
                soc_stop_arr.append(curr_soc)
            t_curr = t_stop_arr[-1]
            t_arrays.append(t_stop_arr)
            soc_arrays.append(np.array(soc_stop_arr))

    return np.concatenate(t_arrays), np.concatenate(soc_arrays)


# ==========================================================
# MAIN
# ==========================================================

print("=" * 55)
print("OPTIMIZER 1 — BASE ROUTE: CasADi + IPOPT")
print("=" * 55)
df     = pd.read_csv("final_race_telemetry.csv")
df_opt = df.iloc[::4].reset_index(drop=True)   # downsample to 200m spacing
v_opt, arrival_time, soc_zeerust, soc_hist, t_hist = optimize_base_route(df_opt, df)

# simulate the 30-min control stop — solar still charges the battery
t_stop_range   = np.linspace(arrival_time, arrival_time + CONTROL_STOP, 30)
soc_stop_range = []
curr_soc       = soc_zeerust

for i, t in enumerate(t_stop_range):
    if i == 0:
        soc_stop_range.append(curr_soc)
        continue
    dt      = t_stop_range[i] - t_stop_range[i-1]
    p_solar = PANEL_EFF * PANEL_AREA * calculate_irradiance(t)
    curr_soc = np.clip(curr_soc - ((P_AUX-p_solar)*dt)/E_MAX, SOC_MIN, 1.0)
    soc_stop_range.append(curr_soc)

soc_at_start_of_loops = soc_stop_range[-1]

print("\n" + "=" * 55)
print("OPTIMIZER 2 — LOOPS: Newton-Raphson")
print("=" * 55)
N_loops, v_loop = optimize_loops(arrival_time, soc_at_start_of_loops)

t_loop_arr, soc_loop_arr = simulate_loop_phase(
    arrival_time, soc_at_start_of_loops, N_loops, v_loop
)

base_km  = df['distance_m'].max() / 1000
total_km = base_km + N_loops * 35

print("\n" + "=" * 55)
print("RACE DAY SUMMARY")
print("=" * 55)
print(f"Base route     : {base_km:.1f} km")
print(f"Loops          : {N_loops} x 35 km = {N_loops*35} km")
print(f"Total distance : {total_km:.1f} km")
print(f"Arrival time   : {8 + arrival_time/3600:.3f} hrs")
print(f"SOC at Zeerust : {soc_zeerust*100:.2f}%")
print(f"SOC after stop : {soc_at_start_of_loops*100:.2f}%")
if v_loop:
    print(f"Loop velocity  : {v_loop*3.6:.2f} km/h")
if len(soc_loop_arr):
    print(f"SOC after loops: {soc_loop_arr[-1]*100:.2f}%")

full_t   = np.concatenate([t_hist, np.array(t_stop_range),
                            t_loop_arr if len(t_loop_arr) else np.array([])])
full_soc = np.concatenate([soc_hist, np.array(soc_stop_range),
                            soc_loop_arr if len(soc_loop_arr) else np.array([])])

np.save('v_optimal_base_ipopt.npy', v_opt)
np.save('soc_hist_base_ipopt.npy',  full_soc)
np.save('t_hist_base_ipopt.npy',    full_t)
np.save('race_summary_ipopt.npy', {
    'arrival_time'       : arrival_time,
    'soc_at_zeerust'     : soc_zeerust,
    'soc_at_start_loops' : soc_at_start_of_loops,
    'N_loops'            : N_loops,
    'v_loop'             : v_loop,
    'total_distance'     : total_km,
    't_loop_arr'         : t_loop_arr,
    'soc_loop_arr'       : soc_loop_arr,
    'CONTROL_STOP'       : CONTROL_STOP,
    'LOOP_STOP_S'        : LOOP_STOP_S,
    'SOC_MIN'            : SOC_MIN,
}, allow_pickle=True)

print("\nDone. Run final_challenge_simulate.py for plots.")