import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from final_challenge_physics import (
    calculate_power, calculate_soc_update,
    PANEL_EFF, PANEL_AREA, calculate_irradiance,
    E_MAX, SOC_MIN, MASS, CRR, CD, A_FRONTAL, RHO, ETA_MOTOR, ETA_REGEN, P_AUX
)

BG, PANEL, ORANGE, WHITE, DIM = '#0D0D0D', '#1A1A1A', '#E87722', '#F0F0F0', '#555555'

def apply_theme(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=WHITE, labelsize=9)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.title.set_color(WHITE)
    for spine in ax.spines.values():
        spine.set_edgecolor(DIM)
    ax.grid(True, color=DIM, linewidth=0.4, linestyle='--', alpha=0.6)

def new_fig():
    fig, ax = plt.subplots(figsize=(13, 4))
    fig.patch.set_facecolor(BG)
    apply_theme(ax)
    return fig, ax

def save(fig, name):
    fig.tight_layout()
    fig.savefig(name, dpi=150, facecolor=fig.get_facecolor())
    plt.show()

v_opt    = np.load('v_optimal_base_ipopt.npy')
soc_hist = np.load('soc_hist_base_ipopt.npy')
t_hist   = np.load('t_hist_base_ipopt.npy')
summary  = np.load('race_summary_ipopt.npy', allow_pickle=True).item()

arrival_time   = summary['arrival_time']
soc_zeerust    = summary['soc_at_zeerust']
N_loops        = summary['N_loops']
v_loop         = summary['v_loop']
total_dist     = summary['total_distance']
soc_after_stop = summary.get('soc_at_start_loops', soc_zeerust)

df = pd.read_csv('final_race_telemetry.csv')

SAMPLING_DIST = 50
CONTROL_STOP  = 1800
LOOP_STOP_S   = 300
LOOP_DIST_M   = 35000
RACE_END_S    = 32400

t_stop_start = 8 + arrival_time/3600
t_stop_end   = t_stop_start + CONTROL_STOP/3600

# trim to base route length — t_hist and soc_hist include stop + loops
n_base       = len(v_opt)
t_hours_base = t_hist[:n_base]/3600 + 8
soc_base     = soc_hist[:n_base]
v_kmh_base   = v_opt * 3.6

# smooth velocity for plotting only — physics calculations use raw v_opt
# 1km window (size=20 x 50m) removes interpolation artefacts from 200m optimizer grid
v_plot       = uniform_filter1d(v_kmh_base, size=20)

v_safe_plot  = np.maximum(v_plot[:-1] / 3.6, 0.1)
acc_plot     = np.diff(v_plot / 3.6) / (SAMPLING_DIST / v_safe_plot)
acc_plot     = np.append(acc_plot, 0.0)

# control stop
n_stop       = 40
stop_t_arr   = np.linspace(t_stop_start, t_stop_end, n_stop)
stop_soc_arr = np.zeros(n_stop)
stop_v_arr   = np.zeros(n_stop)
curr_soc     = soc_zeerust

for i in range(n_stop):
    stop_soc_arr[i] = curr_soc
    if i < n_stop - 1:
        dt_s    = (stop_t_arr[i+1] - stop_t_arr[i]) * 3600
        t_s     = (stop_t_arr[i] - 8) * 3600
        p_solar = PANEL_EFF * PANEL_AREA * calculate_irradiance(t_s)
        curr_soc = np.clip(curr_soc - ((P_AUX - p_solar)*dt_s)/E_MAX, SOC_MIN, 1.0)

# loop phase
loop_times, loop_v, loop_soc = [], [], []
t_curr          = arrival_time + CONTROL_STOP
soc_curr        = soc_after_stop
points_per_loop = int(LOOP_DIST_M/SAMPLING_DIST)

for n in range(N_loops):
    for _ in range(points_per_loop):
        dt       = SAMPLING_DIST/max(v_loop, 0.1)
        P_total  = calculate_power(v_loop, t_curr, 0)
        soc_curr = np.clip(calculate_soc_update(soc_curr, P_total, dt), SOC_MIN, 1.0)
        loop_times.append(8 + t_curr/3600)
        loop_v.append(v_loop * 3.6)
        loop_soc.append(soc_curr)
        t_curr += dt

    if n < N_loops - 1:
        t_stop_seg = np.linspace(t_curr, t_curr + LOOP_STOP_S, 15)
        for i, t_s in enumerate(t_stop_seg):
            if i > 0:
                dt_s    = t_stop_seg[i] - t_stop_seg[i-1]
                p_solar = PANEL_EFF * PANEL_AREA * calculate_irradiance(t_s)
                soc_curr = np.clip(soc_curr - ((P_AUX - p_solar)*dt_s)/E_MAX, SOC_MIN, 1.0)
            loop_times.append(8 + t_s/3600)
            loop_v.append(0.0)
            loop_soc.append(soc_curr)
        t_curr = t_stop_seg[-1]

loop_times = np.array(loop_times)
loop_v     = np.array(loop_v)
loop_soc   = np.array(loop_soc)

# 1e-6 offset forces matplotlib to draw a vertical drop instead of diagonal interpolation
t_hours_base_plot = np.append(t_hours_base, t_hours_base[-1] + 1e-6)
v_plot_full       = np.append(v_plot, 0.0)
soc_base_plot     = np.append(soc_base, soc_base[-1])
acc_plot_full     = np.append(acc_plot, 0.0)

stop_t_plot   = np.concatenate([[t_stop_start - 1e-6], stop_t_arr,   [t_stop_end + 1e-6]])
stop_v_plot   = np.concatenate([[0.0],                  stop_v_arr,   [0.0]])
stop_soc_plot = np.concatenate([[soc_base[-1]],         stop_soc_arr, [stop_soc_arr[-1]]])

all_times = np.concatenate([t_hours_base_plot, stop_t_plot,        loop_times])
all_v     = np.concatenate([v_plot_full,        stop_v_plot,        loop_v])
all_soc   = np.concatenate([soc_base_plot*100,  stop_soc_plot*100,  loop_soc*100])
all_acc   = np.concatenate([acc_plot_full,      np.zeros(len(stop_t_plot)), np.zeros(len(loop_times))])

print(f"Base: {n_base} pts | Stop: {len(stop_t_arr)} pts | Loops: {len(loop_times)} pts | Total: {len(all_times)} pts")

t_sec_solar = np.linspace(0, RACE_END_S, 500)
solar_pow   = np.array([PANEL_EFF * PANEL_AREA * calculate_irradiance(t) for t in t_sec_solar])
t_solar_hr  = t_sec_solar/3600 + 8

def shade_stops(ax):
    ax.axvspan(t_stop_start, t_stop_end, color=WHITE, alpha=0.04, zorder=0)
    ax.axvline(t_stop_start, color=WHITE, linewidth=0.6, linestyle=':', alpha=0.5)
    ax.axvline(t_stop_end,   color=WHITE, linewidth=0.6, linestyle=':', alpha=0.5)
    if v_loop and v_loop > 0:
        dt_loop            = LOOP_DIST_M/v_loop
        t_loop_phase_start = arrival_time + CONTROL_STOP
        for k in range(N_loops - 1):
            t0 = (t_loop_phase_start + (k+1)*dt_loop + k*LOOP_STOP_S)/3600 + 8
            ax.axvspan(t0, t0 + LOOP_STOP_S/3600, color=WHITE, alpha=0.04, zorder=0)

# plot 1 — velocity (smoothed for visualization)
fig, ax = new_fig()
shade_stops(ax)
ax.plot(all_times, all_v, color=ORANGE, linewidth=1.4, zorder=3)
ax.fill_between(all_times, all_v, alpha=0.08, color=ORANGE, zorder=2)
ax.axvline(t_stop_start, color=WHITE, linewidth=0.8, linestyle='--', alpha=0.6, label='Zeerust arrival')
ax.set_xlabel('Time of day (hrs)')
ax.set_ylabel('Speed  (km/h)')
ax.set_title('Velocity Profile — Race Day 2', pad=10)
ax.legend(fontsize=8, framealpha=0.15, labelcolor=WHITE, edgecolor=DIM, facecolor=PANEL)
save(fig, 'plot_velocity.png')

# plot 2 — soc
fig, ax = new_fig()
shade_stops(ax)
ax.plot(all_times, all_soc, color=ORANGE, linewidth=1.4, zorder=3)
ax.fill_between(all_times, all_soc, SOC_MIN*100, where=(all_soc >= SOC_MIN*100), alpha=0.10, color=ORANGE, zorder=2)
ax.axhline(SOC_MIN*100, color=WHITE, linewidth=0.8, linestyle='--', alpha=0.6, label=f'SOC floor {SOC_MIN*100:.0f}%')
ax.set_xlabel('Time of day (hrs)')
ax.set_ylabel('State of charge  (%)')
ax.set_title('Battery SOC Profile — Race Day 2', pad=10)
ax.legend(fontsize=8, framealpha=0.15, labelcolor=WHITE, edgecolor=DIM, facecolor=PANEL)
save(fig, 'plot_soc.png')

# plot 3 — acceleration (derived from smoothed velocity)
fig, ax = new_fig()
shade_stops(ax)
ax.plot(all_times, all_acc, color=ORANGE, linewidth=1.0, zorder=3)
ax.axhline( 2.0, color=WHITE, linewidth=0.7, linestyle='--', alpha=0.5, label='±2 m/s² limit')
ax.axhline(-2.0, color=WHITE, linewidth=0.7, linestyle='--', alpha=0.5)
ax.axhline( 0.0, color=DIM,   linewidth=0.5)
ax.set_xlabel('Time of day (hrs)')
ax.set_ylabel('Acceleration  (m/s²)')
ax.set_title('Acceleration Profile — Race Day 2', pad=10)
ax.legend(fontsize=8, framealpha=0.15, labelcolor=WHITE, edgecolor=DIM, facecolor=PANEL)
save(fig, 'plot_acceleration.png')

# plot 4 — solar
fig, ax = new_fig()
ax.plot(t_solar_hr, solar_pow, color=ORANGE, linewidth=1.4, zorder=3)
ax.fill_between(t_solar_hr, solar_pow, alpha=0.12, color=ORANGE, zorder=2)
ax.set_xlabel('Time of day (hrs)')
ax.set_ylabel('Solar power input  (W)')
ax.set_title('Solar Power — Gaussian Model', pad=10)
save(fig, 'plot_solar.png')

# plot 5 — power balance
slopes_full = df["gradient_deg"].values
dist_km     = df["distance_m"].values / 1000

P_drag_arr    = np.zeros(n_base)
P_rolling_arr = np.zeros(n_base)
P_grade_arr   = np.zeros(n_base)
P_solar_arr   = np.zeros(n_base)
P_net_arr     = np.zeros(n_base)

for i in range(n_base):
    v_i     = max(v_opt[i], 0.1)
    t_i     = t_hist[i] if i < len(t_hist) else 0
    p_drag  = 0.5 * RHO * CD * A_FRONTAL * v_i**3
    p_roll  = CRR * MASS * 9.81 * v_i
    p_grade = MASS * 9.81 * v_i * np.sin(np.radians(slopes_full[i]))
    p_solar = PANEL_EFF * PANEL_AREA * calculate_irradiance(t_i)
    p_mech  = p_drag + p_roll + p_grade
    p_elec  = (p_mech/ETA_MOTOR + P_AUX - p_solar) if p_mech > 0 else (p_mech*ETA_REGEN + P_AUX - p_solar)
    P_drag_arr[i]    =  p_drag  / 1000
    P_rolling_arr[i] =  p_roll  / 1000
    P_grade_arr[i]   =  p_grade / 1000
    P_solar_arr[i]   = -p_solar / 1000
    P_net_arr[i]     =  p_elec  / 1000

fig, ax = plt.subplots(figsize=(13, 5))
fig.patch.set_facecolor(BG)
apply_theme(ax)
ax.plot(dist_km, P_drag_arr,    color='#E87722', linewidth=1.2, label='Aero drag')
ax.plot(dist_km, P_rolling_arr, color="#76DE7F", linewidth=1.2, label='Rolling resistance')
ax.plot(dist_km, P_grade_arr,   color="#E86272C3", linewidth=1.0, label='Grade (+ = uphill)')
ax.plot(dist_km, P_solar_arr,   color='#F5C518', linewidth=1.2, label='Solar input (−ve = charging)')
ax.plot(dist_km, P_net_arr,     color=WHITE, linewidth=1.6, linestyle='--', label='Net battery draw')
ax.axhline(0, color=DIM, linewidth=0.6)
ax.set_xlabel('Distance (km)')
ax.set_ylabel('Power (kW)')
ax.set_title('Power Balance — Base Route', pad=10)
ax.legend(fontsize=8, framealpha=0.15, labelcolor=WHITE, edgecolor=DIM, facecolor=PANEL, ncol=3)
save(fig, 'plot_power_balance.png')

print()
print("=" * 48)
print("  RACE DAY 2 SUMMARY")
print("=" * 48)
print(f"  Base route      {df['distance_m'].max()/1000:.1f} km")
print(f"  Loops           {N_loops} × 35 km = {N_loops*35} km")
print(f"  Total distance  {total_dist:.1f} km")
print(f"  Arrival         {t_stop_start:.3f} hrs")
print(f"  SOC at Zeerust  {soc_zeerust*100:.2f}%")
print(f"  SOC after stop  {soc_after_stop*100:.2f}%")
print(f"  Final SOC       {all_soc[-1]:.2f}%")
if v_loop:
    print(f"  Loop speed      {v_loop*3.6:.2f} km/h")
print("=" * 48)