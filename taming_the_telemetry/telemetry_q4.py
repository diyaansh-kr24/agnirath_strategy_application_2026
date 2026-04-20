import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def remove_outliers(df: pd.DataFrame, column: str, threshold: float, window_size: int) -> pd.DataFrame:
    """Removes non-physical sensor spikes using a rolling median filter."""
    df = df.copy()
    rolling_median = df[column].rolling(window=window_size, center=True).median()
    deviation = np.abs(df[column] - rolling_median)
    outliers = deviation > threshold
    df.loc[outliers, column] = np.nan
    df[column] = df[column].interpolate(method="linear").bfill().ffill()
    return df

def calculate_rolling_average(df: pd.DataFrame, column: str, window_size: int) -> pd.DataFrame:
    df[column] = df[column].rolling(window=window_size, center=True).mean()
    df[column] = df[column].bfill().ffill()
    return df

def preprocessing_coasting_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    df = df.rename(columns = {"Gradient_deg": "gradient_deg"})
    df = df.sort_values(by="timestamp").reset_index(drop=True)
    
    # Clean telemetry spikes and smooth signal noise
    df = remove_outliers(df, "velocity_ms", threshold=2, window_size=10)
    df = remove_outliers(df, "gradient_deg", threshold=1.5, window_size=10)
    df = remove_outliers(df, "latitude", threshold=0.0005, window_size=5)
    df = remove_outliers(df, "longitude", threshold=0.0005, window_size=5)
    
    df = calculate_rolling_average(df, "velocity_ms", window_size=3)
    df = calculate_rolling_average(df, "gradient_deg", window_size=3)

    print("Telemetry Stats:")
    print(df.describe())
    return df

def process_cd_crr(df: pd.DataFrame, mass: float, area: float, air_density: float):
    """
    Solves the physics model: Total_Force = Drag + Rolling_Resistance + Gravity
    Linearized as y = Ax + B, where y is Force and x is Velocity Squared (v^2)
    """
    df["acceleration_ms2"] = df["velocity_ms"].diff() # Assumes dt = 1s
    theta_rad = np.radians(df["gradient_deg"])
    grad_resistance = mass * 9.81 * np.sin(theta_rad)
    
    # Isolate resistive forces from total deceleration and gravity
    coasting_force = -(mass * df["acceleration_ms2"] + grad_resistance)
    
    v_squared = df["velocity_ms"] ** 2
    A_matrix = np.vstack([v_squared, np.ones(len(v_squared))]).T
    
    # Mask NaNs (including first row from .diff()) to satisfy lstsq solver
    valid_mask = ~np.isnan(coasting_force) & ~np.isnan(v_squared)
    A_matrix = A_matrix[valid_mask]
    coasting_force = coasting_force[valid_mask]

    # Ordinary Least Squares (OLS) to find slope and intercept
    coefficients, _ , _ , _ = np.linalg.lstsq(A_matrix, coasting_force, rcond=None)
    slope = coefficients[0]
    intercept = coefficients[1]

    # Reverse-engineer coefficients from slope/intercept definitions
    c_d = slope / (0.5 * air_density * area)
    c_rr = intercept / (mass * 9.81)
    
    return c_d, c_rr, slope, intercept

def generate_plot(df, mass, slope, intercept, c_d):
    """Visualizes the linearized model fit against cleaned telemetry data."""

    v_sq = df['velocity_ms'] ** 2
    acc = df['velocity_ms'].diff() # dt = 1s
    grad_resistance = mass * 9.81 * np.sin(np.radians(df['gradient_deg']))
    force = -(mass * acc + grad_resistance)

    BG     = '#0D0D0D'
    PANEL  = '#1A1A1A'
    ORANGE = '#E87722'
    WHITE  = '#F0F0F0'
    DIM    = '#555555'

    fig, ax = plt.subplots(figsize=(13, 4))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    for spine in ax.spines.values():
        spine.set_edgecolor(DIM)
    ax.tick_params(colors=WHITE, labelsize=9)
    ax.grid(True, color=DIM, linewidth=0.4, linestyle='--', alpha=0.6)

    ax.scatter(
        v_sq, force,
        color=ORANGE, alpha=0.55, s=8,
        linewidths=0,                   
        label='Telemetry data', zorder=3
    )

    v_sq_range  = np.linspace(0, v_sq.max(), 300)
    model_force = slope * v_sq_range + intercept

    ax.plot(
        v_sq_range, model_force,
        color=WHITE, linewidth=1.6,
        label=f'Linear fit  ($C_d$ = {c_d:.4f})',
        zorder=4
    )

    ax.set_title('Coasting Analysis — Cd & Crr Estimation',
                 color=WHITE, pad=10)
    ax.set_xlabel('$v^2$  (m²/s²)', color=WHITE)
    ax.set_ylabel('Coasting force  (N)', color=WHITE)
    ax.set_xlim(left=0)
    
    leg = ax.legend(
        fontsize=8, facecolor=PANEL, edgecolor=DIM,
        framealpha=0.15, labelcolor=WHITE
    )

    fig.tight_layout()
    fig.savefig('plot_coasting.png', dpi=150, facecolor=fig.get_facecolor())
    plt.show()

if __name__ == "__main__":
    telemetry_df = preprocessing_coasting_data("telemetry_A.csv")
    
    MASS = 330 # kg - Approx Aagneya + driver weight
    AREA = 1.155 # m^2 - Aagneya frontal area approx 1.1m height x 1.4m width * 0.75 (shape factor)
    AIR_DENSITY = 1.18 # kg/m^3 - Average air density in Chennai

    c_d, c_rr, slope, intercept = process_cd_crr(telemetry_df, MASS, AREA, AIR_DENSITY)
    generate_plot(telemetry_df, MASS, slope, intercept, c_d)
    
    print(f"\nResults:")
    print(f"Estimated Drag Coefficient (C_d): {c_d:.4f}")
    print(f"Estimated Rolling Resistance Coefficient (C_rr): {c_rr:.6f}")

