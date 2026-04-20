
import numpy as np
import pandas as pd

df = pd.read_csv('test_telemetry.csv')

# Initial audit
print("Initial Audit")
print(f"Shape: {df.shape}")
print(f"Data Types:\n{df.dtypes}")
print(f"Null Counts:\n{df.isnull().sum()}")
print(df.head())

# Sort by timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

# Apply the cleaning filters
df["velocity_kmh"] = df["velocity_kmh"].clip(lower=0)
df.loc[df["velocity_kmh"] > 120, "velocity_kmh"] = np.nan

df.loc[df["battery_voltage"] > 160, "battery_voltage"] = np.nan

df["solar_irradiance_wm2"] = df["solar_irradiance_wm2"].clip(lower=0)
df.loc[df["solar_irradiance_wm2"] > 1200, "solar_irradiance_wm2"] = np.nan

df.loc[(df["motor_current_A"] > 50) | (df["motor_current_A"] < -50), "motor_current_A"] = np.nan

# Interpolate and fill edge NaNs
df = df.interpolate(method="linear").bfill().ffill()

# Compute solar power input
PANEL_AREA_M2 = 4        # Assuming a panel area of 4 square meters
PANEL_EFFICIENCY = 0.2   # Assuming an efficiency of 20%
df["power_input_W"] = df["solar_irradiance_wm2"] * PANEL_AREA_M2 * PANEL_EFFICIENCY

print("Cleaned Data Sample")
print(df.head())




