import pandas as pd 
import numpy as np
import srtm

def calculate_haversine(long1, lat1, long2, lat2):
    R = 6371000 # Earth radius in meters
    long1_rad, lat1_rad = np.radians(long1), np.radians(lat1)
    long2_rad, lat2_rad = np.radians(long2), np.radians(lat2)
    
    delta_phi = lat2_rad - lat1_rad
    delta_lambda = long2_rad - long1_rad
    
    a = np.sin(delta_phi/2)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lambda/2)**2
    return R * (2 * np.arctan2(np.sqrt(a), np.sqrt(1-a)))

def calculate_heading(long1, lat1, long2, lat2):
    lat1_rad, lat2_rad = np.radians(lat1), np.radians(lat2)
    delta_lambda = np.radians(long2- long1)
    
    y = np.sin(delta_lambda)*np.cos(lat2_rad)
    x = np.cos(lat1_rad)*np.sin(lat2_rad) - np.sin(lat1_rad) * np.cos(lat2_rad) * np.cos(delta_lambda)
    
    initial_bearing = np.arctan2(y, x)    
    return (np.degrees(initial_bearing) + 360) % 360

# --- 1. LOAD & RESAMPLE ---
print("Loading osrm coordinates")
df = pd.read_csv('osrm_coordinates.csv')

df["prev_lat"] = df["latitude"].shift(1)
df["prev_long"] = df["longitude"].shift(1)
df["step_distance"] = calculate_haversine(df["prev_long"], df["prev_lat"], df["longitude"], df["latitude"]).fillna(0)
df["cumulative_distance"] = df["step_distance"].cumsum()

# 50m chosen to match SRTM's practical accuracy and keep dataset size manageable
SAMPLING_RATE = 50.0
sampled_distances = np.arange(0, df["cumulative_distance"].max(), SAMPLING_RATE)

sampled_df = pd.DataFrame({
    "distance_m": sampled_distances,
    "longitude": np.interp(sampled_distances, df["cumulative_distance"], df["longitude"]).round(6),
    "latitude": np.interp(sampled_distances, df["cumulative_distance"], df["latitude"]).round(6)
})

# --- 2. ALTITUDE (SRTM) ---
print("SRTM elevation data retrieval")
elevation_data = srtm.get_data()
all_elevations = []

for index, row in sampled_df.iterrows():
    alt = elevation_data.get_elevation(row['latitude'], row['longitude'])
    if alt is None:
        alt = all_elevations[-1] if all_elevations else 0
    all_elevations.append(alt)

sampled_df["altitude_m"] = all_elevations
# window=5 smooths SRTM noise without losing real elevation changes
sampled_df["altitude_m"] = sampled_df["altitude_m"].rolling(window=5, center=True).mean().bfill().ffill()

# --- 3. HEADING & SLOPE ---
print("Calculating heading and slope")
sampled_df["next_lat"] = sampled_df["latitude"].shift(-1)
sampled_df["next_long"] = sampled_df["longitude"].shift(-1)
sampled_df["next_alt"] = sampled_df["altitude_m"].shift(-1)

sampled_df["heading_deg"] = calculate_heading(
    sampled_df["longitude"], sampled_df["latitude"], 
    sampled_df["next_long"], sampled_df["next_lat"]
).round(2)

sampled_df["heading_deg"] = sampled_df["heading_deg"].ffill()

sampled_df["delta_alt"] = sampled_df["next_alt"] - sampled_df["altitude_m"]
sampled_df["gradient_deg"] = np.degrees(np.arctan(sampled_df["delta_alt"] / SAMPLING_RATE)).round(2)
sampled_df["gradient_deg"] = sampled_df["gradient_deg"].ffill()

sampled_df = sampled_df.drop(columns=["next_lat", "next_long", "next_alt", "delta_alt"])

# --- 4. SAVE FINAL DATASET ---
sampled_df.to_csv("final_race_telemetry.csv", index=False)
print(f"Generated {len(sampled_df)} 50-meter track segments.")
print("Saved to final_race_telemetry.csv")