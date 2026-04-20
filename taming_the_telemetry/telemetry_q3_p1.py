# Original function
def f(x,s):
    r = None
    mx = -1
    for i in range(len(s)):
        v = x[i]
        q = 0
        for j in range(len(s)):
            if s[j][0] == v:
                q = s[j][1]*s[j][2]*0.21*4.6
                if q > mx:
                    mx = q
                    r = v
    return r

# Modified function to enhance readability and efficiency

import numpy as np

PANEL_EFFICIENCY: float = 0.21
PANEL_AREA_M2: float = 4.6

def find_optimal_velocity(target_velocities: list[float], telemetry_data: list[list[float]]) -> float | None:
    """
    Identifies the velocity that yielded the maximum solar power generation.
    
    Args:
        target_velocities: 1D array/list of valid target speeds.
        telemetry_data: 2D array/list of logged data.
        
    Returns:
        The specific velocity (float) corresponding to maximum power, 
        or None if no target velocities exist in the telemetry logs.
    """
    targets_arr = np.asarray(target_velocities)
    telem_arr = np.asarray(telemetry_data)
    
    logged_velocities = telem_arr[:, 0]
    
    valid_mask = np.isin(logged_velocities, targets_arr)
    if not np.any(valid_mask):
        return None
        
    power_values = (telem_arr[valid_mask, 1] * telem_arr[valid_mask, 2] * PANEL_EFFICIENCY * PANEL_AREA_M2)
    max_idx = np.argmax(power_values)
    
    valid_velocities = logged_velocities[valid_mask]
    return valid_velocities[max_idx]


