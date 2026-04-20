import math 

#Given parameters
T_max = 1.5 * 3600
L = 30000
E_current = 1.5*1000*3600
E_min = 0.2 * 1000* 3600
E = E_current - E_min
P_solar = 250 

#Assumed constants
k = 0.06 # 1/2 * rho * C_d * A, where rho is 1.18(Chennai), C_d is 0.0845 and A is 1.155 m^2 (prev qns)
eta = 0.90 # Given in the previous question of this section
P_losses = 265.5 # Crr = 0.0048, mass = 330 kg, g = 9.81 m/s^2, cruising speed assumed as 17 m/s (60 km/h)

def newton_raphson(N, tolerance=1e-6):
    v = math.sqrt(E*eta/(N*L*k))
    for _ in range(100):
        f = (N*L*k/eta)*v**3 - E*v + (P_losses/eta - P_solar)
        f_v = 3*(N*L*k/eta)*v**2 - E
        if f_v == 0:
            break

        v_new = v - f/f_v
        if abs(v_new - v) < tolerance:
            return v_new
        v = v_new
    return v

N = 1
optimal_N = 0
v_target = 0

while True:
    v_min = N*L/T_max
    v_max = newton_raphson(N, tolerance=1e-6)

    if v_max >= v_min:
        print(f"N={N} is valid. Battery allows up to {v_max:.2f} m/s. Required is {v_min:.2f} m/s.")
        optimal_N = N
        v_target = v_min 
        N += 1
    else:
        print(f"N={N} is not possible. Battery only allows {v_max:.2f} m/s. Required is {v_min:.2f} m/s.")
        break

print("-" * 50)
print(f"FINAL RESULT: The car can complete {optimal_N} loops.")
print(f"Optimal Target Velocity: {v_target:.2f} m/s ({v_target * 3.6:.2f} km/h)")

    