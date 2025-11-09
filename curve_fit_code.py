import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# Load data
data = pd.read_csv("xy_data.csv")
t_vals = np.linspace(6, 60, len(data))
x_data, y_data = data['x'].to_numpy(), data['y'].to_numpy()

# Curve model
def model(params, t):
    theta_deg, M, X = params
    theta_rad = np.deg2rad(theta_deg)
    exp_part = np.exp(M * np.abs(t)) * np.sin(0.3 * t)
    x_model = t * np.cos(theta_rad) - exp_part * np.sin(theta_rad) + X
    y_model = 42 + t * np.sin(theta_rad) + exp_part * np.cos(theta_rad)
    return x_model, y_model

# L1 loss
def l1_error(params):
    x_pred, y_pred = model(params, t_vals)
    return np.sum(np.abs(x_data - x_pred) + np.abs(y_data - y_pred))

# Initial guess & bounds
initial_guess = [25.0, 0.0, 10.0]
bounds = [(0.0001, 49.9999), (-0.0499, 0.0499), (0.0001, 99.9999)]

# Optimization
res = minimize(l1_error, initial_guess, bounds=bounds, method='L-BFGS-B', options={'maxiter': 5000})
theta, M, X = res.x

# Generate fitted data
x_fit, y_fit = model(res.x, t_vals)

# Save results
with open("results.txt", "w") as f:
    f.write(f"Theta (degrees): {theta:.6f}\nM: {M:.8f}\nX: {X:.6f}\n")

# Plot
plt.figure(figsize=(10,5))
plt.scatter(x_data, y_data, s=10, color='blue', label='Observed')
plt.plot(x_fit, y_fit, color='red', label='Fitted Curve', linewidth=1.5)
plt.legend(); plt.xlabel('x'); plt.ylabel('y'); plt.axis('equal')
plt.title('Observed vs Fitted Curve')
plt.savefig("curve_fit_plot.png", dpi=300)
plt.close()

print("Theta (deg):", theta)
print("M:", M)
print("X:", X)
