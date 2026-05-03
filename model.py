import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from scipy.optimize import curve_fit

# =========================
# 1. Load data
# =========================
data = pd.read_excel("Data Calc.xlsx")

# Ensure correct column names
# (change these if needed)
x_vals = data['x'].values
y_vals = data['y'].values
T_vals = data['Temperature (Celsius)'].values

print(data.head())

# =========================
# 2. MODEL 1 (Quadratic)
# =========================

# Create feature matrix
X = np.column_stack([
    x_vals,
    y_vals,
    x_vals**2,
    y_vals**2,
    x_vals*y_vals
])

# Fit model
model1 = LinearRegression()
model1.fit(X, T_vals)

# Extract coefficients
a = model1.intercept_
b, c, d, e, f = model1.coef_

print("\nModel 1 coefficients:")
print(f"a={a}, b={b}, c={c}, d={d}, e={e}, f={f}")

# Predictions
pred1 = model1.predict(X)

# =========================
# 3. MODEL 2 (Nonlinear)
# =========================

def model2(coords, A, B, alpha, x0, y0):
    x, y = coords
    r2 = (x - x0)**2 + (y - y0)**2
    return A + B / (1 + alpha * r2)

# Initial guesses (important for stability)
initial_guess = [
    T_vals.mean(),   # A
    2,               # B
    0.5,             # alpha
    x_vals.mean(),   # x0
    y_vals.mean()    # y0
]

try:
    params, _ = curve_fit(
        model2,
        (x_vals, y_vals),
        T_vals,
        p0=initial_guess,
        maxfev=20000   # more iterations = more stable
    )

    A, B, alpha, x0, y0 = params

    print("\nModel 2 parameters:")
    print(f"A={A}, B={B}, alpha={alpha}, x0={x0}, y0={y0}")

    pred2 = model2((x_vals, y_vals), *params)

    model2_success = True

except Exception as e:
    print("\nModel 2 failed to fit:")
    print(e)
    model2_success = False

# =========================
# 4. Compare models
# =========================

mse1 = np.mean((pred1 - T_vals)**2)
print("\nMSE Model 1:", mse1)

if model2_success:
    mse2 = np.mean((pred2 - T_vals)**2)
    print("MSE Model 2:", mse2)
# Coefficient matrix [x, y]
A = [[1.252e-4, 3.34e-6],
     [3.34e-6,  6.08e-6]]

# Right-hand side
b = [0.0161, 0.00229]

# Solve
x, y = np.linalg.solve(A, b)

print(f"x = {x:.4f}")
print(f"y = {y:.4f}")
