"""Scale of the boundary layer on the pod against the gap, for Section 2.2 of the manuscript.

  python code/boundary_layer_estimate.py

Flat-plate relations at the conditions of the tube (293.15 K, speed of the pod), as a scale estimate:
  laminar    (Blasius)          delta_99 = 5.0 x / sqrt(Re_x),      delta* = 1.72 x / sqrt(Re_x)
  turbulent  (1/7-power law)    delta    = 0.37 x / Re_x^(1/5),      delta* = delta / 8 = 0.046 x / Re_x^(1/5)
  transition at Re_x = 5e5 (as in the friction closure of the reduced-order model).
The share of the gap cross-section is delta* times the pod perimeter over pi R^2 (1 - beta).
In the choked gap the gas is denser and faster than in the tube by 10-25 %, which makes the layer 5-10 % thinner
than printed here; the layer on the tube wall is thinner still, because the tube wall moves with the gas
(300 m/s against about 340 m/s in the frame of the pod).
"""
import numpy as np

R_GAS, T, V = 287.05, 293.15, 300.0
R, BETA, L, E0 = 1.1554, 0.5, 20.0, 0.138
mu = 1.458e-6 * T ** 1.5 / (T + 110.4)
rp = R * np.sqrt(BETA)
A_gap = np.pi * R ** 2 * (1 - BETA)
per = 2 * np.pi * rp
top, bottom = R - E0 - rp, R + E0 - rp
print(f"mu = {mu:.4e} Pa s, pod radius {rp:.4f} m, gap area {A_gap:.3f} m^2, pod perimeter {per:.3f} m, gaps {top:.3f} / {bottom:.3f} m")
print(f"{'p (Pa)':>9s} {'Re_L':>9s} {'x (m)':>6s} {'regime':>10s} {'delta (m)':>10s} {'delta* (m)':>11s} {'delta*/top gap':>15s} {'share of gap area':>18s}")
for p in (100.0, 1.0e3, 1.0e4, 101325.0):
    rho = p / (R_GAS * T)
    for x in (10.0, 20.0):
        Re = rho * V * x / mu
        if Re < 5e5:
            d, ds, reg = 5.0 * x / np.sqrt(Re), 1.72 * x / np.sqrt(Re), "laminar"
        else:
            d = 0.37 * x / Re ** 0.2
            ds, reg = d / 8.0, "turbulent"
        print(f"{p:9.0f} {rho * V * L / mu:9.2e} {x:6.1f} {reg:>10s} {d:10.4f} {ds:11.4f} {100 * ds / top:14.1f}% {100 * ds * per / A_gap:17.1f}%")
