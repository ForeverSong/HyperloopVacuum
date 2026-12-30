"""External check: front (precursor) shock of a pod in a tube. Unsteady RANS of Le, Jang, Lee and Ryu, Mathematics 8 (2020)
1973, Fig. 16 (pod 3 m x 43 m, tube 5 or 6 m, 101.325 Pa, 300 K; values read from the published figure by pixel
analysis of the markers, calibrated on the axis ticks) against the one-dimensional leaky-piston theory of the paper."""
import os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
from hyperloop_tube_ems.gasdyn import leaky_piston
V = np.array([100, 150, 200, 250, 300, 350.0])
P1, T1, R = 101.325, 300.0, 287.058
LE = {0.36: dict(p2=[112.40, 120.69, 133.61, 151.83, 174.70, 203.00], vs=[358.93, 376.66, 391.55, 414.68, 442.12, 473.34]),
      0.25: dict(p2=[108.59, 114.99, 124.90, 139.57, 159.38, 184.78], vs=[358.06, 366.12, 378.78, 397.28, 424.24, 453.41])}
a1 = np.sqrt(1.4 * R * T1)
rows = []
print(f"speed of sound {a1:.1f} m/s")
print(" BR   V (m/s)  choked   p2 (Pa): RANS  theory   diff    shock speed (m/s): RANS  theory   diff")
for beta, d in LE.items():
    for i, v in enumerate(V):
        s = leaky_piston(beta, v, T1=T1, R=R)
        p2, vs = s["p21"] * P1, s["Ms"] * a1
        if s["choked"]:
            print(f"{beta:5.2f} {v:7.0f}   yes    {d['p2'][i]:12.1f} {p2:7.1f} {100 * (p2 / d['p2'][i] - 1):+6.1f}%   {d['vs'][i]:22.1f} {vs:7.1f} {100 * (vs / d['vs'][i] - 1):+6.1f}%")
        else:
            print(f"{beta:5.2f} {v:7.0f}   no     {d['p2'][i]:12.1f}       -                 {d['vs'][i]:22.1f}       -")
        rows.append([beta, v, int(s["choked"]), d["p2"][i], p2 if s["choked"] else np.nan, d["vs"][i], vs if s["choked"] else np.nan])
out = os.path.join(ROOT, "tables", "external_front_shock_Le2020.csv")
np.savetxt(out, np.array(rows), delimiter=",", fmt="%.6g", comments="",
           header="BR,V_m_s,choked_1D,p2_RANS_Pa,p2_theory_Pa,shock_speed_RANS_m_s,shock_speed_theory_m_s")
print("written", out)