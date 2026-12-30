"""
Proxy tube designer: steel tubes that a designer could plausibly choose for a
given diameter and vacuum, using classical external-pressure rules.

Checks (net external pressure dp = p_atm - p_inside, safety factor SF):
  * unstiffened long tube, elastic buckling (Bresse-Bryan):
        p_cr = E h^3 / (4 (1 - nu^2) R^3)
  * shell between rings (Windenburg-Trilling approximation of von Mises):
        p_cr = 2.42 E (h/D)^2.5 / ((1 - nu^2)^0.75 (L/D - 0.45 (h/D)^0.5))
  * general instability of ring + effective shell (n = 2, Bresse with I_e):
        p_cr = 3 E I_e / (R_c^3 L),   effective shell width L_e = min(L, 1.56 sqrt(R h))
  * membrane yield of the smeared section and of the ring:
        dp R / (h + A_r / L) <= f_y / gamma_M,  dp R L / (A_r + L_e h) <= f_y / gamma_M
Rings: external flat bars, depth b_r, thickness t_r = max(10 mm, b_r / 10).
"""
import numpy as np
import pandas as pd

E_S, NU, RHO_S, FY = 210e9, 0.3, 7850.0, 355e6
P_ATM = 101325.0


def bresse(h, R, E=E_S, nu=NU):
    return E * h ** 3 / (4 * (1 - nu ** 2) * R ** 3)


def windenburg_trilling(h, R, L, E=E_S, nu=NU):
    D = 2 * R
    den = (1 - nu ** 2) ** 0.75 * (L / D - 0.45 * np.sqrt(h / D))
    return np.where(den > 0, 2.42 * E * (h / D) ** 2.5 / np.maximum(den, 1e-12), np.inf)


def ring_section(h, R, L, b_r, t_r):
    """Area, centroid radius and second moment of ring + effective shell width."""
    L_e = np.minimum(L, 1.56 * np.sqrt(R * h))
    A_s, A_r = L_e * h, b_r * t_r
    y_s, y_r = 0.0, h / 2 + b_r / 2                     # from shell mid-surface, outwards
    A = A_s + A_r
    yc = (A_s * y_s + A_r * y_r) / A
    I = (L_e * h ** 3 / 12 + A_s * (y_s - yc) ** 2
         + t_r * b_r ** 3 / 12 + A_r * (y_r - yc) ** 2)
    return dict(L_e=L_e, A_r=A_r, A=A, R_c=R + yc, I_e=I)


def evaluate(R, h, L=None, b_r=None, dp=P_ATM - 100.0, gamma_M=1.5):
    """Safety factors and mass per metre for one tube design (L = None: no rings)."""
    out = dict(R_m=R, h_mm=h * 1e3)
    out["SF_unstiffened"] = bresse(h, R) / dp
    mass = 2 * np.pi * R * h * RHO_S
    if L is None:
        out.update(ring_spacing_m=np.nan, ring_depth_mm=np.nan, ring_thick_mm=np.nan,
                   SF_interframe=np.nan, SF_general=out["SF_unstiffened"],
                   util_yield=dp * R / h / (FY / gamma_M))
    else:
        t_r = max(0.010, b_r / 10)
        rs = ring_section(h, R, L, b_r, t_r)
        out.update(ring_spacing_m=L, ring_depth_mm=b_r * 1e3, ring_thick_mm=t_r * 1e3,
                   SF_interframe=float(windenburg_trilling(h, R, L) / dp),
                   SF_general=3 * E_S * rs["I_e"] / (rs["R_c"] ** 3 * L) / dp,
                   util_yield=max(dp * R / (h + rs["A_r"] / L), dp * R * L / (rs["A_r"] + rs["L_e"] * h))
                   / (FY / gamma_M))
        mass += RHO_S * rs["A_r"] * 2 * np.pi * (R + h / 2 + b_r / 2) / L
    out["mass_kg_per_m"] = mass
    out["EI_tube_Nm2"] = E_S * np.pi * R ** 3 * h
    return out


def lightest(R, SF=3.0, h_fixed=None, dp=P_ATM - 100.0):
    """Lightest ring-stiffened design meeting SF on all buckling checks and yield."""
    hs = [h_fixed] if h_fixed else np.arange(0.006, 0.0301, 0.001)
    best = None
    for h in hs:
        for L in np.arange(0.5, 6.01, 0.25):
            for b in np.arange(0.05, 0.401, 0.01):
                d = evaluate(R, h, L, b, dp)
                if d["SF_interframe"] >= SF and d["SF_general"] >= SF and d["util_yield"] <= 1.0:
                    if best is None or d["mass_kg_per_m"] < best["mass_kg_per_m"]:
                        best = d
                    break                      # deeper rings only add mass
    return best


def minimal_unstiffened(R, SF=3.0, dp=P_ATM - 100.0):
    h = R * (4 * (1 - NU ** 2) * SF * dp / E_S) ** (1 / 3)
    h = np.ceil(h * 1e3) / 1e3
    return evaluate(R, h, dp=dp)


def design_table(radii=(1.1554, 1.25), SF=3.0):
    rows = []
    for R in radii:
        a = minimal_unstiffened(R, SF); a["design"] = "A: unstiffened"; rows.append(a)
        b = lightest(R, SF); b["design"] = "B: lightest ring-stiffened"; rows.append(b)
        c = lightest(R, SF, h_fixed=0.016); c["design"] = "C: 16 mm wall + rings"; rows.append(c)
    return pd.DataFrame(rows)
