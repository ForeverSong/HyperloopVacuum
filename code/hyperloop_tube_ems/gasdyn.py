"""
One-dimensional gas-dynamics relations used to check the tube-air model:
isentropic area-Mach relation, the choking (isentropic) limit, the leaky-piston
solution for a pod in a tube (normal shock ahead + choked bypass), Fanno flow.
"""
import numpy as np
from scipy.optimize import brentq

GAM = 1.4
RGAS = 287.05


def a_star_over_a(M, g=GAM):
    """A*/A at Mach M (isentropic)."""
    return M * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * M * M)) ** (-(g + 1.0) / (2.0 * (g - 1.0)))


def mach_subsonic_from_area(a_star_a, g=GAM):
    """Subsonic Mach number with A*/A = a_star_a (0 < a_star_a <= 1)."""
    return brentq(lambda M: a_star_over_a(M, g) - a_star_a, 1e-9, 1.0)


def choking_blockage(M, g=GAM):
    """Blockage ratio above which an isentropic bypass chokes at free-stream Mach M."""
    return 1.0 - a_star_over_a(M, g)


def leaky_piston(beta, V, T1=293.15, g=GAM, R=RGAS):
    """Pod (blockage beta) moving at V into still gas.

    Returns dict: choked flag, shock Mach Ms, shock speed relative to the pod
    (pod frame, upstream positive), p2/p1, rho2/rho1, T2/T1, the lab velocity of
    the pushed gas u2, and the Mach number of the gas approaching the pod M2r."""
    a1 = np.sqrt(g * R * T1)
    M2r = mach_subsonic_from_area(1.0 - beta, g)
    if V / a1 <= M2r:
        return dict(choked=False, Ms=1.0, Us_rel=a1 - V, p21=1.0, rho21=1.0, T21=1.0,
                    u2=0.0, M2r=V / a1)

    def state(Ms):
        u2 = 2.0 / (g + 1.0) * a1 * (Ms - 1.0 / Ms)
        T21 = (2 * g * Ms ** 2 - (g - 1)) * ((g - 1) * Ms ** 2 + 2) / ((g + 1) ** 2 * Ms ** 2)
        return u2, T21

    def resid(Ms):
        u2, T21 = state(Ms)
        return (V - u2) / (a1 * np.sqrt(T21)) - M2r

    Ms = brentq(resid, 1.0 + 1e-12, 10.0)
    u2, T21 = state(Ms)
    p21 = 1.0 + 2.0 * g / (g + 1.0) * (Ms ** 2 - 1.0)
    rho21 = (g + 1.0) * Ms ** 2 / ((g - 1.0) * Ms ** 2 + 2.0)
    return dict(choked=True, Ms=Ms, Us_rel=Ms * a1 - V, p21=p21, rho21=rho21, T21=T21,
                u2=u2, M2r=M2r)


def fanno_param(M, g=GAM):
    """4 cf L*/D_h from Mach M to choking (Fanno line)."""
    return ((1.0 - M * M) / (g * M * M)
            + (g + 1.0) / (2.0 * g) * np.log((g + 1.0) * M * M / (2.0 + (g - 1.0) * M * M)))


def mach_subsonic_from_fanno(val, g=GAM):
    """Subsonic inlet Mach number of a duct with 4 cf L/D_h = val that chokes at its exit."""
    return brentq(lambda M: fanno_param(M, g) - val, 1e-6, 1.0 - 1e-12)
