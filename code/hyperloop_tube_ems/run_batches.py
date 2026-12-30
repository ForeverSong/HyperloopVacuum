"""
Batch definitions for the tube-air reduced-order model runs.

static_batch(i): pairs of runs at static heave offsets +/- delta, giving the
                 static aerodynamic heave stiffness K = -dF/dz.
dynamic_batch(i): reference run and multi-sine forced-heave run for each case,
                  giving H(i omega) = F/z.
Each function returns (names, configs); run with BatchSolver and pickle the
output next to the names.
"""
import numpy as np

from .aero_rom import PodTube

DELTA = 0.005                       # static offset for the stiffness [m]
BETA, E0 = 0.5, 0.138               # blockage ratio, static offset of the pod centre (top gap 0.2 m)
PRESSURES = (100.0, 1000.0, 10000.0, 101325.0)

FREQS = np.array([2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0])   # whole periods in the 1 s fit window
AMP = 0.5e-3                        # heave amplitude of each component [m]
T0, RAMP, T_FIT, T_END = 0.4, 0.1, (0.6, 1.6), 1.6


def schroeder_phases(n):
    k = np.arange(1, n + 1)
    return -np.pi * k * (k - 1) / n


def _pair(name, geo, **kw):
    return ([f"{name} z=+d", f"{name} z=-d"],
            [dict(geo=geo, zs=+DELTA, **kw), dict(geo=geo, zs=-DELTA, **kw)])


def static_batch(i):
    main = PodTube(beta=BETA, e0=E0)
    conc = PodTube(beta=BETA, e0=0.0)
    items = []
    if i == 0:
        items += [_pair("inviscid full", main, p=100.0, friction=False, cross_flow="full"),
                  _pair("inviscid tube_only", main, p=100.0, friction=False, cross_flow="tube_only")]
        items += [_pair(f"viscous full p={p:g}", main, p=p, friction=True, cross_flow="full")
                  for p in PRESSURES]
    else:
        items += [_pair(f"viscous tube_only p={p:g}", main, p=p, friction=True, cross_flow="tube_only")
                  for p in PRESSURES]
        items += [_pair("concentric inviscid full", conc, p=100.0, friction=False, cross_flow="full"),
                  _pair("concentric viscous full p=100", conc, p=100.0, friction=True, cross_flow="full"),
                  _pair("viscous full p=10", main, p=10.0, friction=True, cross_flow="full")]
    names = [n for pair in items for n in pair[0]]
    cfgs = [c for pair in items for c in pair[1]]
    return names, cfgs


SPEEDS = (60.0, 100.0, 150.0, 200.0, 250.0, 300.0)


def speed_batch(i):
    """Inviscid static stiffness at 100 Pa for pod speeds below and above choking."""
    main = PodTube(beta=BETA, e0=E0)
    items = [_pair(f"inviscid full V={V:g}", main, p=100.0, friction=False, cross_flow="full", V=V)
             for V in SPEEDS[3 * i:3 * i + 3]]
    names = [n for pair in items for n in pair[0]]
    cfgs = [c for pair in items for c in pair[1]]
    return names, cfgs


def dynamic_batch(i):
    main = PodTube(beta=BETA, e0=E0)
    mot = dict(t0=T0, ramp=RAMP, freqs=FREQS, amps=np.full(FREQS.size, AMP),
               phases=schroeder_phases(FREQS.size))
    cases = ([("viscous full p=100", dict(p=100.0, friction=True)),
              ("viscous full p=1000", dict(p=1000.0, friction=True)),
              ("inviscid full", dict(p=100.0, friction=False))] if i == 0 else
             [("viscous full p=10000", dict(p=10000.0, friction=True)),
              ("viscous full p=101325", dict(p=101325.0, friction=True)),
              ("viscous tube_only p=100", dict(p=100.0, friction=True, cross_flow="tube_only"))])
    names, cfgs = [], []
    for name, kw in cases:
        kw = dict(kw)
        kw.setdefault("cross_flow", "full")
        names += [f"{name} ref", f"{name} osc"]
        cfgs += [dict(geo=main, **kw), dict(geo=main, motion=mot, **kw)]
    return names, cfgs
