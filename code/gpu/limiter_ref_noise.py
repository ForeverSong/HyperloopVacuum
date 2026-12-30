"""Steadiness of the stationary-pod lift with each limiter, per level, and the single-sine cases that exist."""
import json, os, sys
import numpy as np
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "code", "gpu"))
import compare_dynamic as cdyn
T0, T1 = 0.45, 2.15
for level in sys.argv[1:]:
    for name, case in (("Minmod", "euler_ref_long"), ("vanLeer", "vl_ref_long")):
        cj = os.path.join(ROOT, "code", "gpu", "ref", level, case, "case.json")
        if not os.path.exists(cj):
            print(level, name, "no case"); continue
        md = json.load(open(cj)); p = md["p"]
        try:
            tr, Fr = cdyn.gpu_forces(level, case)
        except Exception as e:
            print(level, name, "no forces", e); continue
        Fr = np.asarray(Fr); zr = Fr[:, 2] if Fr.ndim == 2 else Fr
        t = np.linspace(T0, min(T1, tr[-1]), 34001)
        r = np.interp(t, tr, zr) / p
        rr = r - np.polyval(np.polyfit(t, r, 1), t)
        S = np.abs(np.fft.rfft(rr * np.hanning(rr.size))) * 2 / (0.5 * rr.size)
        f = np.fft.rfftfreq(rr.size, t[1] - t[0])
        top = np.argsort(S[1:400])[::-1][:5] + 1
        i886 = np.argmin(abs(f - 8.86))
        print(f"{level} {name}: lift/p mean {r.mean():+.5f}, std {r.std():.2e} ({100*r.std()/abs(r.mean()):.2f} % of the lift), "
              f"thirds {r[:11333].std():.1e} {r[11333:22666].std():.1e} {r[22666:].std():.1e}; line near 8.86 Hz {S[i886-1:i886+2].max():.1e}")
        print("     largest lines (Hz: m^2): " + ", ".join(f"{f[i]:.1f}: {S[i]:.1e}" for i in sorted(top)))
    for case in ("sinea_osc", "sineb_osc", "vl_sineb_long"):
        cj = os.path.join(ROOT, "code", "gpu", "ref", level, case, "case.json")
        if os.path.exists(cj):
            md = json.load(open(cj))
            keep = {k: md[k] for k in ("t_end", "limiter", "ref") if k in md}
            print(f"     {case}: motion {md.get('motion')}, {keep}")
