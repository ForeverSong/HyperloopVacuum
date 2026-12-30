"""Small dots that stand for the residual air in the drawings (Fig. 1a, Fig. 2a and b, graphical abstract).

One texture for all of them: a blue-noise (Poisson-disc) set with a fixed seed is laid over the whole region and then
culled, so the number of dots per area is the same everywhere and in every drawing; nothing is pushed into the narrow
gaps. A dot is dropped if it lies on or near a body, a wall, a text, an arrow or a leader. Lengths in mm on the page.
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path

import hlstyle as hs

D_MIN = 1.6                      # least distance between two dots (mm)
SIZE = 0.7                       # diameter (pt)
COLOUR = hs.RULE
CLEAR, WALL = 1.0, 0.55          # clearance to text, arrows and leaders; to bodies and walls (mm)


def blue_noise(x0, x1, y0, y1, d=D_MIN, seed=7, tries=40):
    """Dart throwing on a background grid; the density is even up to the border because the box is overfilled by 2 d."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1 = x0 - 2 * d, x1 + 2 * d, y0 - 2 * d, y1 + 2 * d
    P = np.empty((0, 2))
    for q in rng.uniform((x0, y0), (x1, y1), (int(tries * (x1 - x0) * (y1 - y0) / d ** 2), 2)):
        if not len(P) or np.min(np.sum((P - q) ** 2, 1)) >= d * d:
            P = np.vstack([P, q])
    return P


def distance(P, L):
    """Distance of the points P to the polyline L."""
    L = np.asarray(L, float)
    out = np.full(len(P), np.inf)
    for a, b in zip(L[:-1], L[1:]):
        e = b - a
        t = np.clip((P - a) @ e / max(e @ e, 1e-12), 0, 1)
        out = np.minimum(out, np.hypot(*(P - a - t[:, None] * e).T))
    return out


def scatter(ax, region, bodies=(), walls=(), zorder=2.6, seed=7):
    """Dots inside the closed polygon `region`, outside the closed polygons `bodies`. ax: the axes in mm of the page. Call it
    last: the texts, lines and arrows already on ax are avoided, `walls` are the lines that need the small clearance."""
    region = np.asarray(region, float)
    P = blue_noise(*region[:, 0][[region[:, 0].argmin(), region[:, 0].argmax()]],
                   *region[:, 1][[region[:, 1].argmin(), region[:, 1].argmax()]], seed=seed)
    ok = Path(region).contains_points(P) & (distance(P, np.r_[region, region[:1]]) > WALL)
    for b in bodies:
        b = np.asarray(b, float)
        ok &= ~Path(b).contains_points(P) & (distance(P, np.r_[b, b[:1]]) > WALL)
    ax.figure.canvas.draw()
    inv = ax.transData.inverted()
    for t in ax.texts:
        (a, c), (b, d) = inv.transform(t.get_window_extent())
        ok &= np.hypot(np.maximum(np.maximum(a - P[:, 0], P[:, 0] - b), 0),
                       np.maximum(np.maximum(c - P[:, 1], P[:, 1] - d), 0)) > CLEAR
    for a in list(ax.lines) + [p for p in ax.patches if isinstance(p, FancyArrowPatch)]:
        if isinstance(a, Line2D):
            L = inv.transform(a.get_transform().transform(a.get_xydata()))
            L = L if len(L) > 1 else np.r_[L, L]
        else:
            L = np.asarray(a._posA_posB, float)
        ok &= distance(P, L) > (WALL if any(a is w for w in walls) else CLEAR)
    P = P[ok]
    ax.plot(P[:, 0], P[:, 1], ls="none", marker="o", ms=SIZE, mfc=COLOUR, mec="none", mew=0, zorder=zorder)
    print(f"residual air: {len(P)} dots")
    return P
