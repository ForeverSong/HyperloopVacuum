"""Figure style of the manuscript (30 Dec 2026): the design system of manuscript/polish/design_system.md.

Drawn at 1:1 for the text width of 166 mm (graphical abstract 127 mm) in Times; axes placed in millimetres.

What encodes what
  hue        the model:  C3D blue = 3D Euler | CROM vermilion = reduced-order model (ROM) | CSH wine = shell guideway
             CLIT grey = models from the literature (quasi-steady estimate, beam) | INK = no air / rigid, theory
  lightness  a parameter inside a hue: mesh (CMESH) or tube pressure (PSEQ)
  pattern    solid = the case the panel is about | DASH = the model or variant compared with it |
             LDASH = quasi-steady | SHORT = extrapolated to zero cell size | DOT (round) = no air / rigid
  tint       F_STABLE = stable region | F_CONTEXT = a named range of an axis; one tint class per panel
  maps       SEQ = magnitude | DIV = sign, limits symmetric about zero
C3D is always the finest mesh shown in the panel (M4 in Figs 11-13; M2 in Figs 8-10, 11c, 14, 15): mesh_colour().
Frame of every data plot: closed, 1.0 pt ink, above lines and bands; inward major and minor ticks on all four sides
(frame(), no_minor(), minor()); images: outward ticks; plots under about 30 x 22 mm and colour bars: 0.7 pt, major only.
Text: FS 10 pt (axes, headers, the one value of a panel), FS_S 9 pt (names of series), FS_N 8 pt (notes).

A figure script asks for a role, not for a style:
    hs.setup();  fig = hs.figure(64);  a, b = hs.panels(fig, 2)
    ln, = a.plot(f, C, **hs.ROLE["3d"]);  hs.dots(a, f, C, hs.C3D);  hs.end_label(a, ln, "3D, M4")
    hs.title(a, "a", "Damping on four meshes");  hs.save(fig, "fig_name", strict=True)

Output folder: environment variable HL_OUT_DIR, default manuscript/figures. save() writes <name>.pdf and <name>.png
(200 dpi) there; the lint report and the greyscale / deuteranopia copies go to _check (inside HL_OUT_DIR when it is
set). HL_STRICT=1 makes save() raise on lint errors in every script. `python hlstyle.py --check` prints the
separation table of the palette, `python hlstyle.py --specimen` draws every helper on one sheet into _check.

Kept for compatibility with scripts not yet redrawn (flat equivalents, NOT for new code): C3DC, CQS, CBM, CNO, CBAND,
CN, HMAP, Sphere, SphereHandler, sphere, gbar, gpatch, background, finish_axes, note, shade, band_v, hatch_v,
legend_top, and the bg argument of axes().
"""
import io
import os
import re
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib import transforms
from matplotlib.collections import Collection, QuadMesh
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap, Normalize, to_hex, to_rgb, to_rgba
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Polygon, Rectangle
from matplotlib.ticker import AutoMinorLocator, FixedLocator, LogFormatter, LogLocator, NullFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
_ENV_OUT = os.environ.get("HL_OUT_DIR")
OUT = os.path.abspath(_ENV_OUT) if _ENV_OUT else os.path.normpath(os.path.join(HERE, "..", "figures"))
CHECK = os.environ.get("HL_CHECK_DIR") or os.path.join(OUT if _ENV_OUT else HERE, "_check")
MM = 1 / 25.4
TW = 166.0 * MM

# ------------------------------------------------------------------ sizes, weights, patterns
FS, FS_S, FS_N = 10, 9, 8
LW_LEAD, LW_MODEL, LW_FAM, LW_BODY, LW_AXIS, LW_RULE = 1.4, 1.0, 0.8, 0.6, 0.5, 0.4
# frame of the axes, pt: (spine width, major length, major width, minor length, minor width)
FRAME = dict(plot=(1.0, 4.0, 0.8, 2.2, 0.6), inset=(0.7, 2.5, 0.6, 0.0, 0.0))
Z_FRAME = 6.5                                  # above lines, bars and bands (up to 6), below markers (7) and text (8)
MS, MS_SQ, MS_KEY, MS_DENSE, MS_REF = 4.5, 4.0, 5.5, 3.2, 3.5
DASH, LDASH, SHORT = (0, (4.5, 2.0)), (0, (7.5, 2.5)), (0, (2.4, 1.4))
DOT = (0, (0.1, 2.0))                          # needs round caps: ROLE["noair"]; save() sets them where missing

# ------------------------------------------------------------------ palette (the only hex values of figure_code)
INK, TXT2, RULE = "#1A1A1A", "#555A60", "#6B7075"
C3D = "#0D4EA6"
CMESH = dict(M1="#A3BEE6", M2="#6F9BD6", M3="#3F78C5", M4=C3D)
CEXT = C3D                                     # extrapolated to zero cell size: SHORT dashes, open markers
CROM, T_ROM = "#D4561F", "#A8400F"             # line and fill; text
PSEQ = {100.0: "#F0B68F", 1000.0: "#E38954", 10000.0: "#D4561F", 101325.0: "#8E3510"}
PLAB = {10.0: "10 Pa", 100.0: "100 Pa", 1000.0: "1 kPa", 10000.0: "10 kPa", 101325.0: "1 atm"}
CSH, CSH2 = "#8F1D3F", "#CAA1AB"
CLIT = "#767676"
F_STABLE, F_CONTEXT, F_BODY, F_DARK = "#D6E4F5", "#EBEBEB", "#CED1D5", "#3A3D42"
POD3 = ("#E4E6E9", "#CED1D5", "#B9BCC1")       # 3D view, light / middle / dark tone
TUBE3 = ("#D5D7DA", "#B9BCC1", "#A6A9AE")
C_CELL = "#4D4D4D"                             # cell edges of the mesh figure, 0.25 pt
TEXT_INK = {C3D: C3D, CROM: T_ROM, CSH: CSH, CLIT: TXT2, INK: INK}
SEQ_HEX = ["#F3F7FC", "#C8D7ED", "#9CB7DF", "#7198D0", "#4778C1", "#1E58AB", "#0A3D80", "#022453"]
DIV_HEX = ["#073A7D", "#2460B7", "#719AD6", "#BCCFEC", "#F7F6F3", "#EBC7A1", "#D2833B", "#9C4803", "#662609"]
SEQ = LinearSegmentedColormap.from_list("hl_seq", SEQ_HEX)
DIV = LinearSegmentedColormap.from_list("hl_div", DIV_HEX)

# compatibility names
C3DC, CQS, CBM, CNO, CBAND = CMESH["M1"], CLIT, CLIT, INK, F_STABLE
CN = {0: CSH2, 2: CSH, 3: CSH2, 4: CSH2}

# plot keywords by role; z-order: context -5, stable tint 0, rules 1, literature 2, meshes 3, ROM 4, extrapolation 5,
# lead 6, markers 7, text 8
Z = dict(context=-5, stable=0, rule=1, lit=2, mesh=3, rom=4, ext=5, lead=6, mark=7, text=8)
ROLE = {
    "3d": dict(color=C3D, lw=LW_LEAD, ls="-", zorder=6),
    "3d_var": dict(color=C3D, lw=LW_MODEL, ls=DASH, zorder=5),
    "ext": dict(color=C3D, lw=LW_MODEL, ls=SHORT, zorder=5),
    "rom": dict(color=CROM, lw=LW_LEAD, ls="-", zorder=6),
    "rom_cmp": dict(color=CROM, lw=LW_MODEL, ls=DASH, zorder=4),
    "qs": dict(color=CLIT, lw=LW_MODEL, ls=LDASH, zorder=2),
    "beam": dict(color=CLIT, lw=LW_MODEL, ls="-", zorder=2),
    "noair": dict(color=INK, lw=LW_MODEL, ls=DOT, dash_capstyle="round", zorder=2),
    "noair_trace": dict(color=INK, lw=0.6, ls="-", zorder=2),
    "shell": dict(color=CSH, lw=LW_LEAD, ls="-", zorder=6),
    "shell_var": dict(color=CSH, lw=LW_MODEL, ls=DASH, zorder=5),
    "shell_other": dict(color=CSH2, lw=LW_MODEL, ls="-", zorder=3),
    "theory": dict(color=INK, lw=LW_FAM, ls="-", zorder=2)}
ROLE.update({m: dict(color=c, lw=LW_FAM, ls="-", zorder=3) for m, c in CMESH.items() if m != "M4"})
ROLE.update({p: dict(color=c, lw=LW_MODEL, ls="-", zorder=4) for p, c in PSEQ.items()})

# geometry of the pod
R, E0, LP, LN, LT = 1.1554, 0.138, 20.0, 2.5, 3.0
RP = R / np.sqrt(2.0)
REGIONS = (("nose", 0.0, 2.5), ("throat", 2.5, 6.0), ("parallel section", 6.0, 17.0), ("tail", 17.0, 20.0))
POD_X = (-0.4, 20.4)

BOLD_OK = ("fig12_stability_with_air", "graphical_abstract")      # files (Fig. 13 and the GA) that may hold one bold text


def setup():
    """Set the rcParams of the design system and create the output folders; call it first in every script."""
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS,
        "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS_S, "legend.frameon": False,
        "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.linewidth": FRAME["plot"][0], "axes.spines.top": True, "axes.spines.right": True, "axes.axisbelow": True,
        "axes.grid": False, "axes.prop_cycle": cycler(color=[C3D, CROM, CSH, CLIT]),
        **{f"{q}tick.{k}": v for q in "xy" for k, v in zip(
            ("direction", "major.size", "major.width", "minor.size", "minor.width", "major.pad", "minor.visible"),
            ("in", *FRAME["plot"][1:], 4.0 if q == "x" else 3.0, True))},
        "xtick.top": True, "xtick.bottom": True, "ytick.left": True, "ytick.right": True,
        "axes.labelpad": 2.0, "lines.linewidth": LW_MODEL, "lines.markersize": MS, "lines.markeredgewidth": 0.5,
        "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt", "lines.solid_joinstyle": "round",
        "lines.dash_joinstyle": "round", "patch.linewidth": 0, "hatch.linewidth": 0.4,
        "pdf.fonttype": 42, "savefig.bbox": "standard", "savefig.dpi": 600, "image.interpolation": "bilinear",
        "image.cmap": "hl_seq", "axes.unicode_minus": True, "legend.handlelength": 1.8, "legend.columnspacing": 1.4,
        "legend.handletextpad": 0.5, "legend.borderaxespad": 0.2, "legend.borderpad": 0.0})
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CHECK, exist_ok=True)


for _cm in (SEQ, DIV):
    mpl.colormaps.register(_cm, force=True)


def mesh_colour(m, lead="M4"):
    """Colour of mesh m ("M1".."M4"): the full blue if m is the finest mesh shown in the panel (lead)."""
    return C3D if m == lead else CMESH[m]


def mesh_role(m, lead="M4"):
    """Plot keywords of mesh m, given the finest mesh shown in the panel."""
    return dict(ROLE["3d"]) if m == lead else dict(ROLE[m])


def text_ink(c):
    """Text colour for the name of a series drawn in colour c (tints never carry text)."""
    return TEXT_INK.get(to_hex(c).upper(), INK)


# =====================================================================================================
# Canvas and axes
# =====================================================================================================
def figure(h_mm, w_mm=166.0):
    return plt.figure(figsize=(w_mm * MM, h_mm * MM))


def size_mm(fig):
    """(width, height) of the figure in mm."""
    return tuple(fig.get_size_inches() / MM)


def rect_mm(ax):
    """(x0, y0, w, h) of an axes in mm, from the lower left corner of the figure."""
    W, H = size_mm(ax.figure)
    b = ax.get_position(original=True)
    return b.x0 * W, b.y0 * H, b.width * W, b.height * H


KINDS = ("plot", "map", "rows", "image", "inset", "blank", "cbar")


def frame(ax, kind="plot", small=False, sides="all"):
    """Draw the closed frame and the ticks of the design system on ax (axes() calls it; for axes made otherwise, or to
    change the variant).

    kind   'plot', 'map'  1.0 pt frame, inward major and minor ticks on all four sides
           'rows'         the same, without ticks on y (interval chart with named rows)
           'image'        the same frame, ticks outward so that they do not cover the field
           'inset'        0.7 pt frame, inward major ticks only (2.5 pt)
           'cbar'         as 'inset'; used by colorbar()
    small  True: line weights and tick lengths of the inset with the tick direction of `kind` (a small image)
    sides  'all', or 'lower': ticks at the bottom and on the left only (image whose upper edge carries a ruler)"""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    ax._hl_kind = kind
    if kind == "blank":
        return ax
    small = small or kind in ("inset", "cbar")
    ax._hl_small = small
    lw, L, W, l, w = FRAME["inset" if small else "plot"]
    for sp in ax.spines.values():
        sp.set(visible=True, linewidth=lw, edgecolor=INK, zorder=Z_FRAME)
    d, both = "out" if kind == "image" else "in", sides == "all"
    ax.tick_params(axis="both", which="major", direction=d, length=L, width=W, color=INK, pad=2.0 if small else 3.0)
    if not small:
        ax.tick_params(axis="x", which="major", pad=4.0)                   # the two labels at the corner keep apart
    ax.tick_params(axis="both", which="minor", direction=d, length=l, width=w, color=INK)
    ax.tick_params(axis="both", which="both", bottom=True, left=True, top=both, right=both)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_zorder(Z_FRAME)
        if small:
            axis.set_minor_locator(NullLocator())
    if kind == "rows":
        ax.tick_params(axis="y", which="both", length=0)
        no_minor(ax, "y")
    return ax


def _axis_list(ax, axis):
    return {"x": [ax.xaxis], "y": [ax.yaxis], "both": [ax.xaxis, ax.yaxis]}[axis]


def no_minor(ax, axis="both"):
    """Switch the minor ticks of an axis off (names instead of numbers; save() also finds such axes by itself)."""
    for a in _axis_list(ax, axis):
        a.set_minor_locator(NullLocator())
        a._hl_no_minor = True


def minor(ax, axis="both", n=None):
    """Minor ticks that divide a major step into n parts (default: automatic); n=3 for steps of 30, 45 or 90 degrees."""
    for a in _axis_list(ax, axis):
        a.set_minor_locator(AutoMinorLocator(n))
        a._hl_no_minor = False


def _is_names(axis):
    """True if the major tick labels of a linear axis are names ("nose", "M1") and not numbers."""
    if axis.get_scale() != "linear":
        return False
    for t in axis.get_major_formatter().format_ticks(axis.get_majorticklocs()):
        if re.search(r"[A-Za-z]", re.sub(r"\\[A-Za-z]+", "", t)):
            return True
    return False


def finish(fig):
    """Last pass over the axes, called by save(): no minor ticks between names, all of 2..9 on logarithmic axes without
    labels, frame above the data, headers clear of outward ticks. A locator that a script set itself is kept."""
    for ax in fig.axes:
        kind = getattr(ax, "_hl_kind", "plot")
        if kind in ("blank", "cbar") or not ax.axison:
            continue
        for sp in ax.spines.values():
            sp.set_zorder(Z_FRAME)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_zorder(Z_FRAME)
            loc = axis.get_minor_locator()
            if getattr(ax, "_hl_small", False) and isinstance(loc, (AutoMinorLocator, LogLocator)):
                axis.set_minor_locator(NullLocator())                      # set_xscale() brings them back
            elif isinstance(loc, AutoMinorLocator) and _is_names(axis):
                no_minor(ax, "x" if axis is ax.xaxis else "y")
            elif axis.get_scale() == "log" and isinstance(loc, LogLocator):
                axis.set_minor_locator(LogLocator(base=10, subs=np.arange(1.0, 10.0), numticks=999))
                if isinstance(axis.get_minor_formatter(), LogFormatter):
                    axis.set_minor_formatter(NullFormatter())
        if hasattr(ax, "_hl_title"):
            _place_title(ax._hl_title[0], ax, ax._hl_title[1])


def _clear(ax):
    """Distance in points that text inside the axes keeps from the frame, so that it stands clear of the ticks."""
    k = getattr(ax, "_hl_kind", "plot")
    return 2.0 if k in ("image", "blank") else 4.0 if getattr(ax, "_hl_small", False) else 5.5


def axes(fig, x0, y0, w, h, kind=None, minor=None, bg=None, small=None, **kw):
    """Axes from a rectangle in mm, measured from the lower left corner of the figure, with the frame of frame().

    kind   'plot' (default) | 'map' panel divided into regions | 'image' colour map, outward ticks | 'rows' interval
           chart, no y ticks | 'inset' small helper plot, thinner frame, major ticks only | 'blank' axis off (schematics)
    minor  False: no minor ticks. Default: minor ticks on every numeric axis
    small  weights of the inset; default: True for axes less than 30 mm wide and 22 mm high
    bg     compatibility: bg=False marked image panels, so it selects 'image' when kind is not given."""
    if kind is None:
        kind = "image" if bg is False else "plot"
    W, H = size_mm(fig)
    ax = fig.add_axes([x0 / W, y0 / H, w / W, h / H], **kw)
    frame(ax, kind, small=(w < 30.0 and h < 22.0) if small is None else small)
    if minor is False:
        no_minor(ax)
    if kind == "blank":
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xticks([]); ax.set_yticks([]); ax.patch.set_visible(False)
    return ax


def panels(fig, ncols, nrows=1, left=13.0, right=None, top=6.5, bottom=10.5, wgap=None, hgap=17.0, widths=None,
           heights=None, sharey=False, kind="plot"):
    """Axes of the layout grid, row by row from the top left. Defaults give the templates of the design system:
    two-up 67.5 mm at x = 13, 96.5; three-up 40.5 mm at 13, 68.5, 124; sharey three-up 47.3 mm at 13, 64.3, 115.7
    (gutter 4 mm, tick labels of the first panel only). widths / heights: lists in mm; kind: one name or a list."""
    W, H = size_mm(fig)
    if wgap is None:
        wgap = 4.0 if sharey else (15.0 if ncols == 3 else 16.0)
    if right is None:
        right = (3.0 if sharey else 1.5) if ncols == 3 else 2.0
    if widths is None:
        widths = [(W - left - right - (ncols - 1) * wgap) / ncols] * ncols
    if heights is None:
        heights = [(H - top - bottom - (nrows - 1) * hgap) / nrows] * nrows
    if min(widths) <= 0 or min(heights) <= 0:
        raise ValueError("no room for the panels: check the figure height, margins and gaps")
    kinds = [kind] * (ncols * nrows) if isinstance(kind, str) else list(kind)
    out, y = [], H - top
    for i in range(nrows):
        y -= heights[i]
        x, first = left, None
        for j in range(ncols):
            kw = dict(sharey=first) if (sharey and first is not None) else {}
            ax = axes(fig, x, y, widths[j], heights[i], kind=kinds[i * ncols + j], **kw)
            if kw:
                ax.tick_params(axis="y", which="both", labelleft=False)
            first = first or ax
            out.append(ax)
            x += widths[j] + wgap
        y -= hgap
    return out


def stack(fig, x0, w, heights, gap=5.0, sharex=True, top=6.5, kind="plot"):
    """Tracks on one abscissa, from the top down: axes of the given heights (mm), `gap` mm apart; `top` is the room
    above the first one (about 13 with a pod ruler). Inner x tick labels are hidden when sharex."""
    kinds = [kind] * len(heights) if isinstance(kind, str) else list(kind)
    out, y = [], size_mm(fig)[1] - top
    for i, h in enumerate(heights):
        y -= h
        kw = dict(sharex=out[0]) if (sharex and out) else {}
        out.append(axes(fig, x0, y, w, h, kind=kinds[i], **kw))
        y -= gap
    if sharex:
        for ax in out[:-1]:
            ax.tick_params(axis="x", which="both", labelbottom=False)
    return out


def log_f_axis(ax, ticks=(2, 5, 10, 20, 40), lim=(1.7, 47.0)):
    """Frequency axis of Figs 7 and 11: logarithmic, 1.7-47 Hz, labelled ticks; set the x title yourself."""
    ax.set_xscale("log")
    ax.set_xlim(*lim)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def p_axis(ax, lim=None, ticks=None):
    """Tube-pressure axis: logarithmic with named ticks (100 Pa, 1 kPa, ...); every decade is labelled if a decade is
    at least 14 mm wide, otherwise every second one, counted down from 100 kPa. Call after the limits are known."""
    ax.set_xscale("log")
    if lim is not None:
        ax.set_xlim(*lim)
    lo, hi = np.log10(ax.get_xlim())
    if ticks is None:
        ticks = [10.0 ** k for k in range(int(np.ceil(lo - 1e-9)), int(np.floor(hi + 1e-9)) + 1)]
    wide = rect_mm(ax)[2] / (hi - lo) >= 14.0
    def lab(p):
        return f"{p / 1e3:g} kPa" if p >= 999.0 else f"{p:g} Pa"
    k = [int(round(np.log10(p))) for p in ticks]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels([lab(p) if wide or (5 - n) % 2 == 0 else "" for p, n in zip(ticks, k)])
    ax.xaxis.set_minor_formatter(NullFormatter())


# =====================================================================================================
# Panel headers, names, values
# =====================================================================================================
def _place_title(t, ax, dy):
    """dy above the frame, plus the pod ruler and the outward ticks that stand on the upper edge of an image."""
    out = 0.0
    if getattr(ax, "_hl_kind", "") == "image" and len(ax.get_xticks()):
        p = ax.xaxis.get_tick_params(which="major")
        out = p.get("length", 0.0) if p.get("top") else 0.0
    t.set_transform(transforms.offset_copy(ax.transAxes, fig=ax.figure, x=0, units="points",
                                           y=dy + max(getattr(ax, "_hl_lift", 0.0), out)))


def title(ax, letter, text="", x=0.0, y=1.0, dy=4.5, color=INK, **kw):
    """Panel header '(a)  Quantity and condition' (italic letter, sentence case, no full stop) on the left spine, dy
    points above the frame, or above the pod ruler if there is one. lint() reports a header wider than its panel."""
    s = rf"$(\mathit{{{letter}}})$" + ("  " + text if text else "")
    t = ax.text(x, y, s, ha="left", va="baseline", fontsize=FS, color=color, zorder=Z["text"], **kw)
    _place_title(t, ax, dy)
    t._hl_header = (ax, text)
    ax._hl_title = (t, dy)
    return t


def letter(fig_or_ax, x, y, letter_, text="", transform=None, **kw):
    """Panel letter at an arbitrary place (figure or axes fraction by default); for schematics."""
    tr = transform if transform is not None else (fig_or_ax.transFigure if hasattr(fig_or_ax, "transFigure")
                                                  else fig_or_ax.transAxes)
    s = rf"$(\mathit{{{letter_}}})$" + ("  " + text if text else "")
    return fig_or_ax.text(x, y, s, transform=tr, ha="left", va="bottom", fontsize=FS, **kw)


def label(ax, x, y, s, c=INK, fs=FS_S, ha="left", va="center", coords="data", dx=0.0, dy=0.0, leader=None, **kw):
    """Text at (x, y), offset by (dx, dy) points, regular weight. coords 'data' or 'axes'.
    leader=(xt, yt): a 0.4 pt rule from the text to that point (same coordinates)."""
    tr = ax.transAxes if coords == "axes" else ax.transData
    if leader is not None:
        ax.annotate("", xy=leader, xycoords=tr, xytext=(x, y),
                    textcoords=transforms.offset_copy(tr, fig=ax.figure, x=dx, y=dy, units="points"), annotation_clip=False, zorder=Z["rule"],
                    arrowprops=dict(arrowstyle="-", lw=LW_RULE, color=RULE, shrinkA=1.0, shrinkB=1.0))
    kw.setdefault("linespacing", 1.05)
    kw.setdefault("zorder", Z["text"])
    return ax.text(x, y, s, transform=transforms.offset_copy(tr, fig=ax.figure, x=dx, y=dy, units="points"), ha=ha,
                   va=va, fontsize=fs, color=c, **kw)


def value(ax, x, y, s, **kw):
    """The one emphasised value of a panel: 10 pt regular ink beside its mark (arguments as label())."""
    return label(ax, x, y, s, **{**dict(c=INK, fs=FS), **kw})


def key_value(ax, x, y, s, c=C3D, fs=FS, **kw):
    """The key number of the paper, bold. Allowed once, and only in Fig. 13 and in the graphical abstract."""
    return label(ax, x, y, s, c=c, fs=fs, fontweight="bold", **kw)


def end_label(ax, line, s, dx=3.0, dy=0.0, c=None, fs=FS_S, at="right", **kw):
    """Name of a series at the end of its Line2D: reads the last (at='left': first) point inside the x limits and the
    colour of the line. Call after the limits are final; keep 8-14 mm of margin for it. A name that would stand on the
    frame moves outside it, if the line ends within 14 pt of the frame; lint() reports the other cases."""
    x, y = np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)
    lo, hi = sorted(ax.get_xlim())
    ok = np.isfinite(x) & np.isfinite(y) & (x >= lo) & (x <= hi)
    if not ok.any():
        raise ValueError("end_label: the line has no point inside the x limits")
    i = np.where(ok)[0][np.argmax(x[ok]) if at == "right" else np.argmin(x[ok])]
    sg = 1.0 if at == "right" else -1.0
    kw = {**dict(c=c or text_ink(line.get_color()), fs=fs, dy=dy, ha="left" if at == "right" else "right", clip_on=False), **kw}
    t = label(ax, x[i], y[i], s, dx=sg * dx, **kw)
    px = ax.figure.dpi / 72
    d = sg * ((ax.bbox.x1 if at == "right" else ax.bbox.x0) - ax.transData.transform((x[i], y[i]))[0]) / px
    w = mpl.text.Text.get_window_extent(t, ax.figure.canvas.get_renderer()).width / px
    if -1.0 <= d <= 14.0 and dx < d + 2.5 and dx + w > d - _clear(ax):
        t.remove()
        t = label(ax, x[i], y[i], s, dx=sg * (d + 3.0), **kw)
    return t


def key(fig_or_ax, handles, labels, x_mm, y_mm, **kw):
    """The rare legend: one row, 9 pt, no box, lower left corner at (x_mm, y_mm) in the figure; at most four entries."""
    if len(handles) > 4:
        raise ValueError("key(): more than four entries; name the series at their curves")
    fig = getattr(fig_or_ax, "figure", None) or fig_or_ax
    W, H = size_mm(fig)
    return fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(x_mm / W, y_mm / H), ncol=len(handles),
                      fontsize=FS_S, frameon=False, handler_map=HMAP, **{**dict(borderaxespad=0.0), **kw})


def line(c, lw=LW_MODEL, ls="-", marker=None, open=False, ms=MS):
    """Legend proxy for a line, optionally with a filled or open marker."""
    mk = {} if marker is None else dict(marker=marker, ms=ms, mfc="white" if open else c, mec=c if open else "white",
                                        mew=0.9 if open else 0.5)
    return Line2D([], [], color=c, lw=lw, ls=ls, **mk)


def mtext(v, fmt="{:.2f}"):
    """Number as text with a true minus sign."""
    return fmt.format(v).replace("-", "\u2212")


# =====================================================================================================
# Marks
# =====================================================================================================
def dots(ax, x, y, c, ms=None, marker="o", open=False, zorder=7, clip_on=False, **kw):
    """Flat markers at computed points. Disc = 3D and shell, marker='s' = ROM; filled = computed, open = variant,
    extrapolated or not converged. Default size 4.5 pt (disc), 4.0 pt (square); MS_KEY for one emphasised point,
    MS_DENSE for more than 12 points on a curve."""
    if ms is None:
        ms = MS_SQ if marker == "s" else MS
    sty = dict(mfc="white", mec=c, mew=0.9) if open else dict(mfc=c, mec="white", mew=0.5)
    return ax.plot(np.atleast_1d(x), np.atleast_1d(y), ls="none", marker=marker, ms=ms, zorder=zorder,
                   clip_on=clip_on, **{**sty, **kw})[0]


def bar(ax, x, h, w, c, bottom=0.0, zorder=3, **kw):
    """Flat vertical bar from `bottom` to `bottom + h`, centred at x."""
    return ax.bar(x, h, w, bottom=bottom, color=c, lw=0, zorder=zorder, **kw)


def barh(ax, y, x0, x1, h, c, zorder=3, **kw):
    """Flat horizontal bar from x0 to x1, centred at y, height h in data units."""
    x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
    return ax.barh(y, x1 - x0, h, left=x0, color=c, lw=0, zorder=zorder, **kw)


def interval(ax, y, x0, x1, c, h_mm=2.2, outline=False, zorder=3):
    """Horizontal interval bar of fixed height in mm (Fig. 13b); outline=True: white face, 0.8 pt edge (extrapolated).
    Call after the y limits are final."""
    lo, hi = ax.get_ylim()
    h = h_mm * abs(hi - lo) / rect_mm(ax)[3]
    r = Rectangle((x0, y - h / 2), x1 - x0, h, fc="white" if outline else c, ec=c if outline else "none",
                  lw=LW_FAM if outline else 0, zorder=zorder)
    ax.add_patch(r)
    return r


def vrange(ax, x, lo, hi, c, lw=0.6, zorder=5):
    """Range of repeated evaluations: a vertical stroke without caps."""
    return ax.vlines(x, lo, hi, colors=c, lw=lw, zorder=zorder)


# =====================================================================================================
# Regions, rules, ranges
# =====================================================================================================
def band(ax, lo, hi, text=None, axis="x", ha="center", zorder=-5):
    """Context band: flat grey span of a named range of an axis, 8 pt name at the top inside (axis='y': at the left)."""
    span = ax.axvspan if axis == "x" else ax.axhspan
    p = span(lo, hi, facecolor=F_CONTEXT, edgecolor="none", lw=0, zorder=zorder)
    if text and axis == "x":
        a, b = ax.transData.transform([(lo, 1), (hi, 1)])[:, 0]           # centre on the page, also on a log axis
        mid = ax.transData.inverted().transform((0.5 * (a + b), 0))[0]
        e0, e1 = ax.bbox.x0, ax.bbox.x1                                    # clear of the ticks where the band meets the frame
        x, dx = {"center": (mid, 0), "left": (lo, _clear(ax) if min(abs(a - e0), abs(a - e1)) < 2 else 2),
                 "right": (hi, -_clear(ax) if min(abs(b - e0), abs(b - e1)) < 2 else -2)}[ha]
        ax.text(x, 1.0, text, fontsize=FS_N, color=TXT2, ha=ha, va="top", linespacing=1.05, zorder=Z["text"],
                transform=transforms.offset_copy(ax.get_xaxis_transform(), fig=ax.figure, x=dx, y=-_clear(ax), units="points"))
    elif text:
        ax.text(0.0, 0.5 * (lo + hi), text, fontsize=FS_N, color=TXT2, ha="left", va="center", zorder=Z["text"],
                transform=transforms.offset_copy(ax.get_yaxis_transform(), fig=ax.figure, x=_clear(ax), y=0, units="points"))
    return p


def _level(field, level):
    f = np.asarray(field)
    return (f.astype(float), 0.5, True) if f.dtype == bool else (f.astype(float), 0.0 if level is None else level, False)


def stable_fill(ax, X, Y, field, level=None, zorder=0):
    """Stable tint. field: boolean array (True = stable) or a continuous growth rate, tinted where it is below
    `level` (default 0), which gives a smooth edge."""
    f, lev, isbool = _level(field, level)
    f = np.where(np.isfinite(f), f, 0.0 if isbool else np.inf)
    f = f if isbool else np.where(np.isinf(f), lev + 1e3 * max(1.0, abs(lev)), f)
    lv = [lev, 1.5] if isbool else [min(f.min(), lev) - 1.0, lev]
    return ax.contourf(X, Y, f, levels=lv, colors=[F_STABLE], zorder=zorder, antialiased=True)


def boundary(ax, X, Y, field, level=None, **role):
    """Boundary of a region: boolean mask or, better, the continuous field, at `level`; style from **ROLE[...]."""
    f, lev, _ = _level(field, level)
    r = {**ROLE["3d"], **role}
    cs = ax.contour(X, Y, f, levels=[lev], colors=[r["color"]], linewidths=r.get("lw", LW_MODEL),
                    linestyles=[r.get("ls", "-")], zorder=r.get("zorder", 5))
    cs.set_capstyle(r.get("dash_capstyle", "butt"))
    return cs


def state(ax, x, y, word, **kw):
    """The word 'stable' or 'unstable' in a region, 9 pt ink, at data coordinates."""
    return label(ax, x, y, word, **{**dict(ha="center"), **kw})


def ref_line(ax, y=None, x=None, text=None, side="right", **kw):
    """Reference rule, 0.4 pt, with an 8 pt name at its end: y rule: side 'right' or 'left', name above the rule;
    x rule: side 'right' or 'left' of the rule, name at the top inside."""
    sty = {**dict(color=RULE, lw=LW_RULE, ls="-", zorder=Z["rule"]), **kw}
    if (x is None) == (y is None):
        raise ValueError("ref_line: give x or y")
    if y is not None:
        ln = ax.axhline(y, **sty)
        pos, tr, off = (1.0 if side == "right" else 0.0, y), ax.get_yaxis_transform(), (_clear(ax) * (-1 if side == "right" else 1), 1.5)
        al = dict(ha=side, va="bottom")
    else:
        ln = ax.axvline(x, **sty)
        pos, tr, off = (x, 1.0), ax.get_xaxis_transform(), (2 if side == "right" else -2, -_clear(ax))
        al = dict(ha="left" if side == "right" else "right", va="top")
    if text:
        ax.text(*pos, text, fontsize=FS_N, color=TXT2, zorder=Z["text"], linespacing=1.05,
                transform=transforms.offset_copy(tr, fig=ax.figure, x=off[0], y=off[1], units="points"), **al)
    return ln


def zero_line(ax, axis="y", baseline=False):
    """Rule at zero; baseline=True gives the 0.5 pt ink baseline of bars."""
    sty = dict(color=INK, lw=LW_AXIS, zorder=4) if baseline else {}
    return ref_line(ax, y=0.0, **sty) if axis == "y" else ref_line(ax, x=0.0, **sty)


def halfplanes(ax, upper, lower, x=0.99, y=0.0, ha="right", pad=2.0):
    """Names of the two half-planes above and below the rule at y, 8 pt; x in axes fraction. Within 5% of the frame the
    names stand at one fixed distance from it, clear of the ticks."""
    out, dx = [], 0.0
    if ha == "right" and 0.95 <= x <= 1.0:
        x, dx = 1.0, -_clear(ax)
    elif ha == "left" and 0.0 <= x <= 0.05:
        x, dx = 0.0, _clear(ax)
    for s, sg, va in ((upper, 1, "bottom"), (lower, -1, "top")):
        out.append(ax.text(x, y, s, fontsize=FS_N, color=TXT2, ha=ha, va=va, zorder=Z["text"], transform=
                           transforms.offset_copy(ax.get_yaxis_transform(), fig=ax.figure, x=dx, y=sg * pad,
                                                  units="points")))
    return out


def range_bar(ax, y, x0, x1, text=None, arrow=False, c=INK, fs=FS_S):
    """Range at height y (data): 0.6 pt line with 2 pt end ticks and its value above; arrow=True: the right end leaves
    the axis and carries an arrowhead."""
    ax.plot([x0, x1], [y, y], color=c, lw=0.6, zorder=Z["mark"], clip_on=False)
    ends = [x0] if arrow else [x0, x1]
    ax.plot(ends, [y] * len(ends), ls="none", marker="|", ms=4.0, mec=c, mew=0.6, zorder=Z["mark"], clip_on=False)
    if arrow:
        ax.add_patch(_head((x0, y), (x1, y), c, ax.transData, 0.6))
    if text:
        return label(ax, 0.5 * (x0 + x1), y, text, fs=fs, ha="center", va="bottom", dy=2.5)


# =====================================================================================================
# Pod coordinate
# =====================================================================================================
def rpod(x):
    """Radius of the pod at x (m)."""
    x = np.asarray(x, float)
    r = np.where(x < LN, RP * np.sqrt(np.clip(1 - ((LN - x) / LN) ** 2, 0, 1)),
                 np.where(x > LP - LT, RP * np.sqrt(np.clip(1 - ((x - (LP - LT)) / LT) ** 2, 0, 1)), RP))
    return np.where((x < 0) | (x > LP), 0.0, r)


def pod_outline(n=80):
    """(x, r) of the pod outline with points dense at the two tips."""
    t = np.linspace(0, np.pi / 2, n)
    x = np.r_[LN * (1 - np.cos(t)), LP - LT + LT * np.sin(t)]
    return x, rpod(x)


def pod_rules(ax):
    """The three region limits (2.5, 6, 17 m) as 0.4 pt rules through a panel."""
    return [ax.axvline(x1, color=RULE, lw=LW_RULE, zorder=Z["rule"]) for _, _, x1 in REGIONS[:-1]]


def pod_ruler(ax, h_mm=4.0, gap_mm=1.5, rules=True, names=True):
    """Silhouette of the pod above a panel whose abscissa is the pod coordinate, with ticks at 2.5, 6 and 17 m, the
    names of the four regions inside it, and the limits as rules through the panel (lower panels of a stack:
    pod_rules()). Lifts the header of the panel, whether title() is called before or after. Returns the height used
    in points. Sets the x limits to POD_X."""
    ax.set_xlim(*POD_X)
    hp, gp = h_mm / 25.4 * 72, gap_mm / 25.4 * 72
    tr = ax.get_xaxis_transform()
    k = 1.0 / rect_mm(ax)[3]                                              # 1 mm in axes fraction
    ym = 1 + (gap_mm + h_mm / 2) * k
    x, r = pod_outline()
    ax.add_patch(Polygon(np.r_[np.c_[x, ym + 0.5 * h_mm * k * r / RP], np.c_[x, ym - 0.5 * h_mm * k * r / RP][::-1]],
                         closed=True, fc=F_BODY, ec=INK, lw=LW_RULE, transform=tr, clip_on=False, zorder=6))
    for _, _, x1 in REGIONS[:-1]:
        ax.plot([x1, x1], [1, 1 + (gap_mm + h_mm) * k], transform=tr, color=RULE, lw=LW_RULE, clip_on=False, zorder=7)
    if names:
        for nm, a, b in REGIONS:
            shift = {"nose": 0.12, "tail": -0.12}.get(nm, 0.0) * (b - a)
            ax.text(0.5 * (a + b) + shift, ym, nm, transform=tr, fontsize=FS_N, color=TXT2, ha="center",
                    va="center_baseline", zorder=Z["text"])
    if rules:
        pod_rules(ax)
    if getattr(ax, "_hl_kind", "") == "image":                             # the ruler is the scale of the upper edge
        ax.tick_params(axis="x", which="both", top=False)
    ax._hl_lift = hp + gp
    if hasattr(ax, "_hl_title"):
        _place_title(ax._hl_title[0], ax, ax._hl_title[1])
    return hp + gp


# =====================================================================================================
# Fields
# =====================================================================================================
def div_norm(vmax):
    """Linear scale symmetric about zero, for DIV."""
    return Normalize(vmin=-vmax, vmax=vmax)


def asinh_norm(linear_width=0.25, vmax=15.0):
    """Scale of the heave sensitivity in Figs 9 and 10: linear within +-linear_width, logarithmic beyond."""
    return AsinhNorm(linear_width=linear_width, vmin=-vmax, vmax=vmax)


def colorbar(fig, mappable, ax_or_rect_mm, label, ticks=None, ticklabels=None, extend="neither", w=2.5, gap=2.0, **kw):
    """Colour bar `gap` mm to the right of the panel(s) it serves (an axes, a list of axes, or a rectangle
    (x0, y0, w, h) in mm for the bar itself) and as tall as they are; title along the bar."""
    if isinstance(ax_or_rect_mm, (list, tuple)) and np.isscalar(ax_or_rect_mm[0]):
        r = ax_or_rect_mm
    else:
        axs = np.atleast_1d(np.asarray(ax_or_rect_mm, dtype=object)).ravel()
        b = np.array([rect_mm(a) for a in axs])
        y0, y1 = b[:, 1].min(), (b[:, 1] + b[:, 3]).max()
        r = ((b[:, 0] + b[:, 2]).max() + gap, y0, w, y1 - y0)
    cax = axes(fig, *r, kind="cbar")
    cb = fig.colorbar(mappable, cax=cax, extend=extend, **kw)
    if ticks is not None:
        cb.set_ticks(ticks, labels=ticklabels or [f"{t:g}".replace("-", "\u2212") for t in ticks])
    cb.ax.yaxis.set_minor_locator(NullLocator())
    lw, L, W = FRAME["inset"][:3]
    cb.outline.set(linewidth=lw, edgecolor=INK, zorder=Z_FRAME)
    cb.ax.tick_params(axis="both", which="both", left=False, top=False)      # ticks on the side of the labels only
    cb.ax.tick_params(length=L, width=W, pad=2.0, labelsize=FS, direction="in")
    cb.set_label(label, fontsize=FS, labelpad=2)
    return cb


def sonic(ax, X, Y, M):
    """The sonic line M = 1: ink 0.7 pt on a white 1.6 pt casing. X, Y, M as for contour(), or X = Triangulation,
    Y = None."""
    out = []
    for c, lw, z in (("white", 1.6, 5.0), (INK, 0.7, 5.1)):
        kw = dict(levels=[1.0], colors=[c], linewidths=lw, zorder=z)
        out.append(ax.tricontour(X, M, **kw) if Y is None else ax.contour(X, Y, M, **kw))
    return out[1]


# =====================================================================================================
# Schematics
# =====================================================================================================
def _to_pt(ax, *pts):
    """Data points -> points (1/72 in) on the page; the limits and the aspect must be final."""
    ax.apply_aspect()
    return ax.transData.transform(np.asarray(pts, float)) / ax.figure.dpi * 72


def _pt_tr(ax):
    return transforms.Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans


def _head(p0, p1, c, tr, lw, style="-|>", ls="-", zorder=7):
    return FancyArrowPatch(p0, p1, arrowstyle=f"{style},head_length=3,head_width=0.8", mutation_scale=1.0, lw=lw,
                           fc=c, ec=c, ls=ls, shrinkA=0, shrinkB=0, joinstyle="miter", capstyle="butt", transform=tr,
                           clip_on=False, zorder=zorder)


def body(ax, xy, fc=F_BODY, lw=LW_BODY, zorder=3, **kw):
    """Filled outline (pod by default) with an ink edge; xy (n, 2) in data coordinates."""
    p = Polygon(xy, closed=True, fc=fc, ec=INK, lw=lw, zorder=zorder, **kw)
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, lw=0.6, c=INK, dashed=False, both=False, coords="data", zorder=7):
    """The one arrow style: 0.6 pt shaft, filled head 3 pt long and 1.6 pt wide."""
    a = _head(p0, p1, c, ax.transAxes if coords == "axes" else ax.transData, lw, "<|-|>" if both else "-|>",
              DASH if dashed else "-", zorder)
    ax.add_patch(a)
    return a


def callout(ax, xy, xytext, s, fs=FS, ha="center", va="center", c=INK, **kw):
    """Name of a part: 0.4 pt leader from the text to a 1 pt dot on the object at xy (data coordinates)."""
    ax.plot(*xy, marker="o", ms=1.6, mfc=INK, mec="none", ls="none", zorder=Z["text"], clip_on=False)
    kw.setdefault("linespacing", 1.05)
    return ax.annotate(s, xy=xy, xytext=xytext, ha=ha, va=va, fontsize=fs, color=c, zorder=Z["text"],
                       annotation_clip=False, arrowprops=dict(arrowstyle="-", lw=LW_RULE, color=RULE, shrinkA=1.0,
                                                              shrinkB=0.0), **kw)


def dim(ax, p0, p1, s, fs=FS_N, dx=0.0, dy=2.0, ha="center", va="bottom", c=INK):
    """Dimension line between two points with its value (pass the text computed from the script constants); the text
    stands at the middle, offset by (dx, dy) points."""
    ax.add_patch(_head(p0, p1, c, ax.transData, LW_RULE, "<|-|>"))
    m = 0.5 * (np.asarray(p0, float) + np.asarray(p1, float))
    return label(ax, m[0], m[1], s, c=c, fs=fs, ha=ha, va=va, dx=dx, dy=dy)


def scalebar(ax, length, s=None, x=0.02, y=0.06, unit="m", fs=FS_N):
    """Scale bar of `length` data units, left end at (x, y) in axes fraction, its text above."""
    x0, y0 = ax.transData.inverted().transform(ax.transAxes.transform((x, y)))
    ax.plot([x0, x0 + length], [y0, y0], color=INK, lw=LW_MODEL, zorder=Z["text"], clip_on=False)
    return label(ax, x0 + 0.5 * length, y0, s or f"{length:g} {unit}", fs=fs, ha="center", va="bottom", dy=1.5)


def node(ax, x, y, w, h, number, name, lines=(), c=INK, pad=3.0):
    """Node of the framework chart, lower left corner (x, y), data coordinates: white box with square corners, 0.5 pt
    outline, 2 pt rule in the model colour on the left edge, 'number  name' in 10 pt, up to two 8 pt method lines."""
    lines = [lines] if isinstance(lines, str) else list(lines)
    if len(lines) > 2:
        raise ValueError("node(): at most two method lines")
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=INK, lw=LW_AXIS, zorder=3))
    ax.plot([x, x], [y, y + h], color=c, lw=2.0, solid_capstyle="butt", zorder=3.5, gid="hl_node")
    head = f"{number}  {name}" if number not in (None, "") else name
    out = [label(ax, x, y + h, head, fs=FS, va="top", dx=pad + 1, dy=-pad)]
    for i, s in enumerate(lines):
        out.append(label(ax, x, y + h, s, c=TXT2, fs=FS_N, va="top", dx=pad + 1, dy=-pad - 12.5 - 9.6 * i))
    return out


def _local(ax, p0, p1):
    q = _to_pt(ax, p0, p1)
    d = q[1] - q[0]
    L = np.hypot(*d)
    e = d / L
    return (lambda s, n: q[0] + np.outer(np.atleast_1d(s), e) + np.outer(np.atleast_1d(n), [-e[1], e[0]])), L


def spring(ax, p0, p1, c=INK, lw=0.6, amp=3.0, coils=4, body_pt=16.0, zorder=4):
    """Zigzag spring between two data points; the zigzag has one size (body_pt x 2 amp points) in every figure.
    Limits and aspect must be final."""
    f, L = _local(ax, p0, p1)
    b = min(body_pt, 0.8 * L)
    a = 0.5 * (L - b)
    s = np.r_[0, a, a + b * (np.arange(2 * coils) + 0.5) / (2 * coils), a + b, L]
    n = np.r_[0, 0, amp * (-1.0) ** np.arange(2 * coils), 0, 0]
    P = np.vstack([f(si, ni) for si, ni in zip(s, n)])
    return ax.plot(P[:, 0], P[:, 1], color=c, lw=lw, transform=_pt_tr(ax), zorder=zorder, clip_on=False,
                   solid_joinstyle="miter", scalex=False, scaley=False)[0]


def dashpot(ax, p0, p1, c=INK, lw=0.6, half=3.2, cup=8.0, zorder=4):
    """Dashpot between two data points, cylinder 8 x 6.4 pt open towards p1, one size in every figure."""
    f, L = _local(ax, p0, p1)
    k = min(cup, 0.6 * L)
    a = 0.5 * (L - k)
    out = []
    for s, n in (([0, a], [0, 0]), ([a + k, a, a, a + k], [half, half, -half, -half]),
                 ([a + 0.55 * k, a + 0.55 * k], [0.72 * half, -0.72 * half]), ([a + 0.55 * k, L], [0, 0])):
        P = np.vstack([f(si, ni) for si, ni in zip(s, n)])
        out += ax.plot(P[:, 0], P[:, 1], color=c, lw=lw, transform=_pt_tr(ax), zorder=zorder, clip_on=False,
                       solid_joinstyle="miter", scalex=False, scaley=False)
    return out


# =====================================================================================================
# Compatibility: flat equivalents for scripts that have not been redrawn yet
# =====================================================================================================
def background(ax):
    """Compatibility: draws nothing."""


def finish_axes(*axs):
    """Compatibility: draws nothing."""


def note(ax, x, y, s, color=INK, ha="left", va="center", fs=FS_S, bold=False, coords="axes", **kw):
    """Compatibility: in-panel text, never bold; use label() or value()."""
    return label(ax, x, y, s, c=text_ink(color) if to_hex(color).upper() in TEXT_INK else color, fs=fs, ha=ha, va=va,
                 coords=coords, **kw)


def shade(c, f):
    """Compatibility: f < 0 darkens towards black, f > 0 lightens towards white."""
    r = np.array(to_rgb(c))
    return tuple(r * (1 + f)) if f < 0 else tuple(r + (1 - r) * f)


def _face(c):
    """Marker keywords of a disc; a white one gets an ink edge."""
    return dict(mfc="white", mec=INK, mew=0.9) if to_hex(c) == "#ffffff" else dict(mfc=c, mec="white", mew=0.5)


def sphere(ax, x, y, c, ms=MS, zorder=7, marker="o", clip_on=True, mew=None):
    """Compatibility: a plain flat marker; use dots()."""
    return dots(ax, x, y, c, ms=min(ms, MS_KEY), marker=marker, zorder=zorder, clip_on=clip_on, **_face(c))


class Sphere:
    """Compatibility: legend proxy for a flat marker, optionally with a line through it; use line(..., marker='o')."""

    def __init__(self, c, ms=MS, line=None, lw=LW_LEAD, ls="-", marker="o"):
        self.c, self.ms, self.line, self.lw, self.ls, self.marker = c, min(ms, MS_KEY), line, lw, ls, marker


class SphereHandler(HandlerBase):
    def create_artists(self, legend, orig, xd, yd, w, h, fontsize, trans):
        y0, arts = yd + 0.5 * h, []
        if orig.line:
            arts.append(Line2D([xd, xd + w], [y0, y0], color=orig.line, lw=orig.lw, ls=orig.ls, transform=trans))
        arts.append(Line2D([xd + 0.5 * w], [y0], ls="none", marker=orig.marker, ms=orig.ms, transform=trans,
                           **_face(orig.c)))
        return arts


HMAP = {Sphere: SphereHandler()}


def legend_top(fig, handles, labels, y_mm, x=0.5, ncol=None, **kw):
    """Compatibility: legend above the panels; use end_label() or key()."""
    return fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(x, y_mm / size_mm(fig)[1]),
                      ncol=ncol or len(handles), handler_map=HMAP, **kw)


def gbar(ax, x, h, w, c, bottom=0.0, label=None, fmt="{:.2f}", fs=FS_S, rot=0, lab_c=None, zorder=3, pad=2.0, ec=None):
    """Compatibility: flat bar with its value label (label=False: none); use bar()."""
    rect = bar(ax, x, h, w, c, bottom=bottom, zorder=zorder)[0]
    if label is not False:
        v = h if label is None else label
        s = v if isinstance(v, str) else mtext(v, fmt)
        off = transforms.offset_copy(ax.transData, fig=ax.figure, x=0, y=pad if h >= 0 else -pad, units="points")
        ax.text(x, bottom + h, s, transform=off, ha="center", va="bottom" if h >= 0 else "top", fontsize=fs,
                rotation=rot, color=lab_c or INK, zorder=zorder + 1)
    return rect


def gpatch(c):
    """Compatibility: legend proxy for a flat bar."""
    return Rectangle((0, 0), 1, 1, fc=c, ec="none", lw=0)


def band_v(ax, x0, x1, c=None, **kw):
    """Compatibility: context band (the colour argument is ignored); use band()."""
    return ax.axvspan(x0, x1, **{**dict(facecolor=F_CONTEXT, edgecolor="none", lw=0, zorder=-5), **kw})


def hatch_v(ax, x0, x1, ec=None, **kw):
    """Compatibility: the same flat context band, no hatch; use band()."""
    return band_v(ax, x0, x1, **kw)


# =====================================================================================================
# Lint and save
# =====================================================================================================
PALETTE = {c.upper() for c in (
    [INK, TXT2, RULE, C3D, CROM, T_ROM, CSH, CSH2, CLIT, F_STABLE, F_CONTEXT, F_BODY, F_DARK, C_CELL, "#FFFFFF"]
    + list(CMESH.values()) + list(PSEQ.values()) + list(POD3) + list(TUBE3))}


def _drawn_texts(fig):
    """Visible, non-empty texts that are really drawn (tick labels only inside the limits), with their boxes in px."""
    rend = fig.canvas.get_renderer()
    skip, keep = set(), set()
    for ax in fig.axes:
        off = not ax.axison or not ax.get_visible()
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.majorTicks + axis.minorTicks:
                skip |= {id(tk.label1), id(tk.label2)}
            if off:
                skip |= {id(axis.label), id(axis.offsetText)}
            else:
                for tk in axis._update_ticks():
                    keep |= {id(t) for t in (tk.label1, tk.label2) if t.get_visible()}
    out, seen = [], set()
    for t in fig.findobj(mpl.text.Text):
        if id(t) in seen or not t.get_visible() or not t.get_text().strip() or (id(t) in skip and id(t) not in keep):
            continue
        seen.add(id(t))
        # an Annotation box includes its arrow: take the text alone
        out.append((t, mpl.text.Text.get_window_extent(t, rend)))
    return out


def _bad(c):
    """Hex of a colour that is drawn but not in the palette, else None."""
    try:
        rgba = to_rgba(c)
    except (ValueError, TypeError):
        return None
    h = to_hex(rgba[:3]).upper()
    return None if rgba[3] == 0 or h in PALETTE else h


def _lint_frames(fig, tx):
    """(errors, warnings) about the frames: open, thin or outward-ticked data axes, minor ticks, text on the frame."""
    err, warn, px = [], [], fig.dpi / 72
    for i, ax in enumerate(fig.axes):
        kind = getattr(ax, "_hl_kind", "plot")
        vis = [s for s in ("left", "bottom", "top", "right") if s in ax.spines and ax.spines[s].get_visible()]
        if kind in ("blank", "cbar") or hasattr(ax, "_colorbar") or not ax.axison or not ax.get_visible() or not vis:
            continue
        who = "panel " + (re.sub(r"[^a-z]", "", ax._hl_title[0].get_text().split("  ")[0].replace("mathit", ""))
                          if hasattr(ax, "_hl_title") else f"axes {i + 1}")
        if len(vis) < 4:
            err.append(f"{who}: open frame, only {', '.join(vis)}")
        lws = {round(ax.spines[s].get_linewidth(), 2) for s in vis}
        if not lws <= {FRAME["plot"][0], FRAME["inset"][0]}:
            warn.append(f"{who}: frame {sorted(lws)} pt instead of {FRAME['plot'][0]} (inset {FRAME['inset'][0]})")
        small = lws == {FRAME["inset"][0]}
        ticks = {}
        for nm, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            lo, hi = sorted(axis.get_view_interval())
            maj = [v for v in axis.get_majorticklocs() if lo <= v <= hi]
            mnr = [v for v in axis.get_minorticklocs() if lo <= v <= hi]
            if not maj or not axis.majorTicks or axis.majorTicks[0].tick1line.get_markersize() == 0:
                continue
            tk = axis.majorTicks[0]
            if kind != "image":
                if tk.get_tickdir() != "in":
                    err.append(f"{who}: {nm} ticks point {tk.get_tickdir()}, not in")
                if not (tk.tick1line.get_visible() and tk.tick2line.get_visible()):
                    err.append(f"{who}: {nm} ticks on one side only")
            names = _is_names(axis)
            if not small and not mnr and not names and not getattr(axis, "_hl_no_minor", False):
                warn.append(f"{who}: numeric {nm} axis without minor ticks")
            if mnr and names:
                warn.append(f"{who}: minor ticks between the names of the {nm} axis")
            if axis.get_scale() == "linear" and isinstance(axis.get_minor_locator(), AutoMinorLocator) and len(maj) > 2 \
                    and np.ptp(np.diff(maj)) > 1e-6 * np.ptp(maj):
                warn.append(f"{who}: uneven major ticks on {nm}; set the minor ticks by hand")
            if tk.get_tickdir() == "in":
                T = lambda v: ax.transData.transform([(q, ax.get_ylim()[0]) if nm == "x" else (ax.get_xlim()[0], q)
                                                      for q in v])[:, 0 if nm == "x" else 1]
                ticks[nm] = [(p, tk.tick1line.get_markersize()) for p in T(maj)]
                if mnr:
                    ticks[nm] += [(p, axis.minorTicks[0].tick1line.get_markersize()) for p in T(mnr)]
        B = ax.bbox
        for t, b in tx:
            s = t.get_text().replace("\n", " / ")
            for nm, a0, a1, c0, c1, e0, e1 in (("x", b.x0, b.x1, b.y0, b.y1, (B.x0, B.x1), (B.y0, B.y1)),
                                               ("y", b.y0, b.y1, b.x0, b.x1, (B.y0, B.y1), (B.x0, B.x1))):
                if min(a1, e0[1]) - max(a0, e0[0]) < px:                    # nm: direction along the side of the frame
                    continue
                for e, sg in ((e1[0], 1), (e1[1], -1)):
                    if c0 < e - 1.2 * px and c1 > e + 1.2 * px:
                        warn.append(f"{who}: text on the frame: {s!r}")
                    elif sg * ((c0 if sg > 0 else c1) - e) > -1.2 * px:
                        gap = sg * ((c0 if sg > 0 else c1) - e) / px + (1.2 if nm == "x" else 0.3)
                        if any(a0 < p < a1 and gap < L for p, L in ticks.get(nm, ())):
                            warn.append(f"{who}: text on the ticks: {s!r}")
    return err, warn


def lint(fig, name=""):
    """Check a figure against the design system; returns (errors, warnings), two lists of text.

    Errors: text below 8 pt; bold text (one is allowed in BOLD_OK); line, marker, patch or contour colour outside the
    palette (images and colour-mapped collections exempt); legend with more than four entries; width other than 166 mm
    (127 mm for the graphical abstract); panel header wider than its panel; data axes without
    the closed frame or without inward ticks on both sides (images: closed frame only).
    Warnings: frame of another weight; numeric axis without minor ticks; text on the frame or on a tick; text that leaves the canvas or overlaps other text; lines thinner than 0.4 or heavier than 1.4 pt;
    header not in sentence case; type sizes other than 10, 9 and 8 pt. Text over a curve is not detected: look."""
    fig.canvas.draw()
    err, warn = [], []
    want = 127.0 if name.startswith("graphical_abstract") else 166.0
    W = size_mm(fig)[0]
    if abs(W - want) > 0.2:
        err.append(f"width {W:.1f} mm instead of {want:.0f} mm")
    # text
    tx, px = _drawn_texts(fig), fig.dpi / 72
    bold, odd = [], set()
    x1, y1 = fig.bbox.width, fig.bbox.height
    for t, b in tx:
        s, fs = t.get_text().replace("\n", " / "), t.get_fontsize()
        if fs < FS_N - 0.01:
            err.append(f"text below 8 pt ({fs:g}): {s!r}")
        elif min(abs(fs - f) for f in (FS, FS_S, FS_N)) > 0.01:
            odd.add(f"{fs:g}")
        w = t.get_fontweight()
        if w in ("bold", "heavy", "black", "semibold") or (not isinstance(w, str) and w >= 600):
            bold.append(s)
        if b.x0 < -0.5 * px or b.y0 < -0.5 * px or b.x1 > x1 + 0.5 * px or b.y1 > y1 + 0.5 * px:
            warn.append(f"text leaves the canvas: {s!r}")
        hd = getattr(t, "_hl_header", None)
        if hd:
            if b.width > hd[0].bbox.width + px:
                err.append(f"header wider than its panel ({b.width / hd[0].bbox.width:.2f} x): {s!r}")
            if hd[1][:1].isalpha() and hd[1][:1].islower() or hd[1].endswith("."):
                warn.append(f"header not in sentence case, or with a full stop: {s!r}")
    if odd:
        warn.append("type sizes other than 10, 9, 8 pt: " + ", ".join(sorted(odd)))
    if len(bold) > (1 if name in BOLD_OK else 0):
        err += [f"bold text: {s!r}" for s in bold]
    e = 0.6 * px
    for i, (t, a) in enumerate(tx):
        for u, b in tx[i + 1:]:
            if min(a.x1, b.x1) - max(a.x0, b.x0) > e and min(a.y1, b.y1) - max(a.y0, b.y0) > 2.5 * e:
                warn.append(f"texts overlap: {t.get_text()!r} and {u.get_text()!r}")
    for tot, new in zip((err, warn), _lint_frames(fig, tx)):
        tot += new
    # colours and weights
    cols, thin, heavy = {}, set(), set()

    def use(c, what):
        h = _bad(c)
        if h:
            cols.setdefault(h, set()).add(what)

    def weight(lw):
        (thin if 0 < lw < LW_RULE - 1e-6 else heavy if lw > LW_LEAD + 1e-6 else set()).add(round(float(lw), 2))

    leg = [g for ax in fig.axes for g in [ax.get_legend()] if g] + list(fig.legends)
    for a in fig.findobj(Line2D):
        if not a.get_visible() or a.get_alpha() == 0:
            continue
        if a.get_linestyle() not in ("None", "none", "", " ") and a.get_linewidth() > 0:
            use(a.get_color(), "line")
            if a.get_gid() != "hl_node":                                 # the 2 pt rule of node()
                weight(a.get_linewidth())
        if a.get_marker() not in (None, "None", "none", "", " "):
            use(a.get_markerfacecolor(), "marker")
            if a.get_markeredgewidth() > 0:
                use(a.get_markeredgecolor(), "marker")
    for a in fig.findobj(Patch):
        if a.get_visible():
            if a.get_fill():
                use(a.get_facecolor(), "patch")
            if a.get_linewidth() > 0 and a.get_edgecolor()[3] > 0:
                use(a.get_edgecolor(), "patch edge")
                weight(a.get_linewidth())
    for a in fig.findobj(Collection):
        if not a.get_visible() or a.get_array() is not None and not hasattr(a, "levels") or isinstance(a, QuadMesh):
            continue
        if getattr(a, "colors", 1) is None:                                # contour set drawn with a colour map
            continue
        for c in np.unique(np.round(np.atleast_2d(a.get_facecolor()), 4), axis=0):
            use(c, "collection")
        for c in np.unique(np.round(np.atleast_2d(a.get_edgecolor()), 4), axis=0) if len(a.get_edgecolor()) else ():
            use(c, "collection edge")
    if cols:
        k = sorted(cols)
        err.append(f"{len(k)} colour(s) outside the palette: "
                   + ", ".join(f"{h} ({'/'.join(sorted(cols[h]))})" for h in k[:12]) + (" ..." if len(k) > 12 else ""))
    if thin:
        warn.append("lines thinner than 0.4 pt: " + ", ".join(map(str, sorted(thin))))
    if heavy:
        warn.append("lines heavier than 1.4 pt: " + ", ".join(map(str, sorted(heavy))))
    err += [f"legend with {len(g.get_texts())} entries (at most 4)" for g in leg if len(g.get_texts()) > 4]
    return list(dict.fromkeys(err)), list(dict.fromkeys(warn))


def _round_dots(fig):
    """Round caps for every line drawn with DOT (with butt caps its 0.1 pt dashes would be invisible)."""
    def is_dot(p):
        return p[1] is not None and len(p[1]) == 2 and np.allclose(p[1], DOT[1])
    for a in fig.findobj(Line2D):
        if is_dot(a._unscaled_dash_pattern):
            a.set_dash_capstyle("round")
    for a in fig.findobj(Collection):
        if a._us_linestyles and all(is_dot(p) for p in a._us_linestyles):
            a.set_capstyle("round")


def save(fig, name, png=True, dpi=200, tif_dpi=None, strict=None):
    """Lint, write <name>.pdf and <name>.png (200 dpi) into OUT, and the report and the greyscale and deuteranopia
    copies into CHECK; closes the figure and returns the path of the PDF.

    strict  True: lint errors raise after the files are written, so that the picture can be looked at. Every redrawn
            figure should pass it. Default: the environment variable HL_STRICT, else errors are only printed.
    tif_dpi also write an LZW-compressed TIFF at this resolution (graphical abstract)."""
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CHECK, exist_ok=True)
    if strict is None:
        strict = os.environ.get("HL_STRICT", "") not in ("", "0")
    _round_dots(fig)
    finish(fig)
    err, warn = lint(fig, name)
    fn = os.path.join(OUT, name + ".pdf")
    fig.savefig(fn)
    if png:
        buf = io.BytesIO()
        fig.savefig(buf, dpi=dpi, format="png")
        with io.open(os.path.join(OUT, name + ".png"), "wb") as f:
            f.write(buf.getvalue())
        buf.seek(0)
        L = _lin(plt.imread(buf, format="png")[..., :3])
        for tag, X in (("grey", np.repeat((L @ LUMA)[..., None], 3, -1)), ("deutan", L @ MACHADO["deutan"].T)):
            plt.imsave(os.path.join(CHECK, f"{name}_{tag}.png"), _delin(X), dpi=dpi)
    if tif_dpi:
        fig.savefig(os.path.join(OUT, name + ".tif"), dpi=tif_dpi, pil_kwargs={"compression": "tiff_lzw"})
    with io.open(os.path.join(CHECK, name + "_lint.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(["ERROR   " + s for s in err] + ["warning " + s for s in warn]) or "clean")
    plt.close(fig)
    print("wrote", fn, f"| lint: {len(err)} errors, {len(warn)} warnings")
    if strict:
        for s in warn:
            print("  warning", s.encode("ascii", "backslashreplace").decode())
        if err:
            raise ValueError(f"{name}: " + "; ".join(err))
    return fn


# =====================================================================================================
# Colour separation
# =====================================================================================================
LUMA = np.array([0.2126, 0.7152, 0.0722])
MACHADO = {                                                                # Machado et al. 2009, severity 1
    "protan": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]])}


def _lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _delin(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def oklab(c, kind=None):
    """OKLab coordinates of a colour, optionally as seen with a colour-vision deficiency."""
    v = _lin(to_rgb(c))
    v = np.clip(MACHADO[kind] @ v if kind else v, 0, 1)
    a = np.cbrt(np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                          [0.0883024619, 0.2817188376, 0.6299787005]]) @ v)
    return np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                     [0.0259040371, 0.7827717662, -0.8086757660]]) @ a


def delta_e(a, b, kind=None):
    """OKLab distance x 100 between two colours."""
    return 100 * float(np.linalg.norm(oklab(a, kind) - oklab(b, kind)))


def lstar(c):
    """CIELAB lightness."""
    y = float(LUMA @ _lin(to_rgb(c)))
    return 116 * y ** (1 / 3) - 16 if y > 0.008856 else 903.3 * y


def contrast(c):
    """Contrast ratio on white."""
    return 1.05 / (float(LUMA @ _lin(to_rgb(c))) + 0.05)


# pairs that share a panel -> second channel that tells them apart, None if the colours have to do it alone
PAIRS = [("C3D", "CROM", None), ("C3D", "CSH", None), ("CROM", "CSH", None), ("C3D", "CLIT", None), ("CSH", "CLIT", None),
         ("CROM", "CLIT", None), ("CSH2", "CLIT", None), ("C3D", "INK", None), ("CSH", "INK", None),
         ("M1", "M2", "ordered ramp, named"), ("M2", "M3", "ordered ramp, named"), ("M3", "C3D", "ordered ramp, named"),
         ("P100", "P1k", "ordered ramp, named"), ("P1k", "P10k", "ordered ramp, named"),
         ("P10k", "P1atm", "ordered ramp, named"), ("M1", "F_STABLE", "line on a fill, named")]


def check():
    """Print the palette and its separation table; True if every pair passes (15 normal, 8 under any deficiency)."""
    P = dict(INK=INK, TXT2=TXT2, RULE=RULE, C3D=C3D, M1=CMESH["M1"], M2=CMESH["M2"], M3=CMESH["M3"], CROM=CROM, T_ROM=T_ROM,
             CSH=CSH, CSH2=CSH2, CLIT=CLIT, P100=PSEQ[100.0], P1k=PSEQ[1000.0], P10k=PSEQ[10000.0], P1atm=PSEQ[101325.0],
             F_STABLE=F_STABLE, F_CONTEXT=F_CONTEXT, F_BODY=F_BODY, F_DARK=F_DARK)
    print("name       hex        L*  contrast")
    for k, v in P.items():
        print(f"{k:10s} {v} {lstar(v):5.1f} {contrast(v):6.2f}")
    print("\npair                  normal protan deutan tritan")
    good = True
    for a, b, second in PAIRS:
        d = [delta_e(P[a], P[b], k) for k in (None, "protan", "deutan", "tritan")]
        ok = d[0] >= 15 and min(d[1:]) >= 8
        good &= ok or second is not None
        print(f"{a:8s} - {b:9s} " + " ".join(f"{v:6.1f}" for v in d)
              + ("   ok" if ok else f"   by {second}" if second else "   FAIL"))
    return good


def specimen():
    """One sheet with every helper on made-up shapes (no results), to look at after a change of this module."""
    setup()
    fig = figure(178)
    W, H = size_mm(fig)
    a, b = axes(fig, 13, 125, 60, 42), axes(fig, 96.5, 125, 62, 42, kind="map")
    x = np.linspace(0, 10, 200)
    for i, (r, s) in enumerate((("3d", "3D, M4"), ("M2", "M2"), ("ext", "zero cell size"), ("rom_cmp", "ROM"),
                                ("qs", "quasi-steady"), ("noair", "no air"), ("shell", "shell"), ("shell_other", "n = 3"))):
        ln, = a.plot(x, 8 - i + 0.35 * np.sin(x), **ROLE[r])
        a.set_xlim(0, 10); a.set_ylim(-1.2, 9.6)
        end_label(a, ln, s)
        if r in ("3d", "ext", "rom_cmp"):
            dots(a, x[20::40], (8 - i + 0.35 * np.sin(x))[20::40], ln.get_color(), marker="s" if r == "rom_cmp" else "o",
                 open=r == "ext")
    band(a, 4, 6.5, "context"); zero_line(a); halfplanes(a, "above", "below", x=0.2)
    a.set_xlabel("Specimen axis, no data"); title(a, "a", "Roles, markers, names")
    X, Y = np.meshgrid(np.linspace(0, 110, 111), np.linspace(0, 60, 61))
    F = ((X - 45) / 35) ** 2 + ((Y - 30) / 22) ** 2 - 1
    stable_fill(b, X, Y, F); boundary(b, X, Y, F, **ROLE["3d"])
    boundary(b, X, Y, ((X - 50) / 35) ** 2 + ((Y - 30) / 25) ** 2 < 1, **ROLE["noair"])
    state(b, 45, 40, "stable"); range_bar(b, 20, 16, 74, "58 units"); state(b, 97, 40, "unstable")
    ref_line(b, x=86, text="rule"); value(b, 88, 12, "value", leader=(72, 16))
    b.set_xlabel("Specimen axis, no data"); title(b, "b", "Map panel")
    c, d = stack(fig, 13, 131, [22, 18], gap=5, top=72, kind=["image", "plot"])
    xg, yg = np.linspace(0, 20, 200), np.linspace(0, 180, 60)
    im = c.imshow(np.outer(np.cos(np.radians(yg)), 14 * np.sin(xg / 3)), extent=(0, 20, 180, 0), aspect="auto", cmap=DIV,
                  norm=asinh_norm())
    title(c, "c", "Pod coordinate, stacked tracks"); pod_ruler(c); pod_rules(d)
    colorbar(fig, im, c, "Asinh scale", ticks=[-10, -1, 0, 1, 10])
    d.plot(xg, np.sin(xg), **ROLE["3d"]); d.set_xlabel("Pod coordinate (m), no data")
    g = axes(fig, 128, 7, 24, 9, kind="inset"); g.plot(x, np.sin(x), **ROLE["3d"]); g.set_xlim(0, 10)
    g.set_xticks([0, 5, 10]); g.set_yticks([-1, 0, 1])
    e = axes(fig, 3, 4, 160, 44, kind="blank")
    e.set_xlim(0, 160); e.set_ylim(0, 44); e.set_aspect("equal")
    for y, xs in ((38, -0.5),):
        e.plot([2, 30], [y, y], color=INK, lw=0.6)
    spring(e, (8, 38), (8, 24)); dashpot(e, (20, 38), (20, 24)); body(e, [(2, 24), (30, 24), (30, 18), (2, 18)])
    callout(e, (15, 21), (20, 11), "body"); dim(e, (34, 18), (34, 38), "20", dx=3, dy=0, ha="left", va="center")
    arrow(e, (2, 5), (22, 5)); arrow(e, (2, 2), (22, 2), dashed=True); scalebar(e, 10, x=0.2, y=0.05, unit="mm")
    node(e, 46, 14, 44, 24, 1, "Node name", ["method line one", "method line two"], CSH)
    arrow(e, (90, 26), (108, 26)); node(e, 108, 14, 44, 24, 2, "Node name", "one method line", C3D)
    title(e, "d", "Schematic glyphs")
    key(fig, [line(C3D, LW_LEAD, marker="o"), line(CROM, LW_MODEL, DASH, marker="s", ms=MS_SQ)], ["3D", "ROM"], 13, 173)
    global OUT
    out, OUT = OUT, CHECK
    try:
        return save(fig, "specimen", strict=False)
    finally:
        OUT = out


if __name__ == "__main__":
    if "--specimen" in sys.argv:
        specimen()
    elif not check():
        sys.exit(1)
