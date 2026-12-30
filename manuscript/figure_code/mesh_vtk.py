"""Reader for the legacy ASCII VTK POLYDATA files written by foamToVTK -legacy -ascii
(code/cfd3d/7_export_mesh.sh) and for the statistics in the checkMesh logs."""
import re
import numpy as np


def read_polydata(fn):
    """Return (points [n, 3], list of int arrays, one per polygon)."""
    with open(fn, "r") as f:
        tok = f.read().split()
    i = tok.index("POINTS")
    n = int(tok[i + 1])
    P = np.array(tok[i + 3:i + 3 + 3 * n], float).reshape(n, 3)
    j = tok.index("POLYGONS", i + 3 + 3 * n)
    m, size = int(tok[j + 1]), int(tok[j + 2])
    flat = np.array(tok[j + 3:j + 3 + size], np.int64)
    polys, k = [], 0
    for _ in range(m):
        c = flat[k]
        polys.append(flat[k + 1:k + 1 + c])
        k += 1 + c
    return P, polys


def read_polydata_fields(fn):
    """Return (points [n, 3], polygons, cell data {name: array [m] or [m, k]}) of a foamToVTK
    patch file with fields (code/cfd3d/8_export_fields.sh)."""
    with open(fn, "r") as f:
        tok = f.read().split()
    i = tok.index("POINTS")
    n = int(tok[i + 1])
    P = np.array(tok[i + 3:i + 3 + 3 * n], float).reshape(n, 3)
    j = tok.index("POLYGONS", i + 3 + 3 * n)
    m, size = int(tok[j + 1]), int(tok[j + 2])
    flat = np.array(tok[j + 3:j + 3 + size], np.int64)
    polys, k = [], 0
    for _ in range(m):
        c = flat[k]
        polys.append(flat[k + 1:k + 1 + c])
        k += 1 + c
    k = tok.index("CELL_DATA", j + 3 + size)
    nf = int(tok[k + 4])                       # CELL_DATA m FIELD FieldData nf
    k += 5
    cell = {}
    for _ in range(nf):
        name, nc, nt = tok[k], int(tok[k + 1]), int(tok[k + 2])
        v = np.array(tok[k + 4:k + 4 + nc * nt], float)
        cell[name] = v.reshape(nt, nc) if nc > 1 else v
        k += 4 + nc * nt
    return P, polys, cell


def read_raw_cut(fn):
    """Face centres (x, y, z) and values of a cuttingPlane sample written in 'raw' format."""
    d = np.loadtxt(fn, comments="#")
    return d[:, :3], d[:, 3:] if d.shape[1] > 4 else d[:, 3]


def pad_section(y, z, values, R, zc, rp, n=360):
    """Add points on the tube wall (radius R about 0) and on the pod surface (radius rp about
    (0, zc)) carrying the value of the nearest face centre, so that a triangulation of the cut
    reaches both walls. values: list of arrays of the length of y."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    wy, wz = np.r_[R * np.sin(th), rp * np.sin(th)], np.r_[R * np.cos(th), zc + rp * np.cos(th)]
    d2 = (wy[:, None] - y[None, :]) ** 2 + (wz[:, None] - z[None, :]) ** 2
    j = np.argmin(d2, axis=1)
    return np.r_[y, wy], np.r_[z, wz], [np.r_[v, v[j]] for v in values]


def read_checkmesh(fn):
    """Mesh statistics from a checkMesh log."""
    txt = open(fn, "r").read()
    num = r"([-+0-9.eE]+)"
    g = lambda pat: float(re.search(pat, txt).group(1).rstrip("."))     # "Min volume = 2.5e-05." ends a sentence
    out = dict(
        cells=int(g(r"cells:\s+" + num)),
        points=int(g(r"points:\s+" + num)),
        faces=int(g(r"\n\s+faces:\s+" + num)),
        hexahedra=int(g(r"hexahedra:\s+" + num)),
        prisms=int(g(r"prisms:\s+" + num)),
        polyhedra=int(g(r"polyhedra:\s+" + num)),
        tet_wedges=int(g(r"tet wedges:\s+" + num)),
        max_aspect=g(r"Max aspect ratio = " + num),
        nonortho_max=g(r"non-orthogonality Max: " + num),
        nonortho_avg=g(r"non-orthogonality Max: [-+0-9.eE]+ average: " + num),
        max_skew=g(r"Max skewness = " + num),
        min_vol=g(r"Min volume = " + num),
        max_vol=g(r"Max volume = " + num),
        mesh_ok="Mesh OK." in txt,
    )
    for patch in ("symmetry", "tube", "pod", "inlet", "outlet"):
        out[f"faces_{patch}"] = int(re.search(rf"\n\s+{patch}\s+(\d+)\s+\d+", txt).group(1))
    return out
