#!/usr/bin/env python3
"""
make_case.py -- OpenFOAM cases for the 3D check of the tube-air reduced-order model (ROM).

Geometry and conditions are those of hyperloop_tube_ems.aero_rom.PodTube and
run_batches.py: tube radius 1.1554 m, blockage 0.5 (pod radius 0.817 m), pod
length 20 m with a 2.5 m elliptic nose and a 3 m elliptic tail, pod centre
0.138 m above the tube axis (top gap 0.2 m, bottom gap 0.476 m), 300 m/s, 293.15 K.

Frame: the pod frame. x along the tube, gas flows in +x, pod nose at x = 0,
tail at x = 20 m; z up; half domain y >= 0 with the vertical symmetry plane
y = 0, as in the ROM. The tube wall moves at +V in this frame (matters only
for viscous runs).

Mesh: Cartesian background (blockMesh, axially graded) cut by two surfaces with
snappyHexMesh: the tube (kept inside) and the pod (removed), refined by one
level in a box around the pod.

Two kinds of case:
  mesh  blockMesh + snappyHexMesh at heave 0. Every run of one mesh level
        copies this mesh, so +zs and -zs runs share one topology and their
        force difference carries no meshing noise.
  run   copies a mesh case, optionally deforms it to a static heave offset zs
        (moveDynamicMesh, displacementLaplacian), sets the initial flow to the
        1D leaky-piston solution (shock already formed upstream of the nose),
        and runs rhoCentralFoam. With --motion the pod heaves with a
        prescribed z(t) on a deforming mesh (rhoCentralDyMFoam where that
        solver exists, rhoCentralFoam otherwise); --ref gives the matching
        reference run with z = 0 and the same mesh-motion machinery, so that
        F_osc - F_ref isolates the forced response, as in the ROM.

Physics: --physics euler (mu = 0; forces scale exactly with the tube pressure,
so one Euler run stands for every pressure) or laminar (Sutherland viscosity).

Tested with OpenFOAM v1912 (Ubuntu 24.04 package `openfoam`). The dictionaries
avoid version-specific syntax where possible; check the first log on newer
ESI versions (v2006 and later). Not for OpenFOAM Foundation versions (8-12),
whose file names and solver set differ.

Only numpy is needed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import stat
import textwrap

import numpy as np

GAM = 1.4
RGAS = 287.05
RU = 8314.462618                       # universal gas constant, J/(kmol K)

GEO = dict(R=1.1554, beta=0.5, e0=0.138, L=20.0, Ln=2.5, Lt=3.0)
FLOW = dict(V=300.0, T=293.15, p=100.0)

# background cell size h0 [m]; the box around the pod is refined once (h0/2)
LEVELS = dict(smoke=0.14, coarse=0.10, medium=0.07, fine=0.05)

# ROM forcing (run_batches.py): nine sines, whole periods in a 1 s window
FREQS = [2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 20.0, 28.0, 40.0]
AMP = 0.5e-3


# =============================================================================
# gas dynamics (copy of hyperloop_tube_ems.gasdyn, without scipy)
# =============================================================================
def _bisect(f, a, b, tol=1e-13, itmax=200):
    fa = f(a)
    for _ in range(itmax):
        m = 0.5 * (a + b)
        fm = f(m)
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
        if b - a < tol:
            break
    return 0.5 * (a + b)


def a_star_over_a(M, g=GAM):
    return M * ((2.0 / (g + 1.0)) * (1.0 + 0.5 * (g - 1.0) * M * M)) ** (-(g + 1.0) / (2.0 * (g - 1.0)))


def leaky_piston(beta, V, T1, g=GAM, R=RGAS):
    """Pod (blockage beta) moving at V into still gas: normal shock ahead, choked bypass.

    Returns Ms, Us_rel (shock speed relative to the pod), p21, rho21, T21, u2
    (lab speed of the pushed gas) and M2r (Mach number of the gas approaching
    the pod). Same relations as hyperloop_tube_ems.gasdyn.leaky_piston."""
    a1 = math.sqrt(g * R * T1)
    M2r = _bisect(lambda M: a_star_over_a(M, g) - (1.0 - beta), 1e-9, 1.0)
    if V / a1 <= M2r:
        return dict(choked=False, Ms=1.0, Us_rel=a1 - V, p21=1.0, rho21=1.0, T21=1.0, u2=0.0, M2r=V / a1)

    def state(Ms):
        u2 = 2.0 / (g + 1.0) * a1 * (Ms - 1.0 / Ms)
        T21 = (2 * g * Ms ** 2 - (g - 1)) * ((g - 1) * Ms ** 2 + 2) / ((g + 1) ** 2 * Ms ** 2)
        return u2, T21

    def resid(Ms):
        u2, T21 = state(Ms)
        return (V - u2) / (a1 * math.sqrt(T21)) - M2r

    Ms = _bisect(resid, 1.0 + 1e-12, 10.0)
    u2, T21 = state(Ms)
    p21 = 1.0 + 2.0 * g / (g + 1.0) * (Ms ** 2 - 1.0)
    rho21 = (g + 1.0) * Ms ** 2 / ((g - 1.0) * Ms ** 2 + 2.0)
    return dict(choked=True, Ms=Ms, Us_rel=Ms * a1 - V, p21=p21, rho21=rho21, T21=T21, u2=u2, M2r=M2r)


# =============================================================================
# surfaces (binary STL)
# =============================================================================
def pod_radius(x, g=GEO):
    """Pod radius r(x), identical to aero_rom.PodTube.radius."""
    x = np.asarray(x, float)
    rp = g["R"] * math.sqrt(g["beta"])
    Ln, Lt, L = g["Ln"], g["Lt"], g["L"]
    r = np.zeros_like(x)
    m = (x > 0) & (x < Ln)
    r[m] = rp * np.sqrt(1.0 - ((Ln - x[m]) / Ln) ** 2)
    m = (x >= Ln) & (x <= L - Lt)
    r[m] = rp
    m = (x > L - Lt) & (x < L)
    r[m] = rp * np.sqrt(np.maximum(1.0 - ((x[m] - (L - Lt)) / Lt) ** 2, 0.0))
    return r


def _write_stl(path, tri, name):
    tri = np.asarray(tri, np.float64)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = n
    rec["v"] = tri
    # the header must not start with "solid": readers then take the file for ASCII STL
    header = (f"binary STL {name} written by make_case.py").encode()[:80].ljust(80, b" ")
    with open(path, "wb") as f:
        f.write(header)
        f.write(np.uint32(len(tri)).tobytes())
        f.write(rec.tobytes())


def _signed_volume(tri):
    return float(np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))) / 6.0)


def pod_triangles(g=GEO, zc=None, n_ell=64, n_cyl=24, n_th=192):
    """Closed triangulated pod surface (body of revolution about y = 0, z = zc)."""
    zc = g["e0"] if zc is None else zc
    rp = g["R"] * math.sqrt(g["beta"])
    s = np.linspace(0.0, 0.5 * math.pi, n_ell + 1)
    xn, rn = g["Ln"] * (1.0 - np.cos(s)), rp * np.sin(s)                    # tip .. shoulder
    xc = np.linspace(g["Ln"], g["L"] - g["Lt"], n_cyl + 1)[1:-1]
    xt, rt = g["L"] - g["Lt"] + g["Lt"] * np.sin(s), rp * np.cos(s)         # shoulder .. tip
    x = np.concatenate([xn, xc, xt])
    r = np.concatenate([rn, np.full_like(xc, rp), rt])
    th = 2.0 * math.pi * np.arange(n_th) / n_th
    ring = lambda i: np.stack([np.full(n_th, x[i]), r[i] * np.sin(th), zc + r[i] * np.cos(th)], axis=1)
    tri = []
    nose, tail = np.array([x[0], 0.0, zc]), np.array([x[-1], 0.0, zc])
    j, jp = np.arange(n_th), (np.arange(n_th) + 1) % n_th
    P = ring(1)
    tri.append(np.stack([np.broadcast_to(nose, (n_th, 3)), P[j], P[jp]], axis=1))
    for i in range(1, len(x) - 2):
        A, B = ring(i), ring(i + 1)
        tri.append(np.stack([A[j], B[j], B[jp]], axis=1))
        tri.append(np.stack([A[j], B[jp], A[jp]], axis=1))
    P = ring(len(x) - 2)
    tri.append(np.stack([P[j], np.broadcast_to(tail, (n_th, 3)), P[jp]], axis=1))
    tri = np.concatenate(tri)
    if _signed_volume(tri) < 0:
        tri = tri[:, ::-1]
    return tri


def tube_triangles(R, x0, x1, n_th=360, n_x=None):
    """Open cylinder of radius R about the x axis, normals pointing into the tube."""
    n_x = n_x or max(2, int(math.ceil((x1 - x0) / 5.0)))
    xs = np.linspace(x0, x1, n_x + 1)
    th = 2.0 * math.pi * np.arange(n_th) / n_th
    j, jp = np.arange(n_th), (np.arange(n_th) + 1) % n_th
    tri = []
    for i in range(n_x):
        A = np.stack([np.full(n_th, xs[i]), R * np.sin(th), R * np.cos(th)], axis=1)
        B = np.stack([np.full(n_th, xs[i + 1]), R * np.sin(th), R * np.cos(th)], axis=1)
        tri.append(np.stack([A[j], A[jp], B[jp]], axis=1))
        tri.append(np.stack([A[j], B[jp], B[j]], axis=1))
    return np.concatenate(tri)


# =============================================================================
# OpenFOAM text helpers
# =============================================================================
def header(cls, obj, location=None):
    loc = f'    location    "{location}";\n' if location else ""
    return ("/*--------------------------------*- C++ -*----------------------------------*\\\n"
            "  written by make_case.py (Hyperloop tube-air 3D check)\n"
            "\\*---------------------------------------------------------------------------*/\n"
            "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
            f"    class       {cls};\n{loc}    object      {obj};\n}}\n\n")


def fv(v):
    return "(" + " ".join(f"{float(c):.10g}" for c in v) + ")"


def write(path, text, executable=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write(text)
    if executable:
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def graded_segment(h_a, h_b, r_max=1.06):
    """Geometric spacing from h_a to h_b with growth <= r_max per cell.

    Returns (n cells, blockMesh expansion ratio last/first, segment length)."""
    if abs(h_b - h_a) < 1e-12:
        return 1, 1.0, h_a
    n = int(math.ceil(abs(math.log(h_b / h_a)) / math.log(r_max))) + 1
    r = (h_b / h_a) ** (1.0 / (n - 1))
    length = h_a * (r ** n - 1.0) / (r - 1.0)
    return n, h_b / h_a, length


# =============================================================================
# mesh case
# =============================================================================
def mesh_params(level, x_min=-300.0, x_max=300.0, h_far=1.0, g=GEO):
    h0 = LEVELS[level] if isinstance(level, str) else float(level)
    return dict(level=level, h0=h0, h_gap=h0 / 2.0, x_min=x_min, x_max=x_max, x_a=-6.0, x_b=26.0,
                h_far=h_far, box=(-1.5, 21.5), geo=dict(g))


def block_mesh_dict(mp):
    g, h0 = mp["geo"], mp["h0"]
    R = g["R"]
    ext = R + 0.75 * h0                          # background box just encloses the tube
    ny = int(math.ceil(ext / h0))
    nz = 2 * ny
    ymax, zmax = ny * h0, ny * h0
    # axial: uniform h_far | graded h_far -> h0 | uniform h0 (x_a .. x_b) | graded | uniform h_far
    n_g, e_g, len_g = graded_segment(h0, mp["h_far"])
    n_mid = int(round((mp["x_b"] - mp["x_a"]) / h0))
    x_g1, x_g2 = mp["x_a"] - len_g, mp["x_b"] + len_g
    if x_g1 - mp["x_min"] < mp["h_far"] or mp["x_max"] - x_g2 < mp["h_far"]:
        raise ValueError("domain too short for the axial grading")
    n_up = max(1, int(round((x_g1 - mp["x_min"]) / mp["h_far"])))
    n_dn = max(1, int(round((mp["x_max"] - x_g2) / mp["h_far"])))
    xs = [mp["x_min"], x_g1, mp["x_a"], mp["x_b"], x_g2, mp["x_max"]]
    segs = [(n_up, 1.0), (n_g, 1.0 / e_g), (n_mid, 1.0), (n_g, e_g), (n_dn, 1.0)]
    verts = []
    for x in xs:
        verts += [(x, 0.0, -zmax), (x, ymax, -zmax), (x, ymax, zmax), (x, 0.0, zmax)]
    blocks = []
    for k, (n, e) in enumerate(segs):
        a, b = 4 * k, 4 * (k + 1)
        # local x1 = +y, x2 = +z, x3 = +x (right-handed: e_y x e_z = e_x)
        blocks.append(f"    hex ({a} {a+1} {a+2} {a+3} {b} {b+1} {b+2} {b+3}) ({ny} {nz} {n}) "
                      f"simpleGrading (1 1 {e:.10g})")
    nseg = len(segs)
    faces = lambda lst: "\n".join(f"            ({' '.join(map(str, f))})" for f in lst)
    inlet = [(0, 3, 2, 1)]
    o = 4 * nseg
    outlet = [(o, o + 1, o + 2, o + 3)]
    sym, outer = [], []
    for k in range(nseg):
        a, b = 4 * k, 4 * (k + 1)
        sym.append((a, b, b + 3, a + 3))                                   # y = 0
        outer += [(a + 1, a + 2, b + 2, b + 1),                            # y = ymax
                  (a, a + 1, b + 1, b),                                    # z = -zmax
                  (a + 3, b + 3, b + 2, a + 2)]                            # z = +zmax
    txt = header("dictionary", "blockMeshDict")
    txt += "convertToMeters 1;\n\nvertices\n(\n"
    txt += "\n".join(f"    {fv(v)}" for v in verts) + "\n);\n\nblocks\n(\n" + "\n".join(blocks) + "\n);\n\n"
    txt += "edges\n(\n);\n\nboundary\n(\n"
    for name, typ, lst in [("inlet", "patch", inlet), ("outlet", "patch", outlet),
                           ("symmetry", "symmetryPlane", sym), ("outer", "patch", outer)]:
        txt += f"    {name}\n    {{\n        type {typ};\n        faces\n        (\n{faces(lst)}\n        );\n    }}\n"
    txt += ");\n\nmergePatchPairs\n(\n);\n"
    n_ax = sum(n for n, _ in segs)
    info = dict(ny=ny, nz=nz, stations=[round(x, 4) for x in xs], cells_axial=[n for n, _ in segs],
                n_axial=n_ax, background_cells=ny * nz * n_ax)
    return txt, info


def snappy_dict(mp):
    g = mp["geo"]
    R, e0, h0 = g["R"], g["e0"], mp["h0"]
    bx0, bx1 = mp["box"]
    loc = (-4.0123, 0.2345, -0.3456)                     # upstream of the nose, in the gas
    return header("dictionary", "snappyHexMeshDict") + textwrap.dedent(f"""\
        castellatedMesh true;
        snap            true;
        addLayers       false;

        geometry
        {{
            tube.stl {{ type triSurfaceMesh; name tube; }}
            pod.stl  {{ type triSurfaceMesh; name pod; }}
            nearPod
            {{
                type searchableBox;
                min  ({bx0} {-0.5 * h0} {-R - h0});
                max  ({bx1} {R + h0} {R + h0});
            }}
        }}

        castellatedMeshControls
        {{
            maxLocalCells       20000000;
            maxGlobalCells      200000000;
            minRefinementCells  0;
            maxLoadUnbalance    0.10;
            nCellsBetweenLevels 3;
            features            ();
            refinementSurfaces
            {{
                tube {{ level (0 0); patchInfo {{ type wall; }} }}
                pod  {{ level (1 1); patchInfo {{ type wall; }} }}
            }}
            resolveFeatureAngle 30;
            refinementRegions
            {{
                nearPod {{ mode inside; levels ((1e15 1)); }}
            }}
            locationInMesh {fv(loc)};
            allowFreeStandingZoneFaces true;
        }}

        snapControls
        {{
            nSmoothPatch            3;
            tolerance               2.0;
            nSolveIter              100;
            nRelaxIter              5;
            nFeatureSnapIter        10;
            implicitFeatureSnap     true;
            explicitFeatureSnap     false;
            multiRegionFeatureSnap  false;
        }}

        addLayersControls
        {{
            relativeSizes           true;
            layers                  {{}}
            expansionRatio          1.2;
            finalLayerThickness     0.5;
            minThickness            0.1;
            nGrow                   0;
            featureAngle            60;
            slipFeatureAngle        30;
            nRelaxIter              3;
            nSmoothSurfaceNormals   1;
            nSmoothNormals          3;
            nSmoothThickness        10;
            maxFaceThicknessRatio   0.5;
            maxThicknessToMedialRatio 0.3;
            minMedialAxisAngle      90;
            nBufferCellsNoExtrude   0;
            nLayerIter              50;
        }}

        meshQualityControls
        {{
            maxNonOrtho             65;
            maxBoundarySkewness     20;
            maxInternalSkewness     4;
            maxConcave              80;
            minVol                  1e-13;
            minTetQuality           1e-15;
            minArea                 -1;
            minTwist                0.02;
            minDeterminant          0.001;
            minFaceWeight           0.05;
            minVolRatio             0.01;
            minTriangleTwist        -1;
            nSmoothScale            4;
            errorReduction          0.75;
            relaxed {{ maxNonOrtho 75; }}
        }}

        writeFlags      (scalarLevels layerSets);
        mergeTolerance  1e-6;
        """)


def control_dict_simple(app, end, dt=1.0, write_interval=1.0):
    return header("dictionary", "controlDict") + textwrap.dedent(f"""\
        application     {app};
        startFrom       startTime;
        startTime       0;
        stopAt          endTime;
        endTime         {end};
        deltaT          {dt};
        writeControl    timeStep;
        writeInterval   {write_interval};
        purgeWrite      0;
        writeFormat     binary;
        writePrecision  12;
        writeCompression off;
        timeFormat      general;
        timePrecision   8;
        runTimeModifiable false;
        """)


def decompose_dict(n):
    # scotch balances the cells best; Allrun falls back to 'simple' (slabs in z)
    # where OpenFOAM was built without scotch (e.g. the Ubuntu package)
    return header("dictionary", "decomposeParDict") + textwrap.dedent(f"""\
        numberOfSubdomains {int(n)};

        method          scotch;

        simpleCoeffs
        {{
            n           (1 1 {int(n)});
            delta       0.001;
        }}
        """)


DECOMPOSE_SH = textwrap.dedent("""\
    decompose() {
        sed -i "s/^numberOfSubdomains .*/numberOfSubdomains $NP;/" system/decomposeParDict
        sed -i "s/^\\( *n *\\)(1 1 [0-9]*);/\\1(1 1 $NP);/" system/decomposeParDict
        if ! decomposePar -force > log.decomposePar 2>&1; then
            echo "decomposePar with scotch failed; using method simple (slabs in z)"
            sed -i "s/^method .*/method          simple;/" system/decomposeParDict
            decomposePar -force > log.decomposePar 2>&1
        fi
    }
    """)


def make_mesh_case(out, level="coarse", nprocs=1, x_min=-300.0, x_max=300.0, h_far=1.0):
    mp = mesh_params(level, x_min=x_min, x_max=x_max, h_far=h_far)
    g = mp["geo"]
    os.makedirs(os.path.join(out, "constant", "triSurface"), exist_ok=True)
    pod = pod_triangles(g)
    _write_stl(os.path.join(out, "constant", "triSurface", "pod.stl"), pod, "pod")
    _write_stl(os.path.join(out, "constant", "triSurface", "tube.stl"),
               tube_triangles(g["R"], mp["x_min"] - 2.0, mp["x_max"] + 2.0), "tube")
    bmd, info = block_mesh_dict(mp)
    write(os.path.join(out, "system", "blockMeshDict"), bmd)
    write(os.path.join(out, "system", "snappyHexMeshDict"), snappy_dict(mp))
    write(os.path.join(out, "system", "controlDict"), control_dict_simple("snappyHexMesh", 1))
    write(os.path.join(out, "system", "decomposeParDict"), decompose_dict(nprocs))
    write(os.path.join(out, "system", "fvSchemes"), header("dictionary", "fvSchemes") + textwrap.dedent("""\
        ddtSchemes { default steadyState; }
        gradSchemes { default Gauss linear; }
        divSchemes { default none; }
        laplacianSchemes { default Gauss linear corrected; }
        interpolationSchemes { default linear; }
        snGradSchemes { default corrected; }
        """))
    write(os.path.join(out, "system", "fvSolution"), header("dictionary", "fvSolution"))
    write(os.path.join(out, "Allrun"), textwrap.dedent(f"""\
        #!/bin/bash
        # Mesh for the 3D tube-air check: blockMesh + snappyHexMesh (heave 0).
        cd "$(dirname "$0")" || exit 1
        set -e
        NP=${{NP:-{int(nprocs)}}}
        MPIRUN=${{MPIRUN:-mpirun -np $NP}}
        """) + DECOMPOSE_SH + textwrap.dedent("""\
        blockMesh > log.blockMesh 2>&1
        if [ "$NP" -gt 1 ]; then
            decompose
            $MPIRUN snappyHexMesh -overwrite -parallel > log.snappyHexMesh 2>&1
            reconstructParMesh -constant > log.reconstructParMesh 2>&1
            rm -rf processor*
        else
            snappyHexMesh -overwrite > log.snappyHexMesh 2>&1
        fi
        checkMesh -constant > log.checkMesh 2>&1 || true
        grep -E "cells:|Mesh OK|Failed|non-orthogonality|skewness" log.checkMesh | head -8
        """), executable=True)
    vol_pod = _signed_volume(pod)
    meta = dict(kind="mesh", mesh=mp, blockMesh=info, pod_volume_m3=vol_pod,
                pod_volume_exact_m3=math.pi * g["R"] ** 2 * g["beta"] * (g["L"] - g["Ln"] - g["Lt"]
                                                                          + 2.0 / 3.0 * (g["Ln"] + g["Lt"])))
    write(os.path.join(out, "case.json"), json.dumps(meta, indent=2))
    return meta


# =============================================================================
# run case
# =============================================================================
def multisine_z(t, t0, ramp, freqs, amps, phases):
    """z(t) as aero_rom.multisine (vectorised, displacement only)."""
    t = np.asarray(t, float)
    tau = t - t0
    win = np.where(tau <= 0, 0.0, np.where(tau < ramp, 0.5 * (1.0 - np.cos(np.pi * np.clip(tau, 0, None) / ramp)), 1.0))
    s = np.zeros_like(t)
    for f, a, ph in zip(freqs, amps, phases):
        s += a * np.sin(2.0 * np.pi * f * tau + ph)
    return win * s


def schroeder_phases(n):
    k = np.arange(1, n + 1)
    return -np.pi * k * (k - 1) / n


def motion_spec(kind, t0=0.25, ramp=0.1, freq=10.0, amp=1.0e-3):
    if kind == "multisine":
        return dict(kind=kind, t0=t0, ramp=ramp, freqs=list(FREQS), amps=[AMP] * len(FREQS),
                    phases=list(map(float, schroeder_phases(len(FREQS)))))
    if kind == "sine":
        return dict(kind=kind, t0=t0, ramp=ramp, freqs=[float(freq)], amps=[float(amp)], phases=[0.0])
    raise ValueError(kind)


def field_file(cls, name, dim, internal, bcs):
    txt = header(cls, name, "0") + f"dimensions      {dim};\n\ninternalField   uniform {internal};\n\nboundaryField\n{{\n"
    for patch, body in bcs.items():
        txt += f"    {patch}\n    {{\n" + "".join(f"        {line}\n" for line in body) + "    }\n"
    return txt + "}\n"


def make_run_case(out, mesh_case, physics="euler", p=None, zs=0.0, motion=None, ref=False,
                  t_end=None, x_shock0=-25.0, nprocs=1, max_co=None, write_interval=0.05,
                  t_avg=None, pod_wall_moving="movingWallVelocity", limiter=None, minmax=True, V=None):
    """Write a run case. See the module docstring.

    max_co, limiter: Courant limit and reconstruction limiter. Defaults: Euler 0.2 and Minmod,
    laminar 0.3 and vanLeer. With vanLeer every coarse Euler run stopped at t = 0.028 s (maxCo
    0.3 and 0.2 alike): the inviscid flow leaving the choked gap wraps round the blunt end of the
    elliptic tail (last 0.1 m) at Mach 3-5, the pressure there falls below 5 % of the tube
    pressure and then negative. Viscous flow separates there instead. Minmod, more dissipative,
    carried the coarse Euler run past that point.
    minmax: log min and max of p, T, rho, |U| with their locations every 20 steps.
    """
    if max_co is None:
        max_co = 0.2 if physics == "euler" else 0.3
    if limiter is None:
        limiter = "Minmod" if physics == "euler" else "vanLeer"
    if limiter not in ("vanLeer", "Minmod", "vanAlbada"):
        raise ValueError(f"limiter {limiter!r}: use vanLeer, Minmod or vanAlbada")
    with open(os.path.join(mesh_case, "case.json")) as f:
        mmeta = json.load(f)
    mp = mmeta["mesh"]
    g = mp["geo"]
    V, T1 = (FLOW["V"] if V is None else float(V)), FLOW["T"]
    p1 = FLOW["p"] if p is None else float(p)
    lp = leaky_piston(g["beta"], V, T1)
    p2, T2, U2 = p1 * lp["p21"], T1 * lp["T21"], V - lp["u2"]
    dynamic = motion is not None
    if t_end is None:
        t_end = 0.6 if not dynamic else (1.4 if motion["kind"] == "multisine" else 0.75)
    if t_avg is None:
        t_avg = (t_end - 0.10, t_end)
    # shock must stay inside the domain
    x_shock_end = x_shock0 - lp["Us_rel"] * t_end
    if x_shock_end < mp["x_min"] + 10.0:
        raise ValueError(f"shock would reach x = {x_shock_end:.0f} m; mesh starts at {mp['x_min']} m")
    os.makedirs(out, exist_ok=True)
    mesh_abs = os.path.abspath(mesh_case)
    mesh_rel = os.path.relpath(mesh_abs, os.path.abspath(out))

    # ---------------------------------------------------------------- constant
    mu_line = ("transport { mu 0; Pr 0.71; }" if physics == "euler"
               else "transport { As 1.458e-06; Ts 110.4; }")
    transport = "const" if physics == "euler" else "sutherland"
    Cp = GAM * RGAS / (GAM - 1.0)
    write(os.path.join(out, "constant", "thermophysicalProperties"),
          header("dictionary", "thermophysicalProperties") + textwrap.dedent(f"""\
        thermoType
        {{
            type            hePsiThermo;
            mixture         pureMixture;
            transport       {transport};
            thermo          hConst;
            equationOfState perfectGas;
            specie          specie;
            energy          sensibleInternalEnergy;
        }}

        mixture
        {{
            specie {{ molWeight {RU / RGAS:.8g}; }}
            thermodynamics {{ Cp {Cp:.8g}; Hf 0; }}
            {mu_line}
        }}
        """))
    write(os.path.join(out, "constant", "turbulenceProperties"),
          header("dictionary", "turbulenceProperties") + "simulationType  laminar;\n")
    if dynamic:
        write(os.path.join(out, "constant", "dynamicMeshDict"),
              header("dictionary", "dynamicMeshDict") + textwrap.dedent("""\
            dynamicFvMesh       dynamicMotionSolverFvMesh;
            motionSolverLibs    ("libfvMotionSolvers.so");
            motionSolver        displacementLaplacian;
            displacementLaplacianCoeffs
            {
                diffusivity     inverseDistance (pod);
            }
            """))
        dt_tab = 2.0e-4
        tt = np.arange(0.0, t_end + 0.05 + dt_tab, dt_tab)
        zz = np.zeros_like(tt) if ref else multisine_z(tt, motion["t0"], motion["ramp"], motion["freqs"],
                                                       motion["amps"], motion["phases"])
        rows = "\n".join(f"    ({t:.6f} (0 0 {z:.9e}))" for t, z in zip(tt, zz))
        write(os.path.join(out, "constant", "heaveMotion"), "(\n" + rows + "\n)\n")

    # ---------------------------------------------------------------- 0.orig
    euler = physics == "euler"
    if euler:
        pod_U_static = ["type slip;"]
        tube_U = ["type slip;"]
    else:
        pod_U_static = ["type noSlip;"]
        tube_U = ["type fixedValue;", f"value uniform {fv((V, 0, 0))};"]
    pod_U = ([f"type {pod_wall_moving};", "value uniform (0 0 0);"] if dynamic else pod_U_static)
    common = {"symmetry": ["type symmetryPlane;"], "outer": ["type zeroGradient;"]}
    U_bcs = {"inlet": ["type fixedValue;", f"value uniform {fv((V, 0, 0))};"],
             "outlet": ["type zeroGradient;"],
             "tube": tube_U, "pod": pod_U, **common}
    U_bcs["outer"] = ["type slip;"]
    p_bcs = {"inlet": ["type fixedValue;", f"value uniform {p1:.10g};"],
             "outlet": ["type waveTransmissive;", "field p;", "phi phi;", "rho rho;", "psi thermo:psi;",
                        f"gamma {GAM};", f"fieldInf {p1:.10g};", "lInf 10;", f"value uniform {p1:.10g};"],
             "tube": ["type zeroGradient;"], "pod": ["type zeroGradient;"], **common}
    T_bcs = {"inlet": ["type fixedValue;", f"value uniform {T1:.10g};"],
             "outlet": ["type inletOutlet;", f"inletValue uniform {T1:.10g};", f"value uniform {T1:.10g};"],
             "tube": ["type zeroGradient;"], "pod": ["type zeroGradient;"], **common}
    write(os.path.join(out, "0.orig", "U"), field_file("volVectorField", "U", "[0 1 -1 0 0 0 0]", fv((V, 0, 0)), U_bcs))
    write(os.path.join(out, "0.orig", "p"), field_file("volScalarField", "p", "[1 -1 -2 0 0 0 0]", f"{p1:.10g}", p_bcs))
    write(os.path.join(out, "0.orig", "T"), field_file("volScalarField", "T", "[0 0 0 1 0 0 0]", f"{T1:.10g}", T_bcs))

    def pdisp(pod_body):
        return field_file("pointVectorField", "pointDisplacement", "[0 1 0 0 0 0 0]", "(0 0 0)",
                          {"pod": pod_body,
                           "tube": ["type fixedValue;", "value uniform (0 0 0);"],
                           "inlet": ["type fixedValue;", "value uniform (0 0 0);"],
                           "outlet": ["type fixedValue;", "value uniform (0 0 0);"],
                           "outer": ["type fixedValue;", "value uniform (0 0 0);"],
                           "symmetry": ["type symmetryPlane;"]})
    if dynamic:
        write(os.path.join(out, "0.orig", "pointDisplacement"), pdisp(
            ["type uniformFixedValue;", "uniformValue tableFile;",
             "uniformValueCoeffs", "{",
             '    file "$FOAM_CASE/constant/heaveMotion";',
             '    fileName "$FOAM_CASE/constant/heaveMotion";',
             "    outOfBounds clamp;", "    interpolationScheme linear;", "}",
             "value uniform (0 0 0);"]))

    # static heave offset by mesh deformation
    if abs(zs) > 0:
        write(os.path.join(out, "deform", "pointDisplacement"),
              pdisp(["type fixedValue;", f"value uniform {fv((0, 0, zs))};"]))
        write(os.path.join(out, "deform", "dynamicMeshDict"),
              header("dictionary", "dynamicMeshDict") + textwrap.dedent("""\
            dynamicFvMesh       dynamicMotionSolverFvMesh;
            motionSolverLibs    ("libfvMotionSolvers.so");
            motionSolver        displacementLaplacian;
            displacementLaplacianCoeffs
            {
                diffusivity     inverseDistance (pod);
            }
            """))
        write(os.path.join(out, "deform", "controlDict"), control_dict_simple("moveDynamicMesh", 1))

    # ---------------------------------------------------------------- system
    write(os.path.join(out, "system", "setFieldsDict"), header("dictionary", "setFieldsDict") + textwrap.dedent(f"""\
        // 1D leaky-piston state: undisturbed gas (default) and shocked gas between
        // the shock at x = {x_shock0} m and the nose (state 2: p2/p1 = {lp['p21']:.4f},
        // T2/T1 = {lp['T21']:.4f}, gas approaching the pod at {U2:.2f} m/s).
        defaultFieldValues
        (
            volVectorFieldValue U {fv((V, 0, 0))}
            volScalarFieldValue p {p1:.10g}
            volScalarFieldValue T {T1:.10g}
        );

        regions
        (
            boxToCell
            {{
                box ({x_shock0} -10 -10) (0 10 10);
                fieldValues
                (
                    volVectorFieldValue U {fv((U2, 0, 0))}
                    volScalarFieldValue p {p2:.10g}
                    volScalarFieldValue T {T2:.10g}
                );
            }}
        );
        """))
    write(os.path.join(out, "system", "fvSchemes"), header("dictionary", "fvSchemes") + textwrap.dedent("""\
        fluxScheme      Kurganov;

        ddtSchemes      { default Euler; }
        gradSchemes     { default Gauss linear; }
        divSchemes      { default none; div(tauMC) Gauss linear; }
        laplacianSchemes { default Gauss linear limited corrected 0.5; }
        interpolationSchemes
        {
            default         linear;
            reconstruct(rho) vanLeer;
            reconstruct(U)  vanLeerV;
            reconstruct(T)  vanLeer;
        }
        snGradSchemes   { default limited corrected 0.5; }
        """).replace("vanLeer", limiter))
    write(os.path.join(out, "system", "fvSolution"), header("dictionary", "fvSolution") + textwrap.dedent("""\
        solvers
        {
            "(rho|rhoU|rhoE)" { solver diagonal; }
            U { solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-09; relTol 0.01; }
            e { solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-10; relTol 0.01; }
            "cellDisplacement.*" { solver GAMG; smoother GaussSeidel; tolerance 1e-10; relTol 0; }
        }
        """))
    write(os.path.join(out, "system", "decomposeParDict"), decompose_dict(nprocs))

    # probes: shock tracking on the tube axis, pressure just ahead of the nose, gap pressures
    xs_track = [x for x in np.arange(-2.0, mp["x_min"] + 5.0, -2.0)]
    pts = [(x, 0.05, 0.0) for x in xs_track]
    th = np.deg2rad(np.arange(5.0, 180.0, 10.0))
    rf = g["R"] * np.sqrt((np.arange(1, 6) - 0.5) / 5.0)          # equal-area rings: plain mean = area mean
    front = [(-1.0, r * math.sin(a), r * math.cos(a)) for r in rf for a in th]   # cross-section x = -1
    rp = g["R"] * math.sqrt(g["beta"])
    gap = []
    for x in (1.0, 2.5, 5.0, 10.0, 15.0, 17.0, 18.5, 19.5):
        for a in np.deg2rad([0.0, 45.0, 90.0, 135.0, 180.0]):
            rr = pod_radius([x], g)[0]
            zc = g["e0"]
            # half way between pod surface and tube wall along the ray from the pod axis
            yv, zv = math.sin(a), math.cos(a)
            b = 2 * zc * zv
            s_tube = (-b + math.sqrt(b * b - 4 * (zc * zc - g["R"] ** 2))) / 2.0
            s = 0.5 * (rr + s_tube)
            gap.append((x, max(s * yv, 0.02), zc + s * zv))
    probes = "\n".join(f"            {fv(q)}" for q in pts + front + gap)
    n_track, n_front = len(pts), len(front)

    cofr = (0.5 * g["L"], 0.0, g["e0"])
    functions = textwrap.dedent(f"""\
        functions
        {{
            forces
            {{
                type            forces;
                libs            ("libforces.so");
                writeControl    timeStep;
                writeInterval   5;
                patches         (pod);
                rho             rho;
                p               p;
                U               U;
                pRef            {p1:.10g};
                CofR            {fv(cofr)};
                log             false;
            }}
            probes
            {{
                type            probes;
                libs            ("libsampling.so");
                writeControl    timeStep;
                writeInterval   20;
                fields          (p);
                probeLocations
                (
        {probes}
                );
            }}
        }}
        """)
    if minmax:
        # where the solution comes closest to a negative pressure or temperature
        functions = functions.rstrip()
        assert functions.endswith("}")
        functions = functions[:-1] + textwrap.indent(textwrap.dedent("""\
            minMax
            {
                type            fieldMinMax;
                libs            ("libfieldFunctionObjects.so");
                writeControl    timeStep;
                writeInterval   20;
                mode            magnitude;
                location        true;
                fields          (p T rho U);
                log             false;
            }
            """), "    ") + "}\n"
    app = "rhoCentralFoam"
    write(os.path.join(out, "system", "controlDict"), header("dictionary", "controlDict") + textwrap.dedent(f"""\
        application     {app};
        startFrom       latestTime;
        startTime       0;
        stopAt          endTime;
        endTime         {t_end};
        deltaT          1e-07;
        writeControl    adjustableRunTime;
        writeInterval   {write_interval};
        purgeWrite      3;
        writeFormat     binary;
        writePrecision  12;
        writeCompression off;
        timeFormat      general;
        timePrecision   10;
        runTimeModifiable false;
        adjustTimeStep  yes;
        maxCo           {max_co};
        maxDeltaT       1;

        """) + functions)

    # ---------------------------------------------------------------- scripts
    solver_line = ('if command -v rhoCentralDyMFoam > /dev/null; then SOLVER=rhoCentralDyMFoam; '
                   'else SOLVER=rhoCentralFoam; fi' if dynamic else "SOLVER=rhoCentralFoam")
    deform = ""
    if abs(zs) > 0:
        deform = textwrap.dedent("""\
            # static heave offset: deform the base mesh (same topology as the z = 0 mesh)
            if [ ! -f constant/polyMesh/.deformed ]; then
                rm -rf 0 1 deform_case
                mkdir -p deform_case/0 deform_case/system deform_case/constant
                cp -r constant/polyMesh deform_case/constant/
                cp deform/dynamicMeshDict deform_case/constant/
                cp deform/pointDisplacement deform_case/0/
                cp deform/controlDict deform_case/system/
                cp system/fvSchemes system/fvSolution deform_case/system/
                moveDynamicMesh -case deform_case > log.deform 2>&1
                cp deform_case/1/polyMesh/points constant/polyMesh/points
                rm -rf deform_case
                touch constant/polyMesh/.deformed
            fi
            """)
    write(os.path.join(out, "Allrun"), textwrap.dedent(f"""\
        #!/bin/bash
        # Run case for the 3D tube-air check. Environment: NP (MPI ranks), MPIRUN.
        cd "$(dirname "$0")" || exit 1
        set -e
        NP=${{NP:-{int(nprocs)}}}
        MPIRUN=${{MPIRUN:-mpirun -np $NP}}
        MESH="${{MESH:-{mesh_rel}}}"
        {solver_line}
        if [ ! -d constant/polyMesh ]; then
            cp -r "$MESH/constant/polyMesh" constant/
        fi
        """) + DECOMPOSE_SH + deform + textwrap.dedent("""\
        rm -rf 0 processor*
        cp -r 0.orig 0
        setFields > log.setFields 2>&1
        if [ "$NP" -gt 1 ]; then
            decompose
            $MPIRUN $SOLVER -parallel > log.$SOLVER 2>&1
        else
            $SOLVER > log.$SOLVER 2>&1
        fi
        """), executable=True)
    write(os.path.join(out, "Allcontinue"), textwrap.dedent(f"""\
        #!/bin/bash
        # Continue a stopped run from its latest written time (parallel runs keep processor*/).
        cd "$(dirname "$0")" || exit 1
        set -e
        NP=${{NP:-{int(nprocs)}}}
        MPIRUN=${{MPIRUN:-mpirun -np $NP}}
        {solver_line}
        if [ "$NP" -gt 1 ]; then
            $MPIRUN $SOLVER -parallel >> log.$SOLVER 2>&1
        else
            $SOLVER >> log.$SOLVER 2>&1
        fi
        """), executable=True)

    meta = dict(kind="run", mesh_case=mesh_abs, mesh=mp, physics=physics, p=p1, V=V, T=T1, zs=zs,
                motion=motion, ref=bool(ref), t_end=t_end, t_avg=list(t_avg), x_shock0=x_shock0,
                leaky_piston=lp, state2=dict(p=p2, T=T2, U=U2), nprocs=nprocs, max_co=max_co,
                limiter=limiter, minmax=bool(minmax),
                probes=dict(n_track=n_track, x_track=xs_track, n_front=n_front, n_gap=len(gap)),
                half_domain=True, force_factor=2.0)
    write(os.path.join(out, "case.json"), json.dumps(meta, indent=2))
    return meta


# =============================================================================
# CLI
# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mesh", help="mesh case (blockMesh + snappyHexMesh)")
    m.add_argument("--level", default="coarse", help="smoke | coarse | medium | fine, or h0 in metres")
    m.add_argument("--out", required=True)
    m.add_argument("--np", type=int, default=1)
    m.add_argument("--x-min", type=float, default=-300.0)
    m.add_argument("--x-max", type=float, default=300.0)
    r = sub.add_parser("run", help="run case on a mesh case")
    r.add_argument("--mesh", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--physics", default="euler", choices=["euler", "laminar"])
    r.add_argument("--p", type=float, default=None, help="tube pressure [Pa] (default 100)")
    r.add_argument("--zs", type=float, default=0.0, help="static heave offset [m]")
    r.add_argument("--motion", default=None, choices=[None, "multisine", "sine"])
    r.add_argument("--freq", type=float, default=10.0)
    r.add_argument("--amp", type=float, default=1.0e-3)
    r.add_argument("--t0", type=float, default=0.25)
    r.add_argument("--ramp", type=float, default=0.1)
    r.add_argument("--ref", action="store_true", help="reference run (z = 0, same mesh motion setup)")
    r.add_argument("--t-end", type=float, default=None)
    r.add_argument("--x-shock0", type=float, default=-25.0)
    r.add_argument("--np", type=int, default=1)
    r.add_argument("--max-co", type=float, default=None,
                   help="Courant limit (default 0.2 for euler, 0.3 for laminar)")
    r.add_argument("--limiter", default=None, choices=["vanLeer", "Minmod", "vanAlbada"],
                   help="reconstruction limiter (default Minmod for euler, vanLeer for laminar)")
    r.add_argument("--V", type=float, default=None, help="pod speed [m/s] (default 300)")
    r.add_argument("--no-minmax", action="store_true",
                   help="leave out the fieldMinMax function object")
    r.add_argument("--pod-wall-moving", default="movingWallVelocity",
                   help="U condition on the heaving pod: movingWallVelocity (all versions) or "
                        "movingWallSlipVelocity (v2006 and later, inviscid)")
    a = ap.parse_args(argv)
    if a.cmd == "mesh":
        lev = a.level if a.level in LEVELS else float(a.level)
        meta = make_mesh_case(a.out, lev, a.np, a.x_min, a.x_max)
        print(json.dumps(meta["blockMesh"]), f"pod volume {meta['pod_volume_m3']:.4f} "
              f"(exact {meta['pod_volume_exact_m3']:.4f}) m^3")
    else:
        mot = motion_spec(a.motion, a.t0, a.ramp, a.freq, a.amp) if a.motion else None
        meta = make_run_case(a.out, a.mesh, a.physics, a.p, a.zs, mot, a.ref, a.t_end, a.x_shock0,
                             a.np, a.max_co, pod_wall_moving=a.pod_wall_moving,
                             limiter=a.limiter, minmax=not a.no_minmax, V=a.V)
        lp = meta["leaky_piston"]
        print(f"{a.out}: t_end {meta['t_end']} s, p2/p1 {lp['p21']:.4f}, shock {lp['Us_rel']:.1f} m/s "
              f"relative to the pod")


if __name__ == "__main__":
    main()
