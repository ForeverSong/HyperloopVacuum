"""Readers for OpenFOAM polyMesh and field files (binary, label = 32 bit, scalar = 64 bit).

Only what the GPU solver needs: points, faces (faceCompactList), owner, neighbour, boundary,
and the internal field of a volScalarField or volVectorField.
"""
import os
import re

import numpy as np

_LIST = re.compile(rb"(\d+)\s*\(")


def _load(path):
    with open(path, "rb") as f:
        buf = f.read()
    i = buf.find(b"FoamFile")
    j = buf.find(b"}", i) + 1
    head = buf[i:j].decode("latin-1")
    return buf, j, head


def _check_binary(head, path):
    if "binary" not in head:
        raise ValueError(f"{path}: ascii files are not supported, write the mesh in binary")
    m = re.search(r'arch\s+"([^"]*)"', head)
    if m and ("label=32" not in m.group(1) or "scalar=64" not in m.group(1)):
        raise ValueError(f"{path}: unsupported arch {m.group(1)}")


def _blist(buf, pos, dtype, ncomp=1):
    m = _LIST.search(buf, pos)
    n = int(m.group(1))
    start = m.end()
    a = np.frombuffer(buf, dtype=dtype, count=n * ncomp, offset=start)
    end = start + a.nbytes
    if buf[end:end + 1] != b")":
        raise ValueError("list does not end where expected")
    return (a.reshape(n, ncomp) if ncomp > 1 else a), end + 1


def read_points(path):
    buf, pos, head = _load(path)
    _check_binary(head, path)
    return _blist(buf, pos, "<f8", 3)[0].copy()


def read_labels(path):
    buf, pos, head = _load(path)
    _check_binary(head, path)
    return _blist(buf, pos, "<i4")[0].astype(np.int64)


def read_faces(path):
    """Offsets (nFaces + 1) and the point labels of all faces, one after another."""
    buf, pos, head = _load(path)
    _check_binary(head, path)
    if "faceCompactList" not in head:
        raise ValueError(f"{path}: expected a faceCompactList")
    offs, pos = _blist(buf, pos, "<i4")
    labs, _ = _blist(buf, pos, "<i4")
    return offs.astype(np.int64), labs.astype(np.int64)


def read_boundary(path):
    txt = open(path, "r", encoding="latin-1").read()
    txt = txt[txt.find("}", txt.find("FoamFile")) + 1:]
    out = []
    for m in re.finditer(r"(\w+)\s*\{([^}]*)\}", txt):
        body = m.group(2)
        g = lambda key: re.search(rf"{key}\s+([^;]+);", body).group(1).strip()
        out.append(dict(name=m.group(1), type=g("type"), nFaces=int(g("nFaces")), startFace=int(g("startFace"))))
    return out


def read_internal_field(path, ncomp=1):
    buf, pos, head = _load(path)
    i = buf.find(b"internalField", pos)
    line = buf[i:buf.find(b"\n", i)]
    if b"nonuniform" not in line:
        vals = [float(v) for v in re.findall(rb"[-+0-9.eE]+", line.split(b"uniform")[1])]
        return np.array(vals if ncomp > 1 else vals[0])
    _check_binary(head, path)
    return _blist(buf, i, "<f8", ncomp)[0].copy()


def read_patch_field(path, patch, ncomp=1):
    """Values of a field on one boundary patch (None if the patch entry has no value)."""
    buf, pos, head = _load(path)
    i = buf.find(b"boundaryField", pos)
    m = re.compile(rb"\n\s*" + patch.encode() + rb"\s*\{").search(buf, i)
    j = buf.find(b"value", m.end())
    k = buf.find(b"type", m.end())
    nxt = re.compile(rb"\n\s*\w+\s*\n\s*\{").search(buf, m.end())
    if j < 0 or (nxt and j > nxt.start()):
        return None
    line = buf[j:buf.find(b"\n", j)]
    if b"nonuniform" not in line:
        vals = [float(v) for v in re.findall(rb"[-+0-9.eE]+", line.split(b"uniform")[1])]
        return np.array(vals if ncomp > 1 else vals[0])
    return _blist(buf, j, "<f8", ncomp)[0].copy()


def read_mesh(folder, points="points"):
    """Dictionary with the raw mesh arrays of an OpenFOAM polyMesh folder."""
    offs, labs = read_faces(os.path.join(folder, "faces"))
    return dict(points=read_points(os.path.join(folder, points)), face_offsets=offs, face_labels=labs,
                owner=read_labels(os.path.join(folder, "owner")), neighbour=read_labels(os.path.join(folder, "neighbour")),
                boundary=read_boundary(os.path.join(folder, "boundary")))


def read_forces(path):
    """force.dat of the forces function object: time, total force (3), pressure (3), viscous (3)."""
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            rows.append([float(v) for v in line.replace("(", " ").replace(")", " ").split()])
    a = np.array(rows)
    return a[:, 0], a[:, 1:4]


def read_probes(path):
    """Probe locations (n, 3), times and values (n_t, n) of a probes file."""
    locs, rows = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                m = re.match(r"#\s*Probe\s+\d+\s*\(([^)]*)\)", line)
                if m:
                    locs.append([float(v) for v in m.group(1).split()])
            elif line.strip():
                rows.append([float(v) for v in line.split()])
    n = min(len(r) for r in rows)
    a = np.array([r[:n] for r in rows])
    return np.array(locs), a[:, 0], a[:, 1:]
