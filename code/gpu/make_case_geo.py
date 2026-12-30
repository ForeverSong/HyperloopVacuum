"""code/cfd3d/make_case.py for a pod of another blockage ratio and eccentricity.

  python code/gpu/make_case_geo.py BETA E0 <arguments of make_case.py>

BETA: blockage ratio (pod radius = R sqrt(BETA)); E0: height of the pod axis above the tube axis [m].
Everything else (tube radius, pod length, nose and tail, meshing rules) is that of make_case.py.
The geometry is stored in the case.json of the mesh case, from which the run cases take it.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cfd3d"))
import make_case as mc                           # noqa: E402

mc.GEO.update(beta=float(sys.argv[1]), e0=float(sys.argv[2]))
mc.main(sys.argv[3:])
