# OpenFOAM set-up of the three-dimensional runs

OpenFOAM v2606 (ESI), solver rhoCentralFoam (central scheme of Kurganov and Tadmor), Minmod limiter, Courant number
at most 0.2. The domain is the half tube y >= 0 with a symmetry plane, in the frame of the pod with the inflow in
+x. Tube wall and pod are rigid slip walls. Static offsets of the pod and forced heave deform the mesh
(displacementLaplacian with inverse-distance diffusivity about the pod).

The background mesh (blockMesh) has a uniform cell size h0 for -6 <= x <= 26 m and is graded to 1 m towards both
ends; snappyHexMesh refines a box from x = -1.5 to 21.5 m to h0/2. The four meshes of the paper have h0 = 0.10,
0.07, 0.05 and 0.035 m (0.38, 1.01, 2.56 and 7.00 million cells; M1 to M4, here `coarse`, `medium`, `h05`,
`h035`).

## Files

- `make_case.py`: writes the OpenFOAM cases (mesh, initial state with the shock ahead of the pod, boundary
  conditions, mesh motion).
- `run_matrix.py`: writes the set of cases of one mesh level, e.g. `python3 run_matrix.py --level coarse --np 16 --root cases`.
- `5_rerun_euler.sh`: runs the three static Euler cases of the coarse set (`euler_z0`, `euler_zp5`, `euler_zm5`).
- `6_queue.sh`, `queue_tool.py`: work through a list of cases (`queue.txt`), one run at a time, and collect the results.
- `post3d.py`, `test_post3d.py`: forces and probes of the runs, compared with the reduced-order model; a test of
  this post-processing on synthetic output with known answers.
- `7_export_mesh.sh`: exports the meshes for the mesh figure.
- `8_export_fields.sh`: exports the flow fields of finished runs for the contour figures.
- `rom_reference_Kt.csv`: stiffness and damping of the reduced-order model for the comparison in `post3d.py`.
- `results_3d.txt`: summary of the OpenFOAM runs (forces, stiffness, shock speed and pressure ahead of the pod).
- `exports/fields/<mesh>_<case>/`: fields on the symmetry plane (`symmetry_<step>.vtk`) and cuts across the tube
  (`cuts/<time>/p_x<position>.raw`, `U_x<position>.raw`), written by `8_export_fields.sh`.
- `exports/surface_<mesh>_<case>.npz`: pressure on the pod surface.

The shell scripts run inside Linux or WSL2 and must be started from a file, not piped in, because mpirun reads
standard input.
