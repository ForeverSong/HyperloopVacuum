# GPU Euler solver (same algorithm as rhoCentralFoam)

Explicit finite-volume Euler solver (double precision) that runs the 3D cases of `code/cfd3d` on the
GPU. It reads the OpenFOAM polyMesh and follows rhoCentralFoam (ESI v2606) for inviscid flow step by
step, static and with the heaving pod (moving mesh), so that its results can be checked against the
existing OpenFOAM runs and then used for runs that are too long for the CPU.

Two implementations of the same algorithm:

- PyTorch tensor operations (`euler_gpu.py`), the reference, written first;
- CUDA kernels (`euler_kernels.py`), the default: gradients, face fluxes, cell update, mesh geometry
  and swept volumes are one kernel each, compiled at run time with the NVRTC compiler that PyTorch
  ships (`cuda_rt.py`); nothing else has to be installed. On Windows the cost of a time step in
  PyTorch is mostly the fixed cost of its about 200 GPU calls, not the arithmetic, so the kernels
  are 5 times faster on the coarse mesh.

Set `HL_BACKEND=torch` to run the PyTorch version.

## Files

- `foam_io.py`: readers for binary polyMesh files, field files (internal and patch values), `force.dat`, probes.
- `euler_gpu.py`: `Mesh` (geometry as OpenFOAM's primitiveMesh computes it, swept volumes) and `EulerSolver`.
- `euler_kernels.py`, `cuda_rt.py`, `backend.py`: the kernel version (`MeshK`, `EulerSolverK`), the run-time
  compiler and launcher, the switch between the two versions.
- `run_static.py`, `run_dynamic.py`: static-offset run; forced-heave run or its reference run without motion
  (checkpoint every 0.05 s, an interrupted run continues).
- `run_queue.py`: runs a list of cases one after another, skipping finished ones.
- `compare_steps.py`, `compare_steps_dyn.py`: first time steps against OpenFOAM, cell by cell (static; moving mesh).
- `compare_openfoam.py`: force histories and the static pair (K/p, lift, drag, shock, pressure field).
- `compare_dynamic.py`: dynamic derivatives K(f), C(f) from the forced-heave pair, against OpenFOAM.
- `summary_levels.py`: mesh-convergence tables over all levels that have results.
- `fetch_ref.sh`, `fetch_ref_dyn.sh`: copy a mesh and the OpenFOAM reference results from `~/hl3d` to `ref/<level>/` (read only).
- `of_steps.sh`, `of_steps_dyn.sh`: run the first steps of an OpenFOAM case in `/tmp/gpuverify` with every step written.
- `make_level.sh`: a new mesh level with the OpenFOAM tools and settings of `code/cfd3d/make_case.py`
  (blockMesh, snappyHexMesh, the +5 and -5 mm deformed point fields, case descriptions), in `~/hl3d_gpu/<name>`.
- `profile_step.py`, `kt_bench.py`: timings.

`ref/` holds copies of meshes and OpenFOAM results (about 3 GB for the four levels). They are regenerated
with the shell scripts and are not part of this repository; only the description of every run
(`ref/<level>/<case>/case.json`) is. Shell scripts that
call mpirun must be run from a file, not piped in, because mpirun reads standard input.

## Run

```
wsl -e bash -lc "tr -d '\r' < code/gpu/fetch_ref.sh | bash -s coarse"
wsl -e bash -lc "tr -d '\r' < code/gpu/fetch_ref_dyn.sh | bash -s coarse"
wsl -e bash -lc "tr -d '\r' < code/gpu/of_steps.sh | bash -s coarse euler_zp5 9e-6 '1 2 3 5 10 15'"
wsl -e bash -lc "tr -d '\r' < code/gpu/of_steps_dyn.sh | bash -s coarse 4.9e-5 '1 2 3 5 8 12 16 20 25'"
python code/gpu/compare_steps.py coarse euler_zp5
python code/gpu/compare_steps_dyn.py coarse
python code/gpu/run_queue.py static:coarse:euler_zp5 static:coarse:euler_zm5 dynamic:coarse:euler_ref dynamic:coarse:euler_osc
python code/gpu/compare_openfoam.py static coarse
python code/gpu/compare_dynamic.py coarse
python code/gpu/summary_levels.py
```

New level (here h0 = 0.05 m, named h05):

```
wsl -e bash -lc "tr -d '\r' < code/gpu/make_level.sh > /tmp/make_level.sh && bash /tmp/make_level.sh h05 0.05 < /dev/null"
```

Results go to `results_raw/gpu/<level>/<case>/` (`forces.npz`, `probes.npz`, `p_<time>.npy`, `run.json`, `state.npz`).

## What had to match OpenFOAM

The scheme itself (Kurganov flux, Minmod and MinmodV reconstruction with Gauss linear gradients,
explicit Euler step, Courant-number time step) agreed with OpenFOAM to round-off after the first
step once two constants were set as OpenFOAM has them. From the second step on, details of the
order in which OpenFOAM renews boundary values and sets the time step mattered. All were found by
comparing fields and face fluxes of the first steps (`compare_steps.py`):

1. Gas constant. OpenFOAM (ESI) takes the universal gas constant as NA k with NA = 6.0221417930e23
   and k = 1.38065e-23, i.e. 8314.4700665 J/(kmol K), and the case files give the molar mass and
   Cp with 8 digits. This makes R = 287.0502554 J/(kg K) and gamma = 1.4000005.
2. Initial state. `setFieldsDict` holds the shocked state with 10 significant digits.
3. Time step. `Time::adjustDeltaT` rounds the number of steps to the next write time to the nearest
   integer (older versions rounded up).
4. Boundary value of rho U. rhoCentralFoam sets it after the momentum step as (boundary density) x
   (new boundary velocity); on walls, inlet and outlet the boundary density is then still that of
   the step before, on the symmetry plane it is already the new one.
5. Outlet temperature. For the thermo package a mixed condition (inletOutlet) fixes the value, so
   the boundary temperature at the outlet is the cell temperature of the step before.
6. Order of the time-step control. rhoCentralFoam (since the dynamic-mesh version was merged) sets
   the time step at the top of the loop from the Courant number of the step before, and then
   computes the Courant number of the new step with the new time step.

With these, p, T, rho and U of all 384,284 cells of the coarse +5 mm case agree with OpenFOAM to
1e-15 after 1 step and 2e-15 (kernels) or 2e-14 (PyTorch) after 15 steps, relative to the largest
value of each field, and the time steps and Courant numbers agree with the log of the OpenFOAM
production run to the 12 digits printed there.

## Moving mesh

As in rhoCentralFoam with a dynamic mesh: after the time step is set the mesh is moved, the fluxes
are computed on the new geometry relative to the mesh flux, the pressure work is added with the
absolute flux, and the Euler step uses the old and the new cell volumes. The pod wall has the
movingWallVelocity condition of the OpenFOAM cases (boundary velocity = wall velocity, from the
motion of the face centres and the mesh flux).

- Mesh flux: OpenFOAM's `face::sweptVol` splits a face into triangles about its centre, and
  `triangle::sweptVol` averages the two ways of cutting the prism between the old and the new
  triangle. This equals (mean vertex displacement) . [(N0 + N1)/4 - Q/12], with N0, N1 twice the area
  vectors of the two triangles and Q the cross product of the displacements of two edges; the
  solver uses this form (agreement with the six-term formula to round-off). With OpenFOAM's cell
  volumes the swept volumes satisfy the geometric conservation law to 2e-13 of the cell volume.
- Check (`compare_steps_dyn.py`): OpenFOAM moves the pod with a test motion (10, 2.5, -5, 5, 0 m/s
  in turn) for 25 steps and writes the mesh points of every step; the GPU solver takes the same
  points. p, T, rho and U agree to 1e-13 to 8e-13, the mesh flux to 1e-8 (round-off of displacements
  of 1e-6 m on coordinates of 20 m), the wall velocity on the pod to 1e-8.
- Production runs: the points are points0 + z(t) W, with W the displacement field per unit heave from
  the two statically deformed meshes, (points(+5 mm) - points(-5 mm)) / 10 mm, and z(t) the table
  `heaveMotion` of the OpenFOAM case (linear interpolation). OpenFOAM solves the mesh-motion
  equation at every step instead, which gives nearly but not exactly the same interior points.
  While the pod has not started to move nothing is recomputed.

## Speed (RTX 5090, kernels, one run at a time)

| Mesh | Cells | Static, ms per step | Million cell-steps/s | Moving, ms per step |
|---|---|---|---|---|
| coarse, h0 = 0.10 m | 384,284 | 1.9 | 200 | 3.9 |
| medium, 0.07 m | 1,010,683 | 3.7 | 275 | 8.1 |
| h05, 0.05 m | 2,555,075 | 7.6 | 336 | 18.4 |
| h035, 0.035 m | 7,003,955 | 19.2 | 365 | 48.1 |

Coarse mesh, whole runs: static case 4.7 min (OpenFOAM on 16 ranks 3.75 h), reference run 8.1 min
and forced-heave run 14.5 min (OpenFOAM 16 to 17.5 h each). OpenFOAM on this machine is limited by
the memory bandwidth (16 ranks are 3.5 times faster than 1).

## Mesh levels

`coarse`, `medium`, `h05` and `h035` are the meshes M1 to M4 of the paper (h0 = 0.10, 0.07, 0.05 and 0.035 m;
0.38, 1.01, 2.56 and 7.00 million cells). Further levels are variants of these: other blockage ratios (`b03_*`,
`b04_*`, `b06_*`), eccentricities (`e000_*`, `e069_*`, `e200_*`) and thinner cells on the pod (`cw1`, `cw2`).

## Results

Tables of the results are in `results_raw/gpu/*.csv` (see the README at the top of the repository).

## All scripts

- `backend.py`: Which implementation to use: the CUDA kernels (default) or plain PyTorch.
- `beta_sweep.py`: 3D air derivatives at other blockage ratios (GPU runs of the levels b03_c ... b06_m) against the inviscid ROM of the same geometry, and the stable gain range with the ROM tables calibrated by them.
- `compare_coupled.py`: Two-way coupled 3D runs (run_coupled.py) against the roots of the characteristic function chi(s) with the transfer function H(s) identified from the forced-heave runs of the same mesh.
- `compare_coupled2.py`: Two-way coupled 3D runs with heave and pitch (run_2dof.coupled, cases c2_*) against the roots of the heave-pitch determinant with the 2 x 2 air transfer matrix of the same mesh (pitch_levels.modes).
- `compare_dynamic.py`: Dynamic heave derivatives K(f), C(f) from the forced-heave pair (osc - ref), GPU against OpenFOAM.
- `compare_laminar.py`: Laminar static pair of the GPU solver (lam_zp5, lam_zm5) against OpenFOAM (lamM_zp5, lamM_zm5).
- `compare_openfoam.py`: Compare GPU runs with the OpenFOAM reference of the same case (code/gpu/ref/<level>/<case>/).
- `compare_steps.py`: Cell-by-cell comparison of the first time steps with OpenFOAM (fields exported by of_steps.sh).
- `compare_steps_dyn.py`: Moving-mesh part of the GPU solver against OpenFOAM, step by step.
- `compare_steps_ns.py`: Cell-by-cell comparison of the first time steps of the laminar solver (ns_gpu.py) with OpenFOAM.
- `courant_check.py`: Time-step check: stiffness and damping at 8.86 Hz with the Courant number of the production runs (0.2) and with smaller ones on the same mesh (cases of make_courant_cases.py), against the sequence of meshes.
- `cuda_rt.py`: Compile CUDA kernels at run time and launch them on PyTorch tensors, with what PyTorch ships: the NVRTC compiler in torch/lib and the CUDA driver (nvcuda.dll / libcuda.so). No other package.
- `damping_moments.py`: Where along the pod the heave damping acts, and where its mesh-dependent part acts, from the force and the pitching moment of the forced-heave runs with the moment recorded (p2_heave, p2_pitch; results of pitch_levels.py in results_raw/gpu/pitch_<level>.csv). No new runs.
- `euler_gpu.py`: Explicit finite-volume Euler solver on the GPU, with the algorithm of OpenFOAM's rhoCentralFoam for inviscid flow, on the same polyhedral meshes (owner/neighbour addressing).
- `euler_kernels.py`: The time step of euler_gpu.EulerSolver as four CUDA kernels (compiled at run time, cuda_rt.py).
- `fetch_ref.sh`: Copy the mesh of one level and the OpenFOAM reference results of the static Euler pair from ~/hl3d (read only) to code/gpu/ref/<level>/ on the Windows side. Run from the project root:  wsl -e bash -lc "tr -d '\r' < code/gpu/fetch_ref.sh | bash -s coarse"
- `fetch_ref_dyn.sh`: Copy the OpenFOAM reference of the forced-heave pair of one level (motion table, case.json, forces) from ~/hl3d (read only) to code/gpu/ref/<level>/. Run from the project root:  wsl -e bash -lc "tr -d '\r' < code/gpu/fetch_ref_dyn.sh | bash -s coarse"
- `fetch_ref_laminar.sh`: Copy the OpenFOAM results of the laminar static pair (lamM_zp5, lamM_zm5: laminar, Minmod, Courant 0.2) to code/gpu/ref/<level>/. The source cases in ~/hl3d are only read. bash code/gpu/fetch_ref_laminar.sh [level]
- `foam_io.py`: Readers for OpenFOAM polyMesh and field files (binary, label = 32 bit, scalar = 64 bit).
- `friction_levels.py`: Heave stiffness and damping at 8.86 Hz against the size of the wall friction: the laminar forced-heave pairs with the viscosity scaled (make_friction_cases.py), the unscaled laminar pair and the Euler pair of the same mesh and motion.
- `friction_nine.py`: Heave derivatives at the nine frequencies with wall friction, against the Euler pair of the same mesh, and what the ratios would do to the stable range of the control gain.
- `friction_paper.py`: Flat-plate shear drag of the pod, and the numbers of the runs with a scaled viscosity.
- `friction_test.py`: Checks of wall_friction.py.
- `gap_profile.py`: Pressure on the pod along its length, at the top and at the bottom, from the pressure fields that the static runs store every 0.05 s (p_<time>.npy): two cases of one level side by side, e.g. Euler and laminar.
- `kt_bench.py`: Throughput test: face-based Kurganov-Tadmor Euler update (minmod reconstruction, explicit Euler step), the operations of rhoCentralFoam for inviscid flow, on a hex grid with unstructured (owner/neighbour) addressing. Not a flow solution of the pod; it only measures cell-steps per second on this GPU.
- `laminar_dyn.py`: Stiffness and damping at 8.86 Hz from the laminar forced-heave pair (lam_sine - lam_ref), next to the Euler pair of the same mesh and the same motion (sineb_osc - euler_ref; sinea_osc where there is no sineb_osc).
- `limiter_levels.py`: Limiter check: the static pair and the long forced-heave pair with vanLeer (cases vl_*, see make_limiter_cases.py) against the same runs with Minmod (cases euler_*), level by level.
- `limiter_ref_noise.py`: Steadiness of the stationary-pod lift with each limiter, per level, and the single-sine cases that exist.
- `limiter_stability.py`: What the limiter check means for the stable gain range at 1 atm (calibration of the manuscript, stability_levels.py), level by level:
- `make_case_geo.py`: Code/cfd3d/make_case.py for a pod of another blockage ratio and eccentricity.
- `make_courant_cases.py`: Cases for the time-step check: the reference run and the single sine at 8.86 Hz of a level, repeated with a smaller Courant number (Minmod, everything else unchanged).
- `make_e069_levels.sh`: E0 = 0.069 m at beta = 0.5 (the middle eccentricity row of Table 8), coarse and medium rules
- `make_friction_cases.py`: Laminar forced-heave pairs with the viscosity scaled, to see how the heave derivatives respond to the size of the wall friction (see README, "Laminar forced heave": on these meshes the wall shear of the laminar runs is mu U / d_1 with the velocity of the first cell close to that of the core, so the ...
- `make_laminar_cases.py`: Laminar cases for the GPU solver (ns_gpu.py), as the laminar OpenFOAM cases of code/cfd3d/make_case.py with the limiter and Courant number of the Euler runs (Minmod, 0.2): 100 Pa, 300 m/s, Sutherland viscosity, no-slip pod, tube wall moving at V, adiabatic walls.
- `make_level.sh`: A new mesh level for the GPU solver, made with the same OpenFOAM tools and settings as the levels in ~/hl3d (code/cfd3d/make_case.py): blockMesh + snappyHexMesh, the two statically deformed point fields (+5 and -5 mm, moveDynamicMesh) and the case descriptions of the static and forced-heave runs. ...
- `make_limiter_cases.py`: Cases for the limiter check: the static pair and the long forced-heave pair of a level, repeated with the vanLeer limiter (vanLeer for rho and the T-fields, vanLeerV for rhoU) instead of Minmod.
- `make_long_cases.py`: Longer forced-heave runs: <case>_long continues a finished forced-heave or reference run to T_END.
- `make_section_cases.py`: Cases for the question where the heave damping arises: the single sine at 8.86 Hz and its reference run, with the force recorded in strips and sectors (run_sections.py).
- `make_sine_cases.sh`: Case descriptions of single-frequency forced-heave runs on an existing level (amplitude check): the pod heaves at one frequency with a given amplitude; the reference run is euler_ref of the level. Run from the project root: wsl -e bash -lc "tr -d '\r' < code/gpu/make_sine_cases.sh > /tmp/msine.sh ...
- `make_speed_cases.sh`: Case descriptions of the static pair (+5 / -5 mm) at other pod speeds, for a level that exists in code/gpu/ref/<level>/ (mesh and deformed point fields are reused; only case.json and controlDict are made, with make_case.py). The 100 m/s case is not choked and runs to 1.1 s (window 0.7-1.1 s). The ...
- `make_speed_dyn_cases.sh`: Case descriptions of the forced-heave pair (nine sines, as euler_osc / euler_ref) at other pod speeds, for a level that exists in code/gpu/ref/<level>/ (mesh and deformed point fields are reused; only case.json, controlDict and the heave table are made, with make_case.py). Each item is speed:t_end. ...
- `make_static_long.py`: Longer version of a static-offset case: <case>_long with a later end time and averaging window.
- `make_sweep_levels.sh`: Meshes and case descriptions for the 3D sweep of 22 Dec 2026 (no flow solver is run): - blockage ratios 0.3, 0.4, 0.6 with the top gap kept at 0.2 m (e0 = R - R sqrt(beta) - 0.2, as code/rom_param_sweep.py), on the coarse (h0 = 0.10 m) and medium (0.07 m) mesh rules; - static pairs at 100, 150, ...
- `make_wall_cases.py`: Cases for a level with thinner cells on the pod (make_wall_level.sh), copied from the level it was made from.
- `make_wall_level.sh`: A mesh level with thinner cells on the pod: the cells next to the patch "pod" of an existing level are split PASSES times with OpenFOAM's refineWallLayer (each pass cuts the edges that leave the wall at FRACTION of their length, so three passes at 0.5 turn one cell of thickness h into h/8, h/8, ...
- `make_wallfric_cases.py`: Cases with the wall-friction law (wall_friction.py): the Euler cases of a level with a "wall_friction" block, i.e. slip walls plus the wall shear of the reduced-order model's closure as a source.
- `make_wave3_levels.sh`: Meshes and case descriptions of the third wave of GPU runs (24 Dec 2026); no flow solver is run. - eccentricity at beta = 0.5: e0 = 0 and 0.20 m (rows of Table 7 of the manuscript; the base case has e0 = 0.138 m, top gap 0.2 m), on the coarse (h0 = 0.10 m) and medium (0.07 m) mesh rules: levels ...
- `ns_gpu.py`: Laminar Navier-Stokes terms of rhoCentralFoam on top of the Euler solver (PyTorch version, euler_gpu.py).
- `ns_kernels.py`: The time step of ns_gpu.NSSolver (laminar terms of rhoCentralFoam) as CUDA kernels.
- `ns_test.py`: Checks of the laminar solver ns_gpu.py that need no OpenFOAM run.
- `ns_test_k.py`: Kernel version of the laminar solver (ns_kernels.NSSolverK) against the PyTorch version (ns_gpu.NSSolver).
- `of_steps.sh`: First time steps of an OpenFOAM case with every step written, for a cell-by-cell comparison with the GPU solver. Works on a copy in /tmp/gpuverify; ~/hl3d is only read. Run from the project root: wsl -e bash -lc "tr -d '\r' < code/gpu/of_steps.sh | bash -s coarse euler_zp5 9e-6 '1 2 5 10 15'" With ...
- `of_steps_dyn.sh`: First time steps of the forced-heave OpenFOAM case with a test motion that starts at t = 0, every step written with the mesh points, the mesh flux and the conserved fields. For the step-by-step check of the moving-mesh part of the GPU solver. Works on a copy in /tmp/gpuverify; ~/hl3d is only read. ...
- `pitch_cases.py`: Case descriptions of the heave-pitch runs of one mesh level (run_2dof.py; no flow solver is run here).
- `pitch_levels.py`: Heave-pitch check: the 2 x 2 air transfer matrix from the runs of run_2dof.py and the stability of a vehicle with heave and pitch.
- `profile_step.py`: Time per step of the GPU solver, static and with mesh motion, and where it goes.
- `run_2dof.py`: Prescribed heave or pitch of the pod with the vertical force and the pitching moment recorded: the runs behind the 2 x 2 air transfer matrix of the heave-pitch check (pitch_cases.py, pitch_levels.py).
- `run_check.py`: End-of-run check of a dynamic GPU run (reference run of a forced-heave pair): force history of the pod in consecutive windows, and the section-mean flow along the tube from the last checkpoint (state.npz). What to look for: lift and drag of the fixed pod constant to the end of the run; flow behind ...
- `run_coupled.py`: Two-way coupled 3D run: the flow and the controlled vehicle are integrated together.
- `run_dynamic.py`: Forced-heave run (or its reference run without motion) on the GPU, set up as the OpenFOAM case.
- `run_queue.py`: Run GPU cases one after another. Cases that are finished (run.json present) are skipped, and an interrupted case continues from its checkpoint where it has one, so the queue can be restarted.
- `run_sections.py`: Forced heave (or its reference run) with the vertical force recorded in strips along the pod and sectors round it, on the pod and on the tube wall, and with the pressure across the gap on a few lines.
- `run_static.py`: Static-offset Euler run on the GPU, set up as the OpenFOAM case of the same name.
- `sections_levels.py`: Where the heave stiffness and damping at 8.86 Hz arise on the pod, level by level, from the runs with the force in strips and sectors (run_sections.py; cases sec_ref and sec_sine of make_section_cases.py).
- `sine_levels.py`: Stiffness and damping at the frequency of the vehicle mode from single-frequency forced heave (cases sinea_osc: 8.86 Hz, 0.35 mm; reference run euler_ref of the level), per mesh level, with the observed order and the extrapolated value when three levels are present, against the value that the ...
- `speed_dyn.py`: Dynamic air derivatives and the stable gain range at other pod speeds (base geometry).
- `speed_sweep.py`: Static heave stiffness against speed from the GPU runs (cases v<V>_zp5 / v<V>_zm5 of make_speed_cases.sh), with the ROM values of tables/aero_stiffness_vs_speed.csv and the OpenFOAM values of results_3d.txt.
- `stability_checks.py`: Robustness checks of Section 5.2 of the manuscript with the 3D derivatives of one GPU level.
- `stability_levels.py`: Effect of the mesh level of the 3D air derivatives on the stable range of the proportional gain.
- `start_queue.bat`: Start (or restart) the GPU queue as a process of its own: double-click this file. The cases are listed in results_raw\gpu\queue.txt. Finished cases are skipped and an interrupted case continues from its checkpoint, so it is safe to run this again after a stop. It refuses to start while a queue is ...
- `summary_levels.py`: Mesh-convergence summary of the GPU runs: static pair and forced-heave pair of every level present.
- `surface_levels.py`: Pressure on the pod surface from the static pairs of the GPU runs, at every stored time.
- `trim_check.py`: Stable Kp range when the magnet is re-trimmed for the static lift of the air.
- `wall_friction.py`: Wall friction for the Euler solver, with the friction closure of the reduced-order model.
- `wall_term_scaling.py`: Does the mesh-dependent part of the heave damping scale as a wall term rho a w h/(2H) summed over the pod? dC/p = kappa * (gamma/a) * d(h_s/2) * L_gap * r_p * oint cos^2(psi)/H(psi) dpsi, with kappa of order one. Geometries and dampings at 10 Hz from results_raw/gpu/beta_sweep.csv.
- `wallfric_levels.py`: Heave derivatives of the runs with the wall-friction law (wall_friction.py, cases of make_wallfric_cases.py) against the Euler runs of the same mesh and motion.
