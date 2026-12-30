# HyperloopVacuum

Code and processed data of the paper

> B.-R. Peng and Y.-G. Wu, *Levitation stability of a hyperloop vehicle in a flexible, partially evacuated tube:
> shell ovalisation and choked-gap aerodynamics* (submitted).

The paper asks what a thin tube wall and the residual air in the tube do to the levitation stability of an
electromagnetically suspended (EMS) vehicle. Both enter one characteristic equation of the controlled vehicle
as transfer functions: the tube wall through the receptance `G(s)` at the crown of a prestressed Sanders shell
under a moving load, the air through the force per unit heave `H(s)`, identified from forced heave of the pod in a
reduced-order model (ROM) of the choked gap flow and in three-dimensional Euler simulations.

## Contents

| Folder | What it holds |
|---|---|
| `code/hyperloop_tube_ems/` | The models: shell guideway, reduced-order air model, stability of the controlled vehicle, one-dimensional gas dynamics |
| `code/` | Analysis scripts that use these models |
| `code/cfd3d/` | Set-up and post-processing of the OpenFOAM runs (rhoCentralFoam), and the exported fields that the figures show |
| `code/gpu/` | GPU flow solver that follows rhoCentralFoam step by step, case generators and the analysis of the 3D runs |
| `manuscript/figure_code/` | Scripts that draw every figure of the paper from the data in this repository |
| `tables/` | Processed tables (csv) |
| `results_raw/` | Processed results: outputs of the ROM, stability maps, results of the 3D runs (csv) and the force histories behind the figures |

The four meshes M1 to M4 of the paper are called `coarse`, `medium`, `h05` and `h035` in the file names.

## Requirements

- Python 3.12 or later with NumPy, SciPy and Matplotlib (`requirements.txt`; developed with Python 3.14,
  NumPy 2.5, SciPy 1.18, Matplotlib 3.11). This is all the figures, the shell model, the ROM and the stability
  analysis need.
- GPU solver: PyTorch with CUDA and an NVIDIA GPU (developed with PyTorch 2.13 on an RTX 5090, 32 GB). The CUDA
  kernels are compiled at run time with the compiler that PyTorch ships.
- Meshes and reference runs: OpenFOAM v2606 (ESI) under Linux or WSL2.
- The figures are set in Times New Roman; without this font Matplotlib falls back to another serif face.

## Reproducing the figures

```
cd manuscript/figure_code
python make_figs.py v2              # Figs 4-7, 9-15 and S2
python make_fig3d.py                # Fig. 1
python make_fig2.py                 # Fig. 2
python make_fig_framework.py        # Fig. 3
python make_fig_flow.py             # Fig. 8
python make_fig_mesh.py             # Fig. S1
python make_graphical_abstract.py
```

The figures are written as PDF and PNG to `manuscript/figures/`, or to the folder named in the environment
variable `HL_OUT_DIR`. All seven commands together take about one minute. `figure_inputs.txt` lists every file
the figure scripts read. `python make_figs.py v2 <name>` draws one figure.

| File | Figure | File | Figure |
|---|---|---|---|
| `fig1_3d_system` | 1 | `fig10_heave_stiffness_origin` | 10 |
| `fig2_schematic` | 2 | `fig11_3d_dynamic_and_speed` | 11 |
| `fig3_framework` | 3 | `fig11b_heave_damping_origin` | 12 |
| `fig4_tube_wave_speeds` | 4 | `fig12_stability_with_air` | 13 |
| `fig5_ems_stability` | 5 | `fig13_coupled_check` | 14 |
| `fig6_static_aero_stiffness` | 6 | `fig14_heave_pitch` | 15 |
| `fig7_rom_dynamic_derivatives` | 7 | `figA1_mesh` | S1 |
| `fig8_flow_field` | 8 | `figB1_rom_verification` | S2 |
| `fig9_pod_surface_pressure` | 9 | `graphical_abstract` | graphical abstract |

## Models

- `aero_rom.py`: Reduced-order model of the air around a pod moving in a tube (pod frame).
- `ems_coupling.py`: EMS vehicle stability with a frequency-dependent aerodynamic transfer function.
- `gasdyn.py`: One-dimensional gas-dynamics relations used to check the tube-air model: isentropic area-Mach relation, the choking (isentropic) limit, the leaky-piston solution for a pod in a tube (normal shock ahead + choked bypass), Fanno flow.
- `run_batches.py`: Batch definitions for the tube-air reduced-order model runs.
- `shell.py`: Steel tube as a Sanders thin cylindrical shell, for the moving-load receptance at the crown (EMS rail position).
- `tube_designer.py`: Proxy tube designer: steel tubes that a designer could plausibly choose for a given diameter and vacuum, using classical external-pressure rules.

## Analysis scripts

Each script states its usage in its first lines.

- `air_coupling_variants.py`: Two checks of the stability analysis with air that need no flow computation.
- `boundary_layer_estimate.py`: Scale of the boundary layer on the pod against the gap, for Section 2.2 of the manuscript.
- `coupled_check.py`: Two-way coupled time-domain check of the transfer-function approach.
- `distributed_load.py`: Guideway receptance and levitation stability when the magnets are spread along the vehicle.
- `external_front_shock.py`: External check: front (precursor) shock of a pod in a tube. Unsteady RANS of Le, Jang, Lee and Ryu, Mathematics 8 (2020) 1973, Fig. 16 (pod 3 m x 43 m, tube 5 or 6 m, 101.325 Pa, 300 K; values read from the published figure by pixel analysis of the markers, calibrated on the axis ticks) against the ...
- `hyperloop_shell_air_stability.py`: Hyperloop tube (shell) effects and residual-air effects on the stability of an electromagnetically suspended (EMS) vehicle -- preliminary model.
- `knudsen_check.py`: Rarefaction check for the air models of the manuscript (Section 2.1, Table 1).
- `rom_leaky_snapshots.py`: ROM comparison run for the 3D cases: pressure snapshots for Figs. 9 and 10 of the manuscript.
- `rom_param_sweep.py`: ROM sweep over blockage ratio and eccentricity (18 Dec 2026).
- `stiffness_regions_speed.py`: Heave stiffness of the 3D runs split by region of the pod, at 100, 200 and 300 m/s (18 Dec 2026).

## Three-dimensional runs

- `code/cfd3d/` sets up the OpenFOAM cases (see its README). `code/cfd3d/exports/` holds what the figures show of
  these runs: the fields on the symmetry plane at 100, 200 and 300 m/s, cuts across the tube and the pressure on
  the pod surface.
- `code/gpu/` is the GPU solver (see its README for the algorithm and its step-by-step check against OpenFOAM).
  The description of every run is in `code/gpu/ref/<mesh>/<case>/case.json`.
- `results_raw/gpu/*.csv` are the results of the 3D runs: static stiffness, lift and drag on the four meshes
  (`levels_static.csv`), dynamic derivatives (`levels_dynamic.csv`, `levels_sine.csv`), stability with the
  calibrated air force (`stability_levels.csv`, `trim_check.csv`), two-way coupled runs (heave:
  `coarse/coupled_analysis.npz`, `medium/coupled_analysis.npz`; heave and pitch: `coupled2_*.csv`), speed
  (`speed_sweep.csv`, `speed_dyn.csv`), blockage ratio and eccentricity (`beta_sweep.csv`), heave and pitch
  (`pitch_*.csv`), the force in strips of the pod (`sections_*.csv`), the limiter and time-step checks
  (`limiter_levels.csv`, `limiter_stability.csv`, `courant_check.csv`), wall friction (`wallfric_levels.csv`)
  and further checks with laminar terms (`laminar_*.csv`, `friction_*.csv`, `damping_moments.csv`).
- The force histories of the runs that the figures read are in `results_raw/gpu/coarse/` and
  `results_raw/gpu/medium/`. The meshes (3 GB), the raw fields and checkpoints (23 GB) and the force histories of
  the other runs (2.6 GB) are not part of the repository; the meshes are regenerated by the scripts, and the force
  histories are available from the authors on request.

## Licence

The code is under the MIT licence (`LICENSE`), the data under CC BY 4.0 (`LICENSE-DATA.md`, which says which files
are data). Please cite the paper when you use either.

## Data formats

`.csv` files have a header line. `.npz` files are NumPy archives. `.pkl` files are Python pickles of dictionaries
and NumPy arrays written by the scripts of this repository; `results_raw/figcache/` holds intermediate results of
the figure scripts (a file that is deleted is computed again, which takes up to ten minutes for the stability
maps).
