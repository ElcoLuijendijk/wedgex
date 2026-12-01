# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Wedgex is a research code (published on Zenodo, doi 10.5281/zenodo.4571576) that provides an analytical solution for steady-state deformation and exhumation of an orogenic wedge (transport along a basal detachment, uniform internal compression, basal and frontal accretion). Modelled rock particle trajectories are combined with a thermal model and thermochronometer models to predict cooling ages, which are compared to and calibrated against measured thermochronology data. The default setup is the Kuru Chu cross-section in the Bhutan Himalaya (Long et al. 2012, Coutand et al. 2014, McQuarrie and Ehlers 2015).

## Running

There is no build system or package config. Everything is run from the repository root, because modules are imported as `lib.<module>`.

- Main workflow: `jupyter notebook wedgex.ipynb` (forward model, figures, optional calibration).
- Calibration as a script (long running, previously run with `nohup`): `python wedgex_calibrate.py`. This file is generated from `wedgex_calibrate.ipynb`: edit the notebook only, then regenerate the script with `jupyter nbconvert --to script wedgex_calibrate.ipynb`. Results are written to `data/calibrated_parameters_<section>_<metric>_<date>.csv/.pck`, plus `..._all_starting_points.csv` with the result of each starting point. Environment variables select the cross-section (`WEDGEX_XSECTION`, default `kuru_chu`), the misfit metric (`WEDGEX_CALIBRATION_METRIC`, `RMSE` or error-weighted `chisq`) and the number of parallel calibrations (`WEDGEX_N_JOBS`, default 4). Each parallel calibration needs about 1.3 GB of memory, so run at most 4 to 6 at the same time on a 16 GB machine.
- Model validation (analytical vs numerical particle tracking, error of the simplified solution): `model_validation/wedgex_validation.ipynb`.
- Symbolic derivation (SymPy) of the velocity field and particle trajectories with checks of volume conservation, boundary conditions, the trajectory equations of the manuscript and agreement with `lib/wedgeqs.py`: `model_validation/wedgex_derivation.ipynb`. Run it from the `model_validation` directory. It also documents why the velocity field of the Solid Earth version was not volume conserving.
- Tests: `python -m pytest tests` (about 10 s, no FiPy needed). `tests/test_wedgeqs.py` automates the validation in section 4 of the manuscript: the analytical particle depths must match numerical particle tracking within 0.15 percent (manuscript reports max 0.12 percent) for parameter sets 1 and 2. Run a single case with `python -m pytest tests -k parameter_set_2`. Keep tests minimal, and do not add tests for the thermochron code.
- Minimal example, needs only numpy and matplotlib (no FiPy or gmsh): `python minimal_example.py`.

Dependencies: numpy, scipy, pandas, matplotlib, scikit-learn, astropy (units), plus FiPy and gmsh for the numerical heat flow model. The full environment is `fipy_environment/wedgex-environment.yml` (`conda env create -f fipy_environment/wedgex-environment.yml`, env name `fipy-wedgex`). FiPy calls the first `gmsh` on PATH and an old Gmsh 3.0.5 in `/usr/local/bin` produces no mesh cells, so when running outside an activated env put the env's `bin` directory (`$(conda info --base)/envs/fipy-wedgex/bin`) first on PATH (e.g. for `jupyter nbconvert --execute`). `cmcrameri` is optional for colormaps. FiPy is only needed when `thermal_history_model = 'numerical'`: `lib/wedgex_model_functions.py` imports `lib/heat_flow_model.py` inside that branch, and the notebooks wrap the `hf` import in try/except, so `'fixed_gradient'` works without FiPy and Gmsh.

## Architecture

Code lives in `lib/`, layered as follows:

- `lib/wedgeqs.py`: the core equations. `analytical_solution(t, x0, alpha, beta, L, vc, vd, vxa, vya)` returns particle x, y over time; also a simplified analytical solution, the velocity field, and a numerical particle tracking version used for validation. Works on plain floats in SI units, no astropy units. Time is negative (back in time from present), x is distance from the wedge tip, alpha is the surface slope and beta the (negative) basal slope. Velocities vc and vd are negative (towards the tip), vxa and vya are non-negative.
- `lib/heat_flow_model.py`: steady-state advective-conductive heat transport with FiPy on a gmsh mesh of the wedge plus the downgoing plate. `model_heat_transport(...)` returns cell coordinates, temperatures, heat flow and the mesh. Uses plain SI floats.
- `lib/thermochron_functions.py`: Dodson (1973) closure temperature and closure age calculations, with default kinetic parameters per system (AFT, ZHe, MAr, and min/max variants for uncertainty ranges) from Reiners and Brandon (2006), ported from the glide Fortran code. The closure age is the youngest intersection of the temperature path and the closure temperature curve, found with a numpy line intersection (no shapely). Uses astropy units. Do not refactor or extend this module: it will be replaced by a separate thermochron module shared between wedgex, beo and pybasin. Only fix it when something is broken.
- `lib/wedgex_model_functions.py`: glue layer. `run_model_multiple_samples` runs the analytical solution for all samples, `interpolate_thermal_history` maps the temperature field onto the particle paths, `calculate_cooling_ages_simple` turns thermal histories into ages (either a fixed resetting temperature, `'simple'`, or `'Dodson'`), and `compare_modelled_and_measured_ages` is the objective function passed to `scipy.optimize.minimize` (Nelder-Mead). It takes a flat `params` list plus `params_to_change` names; besides vc/vd/vxa/vya/alpha/beta it supports a reparametrisation `['convergence', 'conv_part', 'deform_part']` that splits total convergence into downgoing plate, detachment and compression velocities. With `limit_params=True` it clamps signs of the velocities.

Units: the notebooks and `wedgex_model_functions.py` carry astropy `Quantity` values (m/yr, deg_C etc.) and strip them to SI floats (m/s, m) before calling `wedgeqs` and `heat_flow_model`. Keep track of which side of that boundary a value is on when editing.

Thermal history options are selected with `thermal_history_model`: `'numerical'` (FiPy model, slow) or `'fixed_gradient'`.

## Data

- `data/thermochron_data.csv`: compiled thermochronology data. `utilities/extract_xsection_data.ipynb` projects these onto the cross-section defined in `data/xsections.shp`, producing `data/thermochron_data_projected.csv`, which is the model input (columns used: `projected_distance_along_xsection`, `system`, `age`, `age_error_1s`, in Ma).
- Central Nepal cross-section: `utilities/prepare_central_nepal_data.py` reproduces all inputs from the source data (`data/source/thermochron_compilation_central_nepal.csv`, a cleaned copy of the spreadsheet in `manuscript/thermochron_data/` with corrected references and sample HT-11 added, regenerated with `--from-spreadsheet`; Main Frontal Thrust trace downloaded from the GEM Global Active Faults Database) and writes `data/thermochron_data_central_nepal.csv`, `data/mft_central_nepal.geojson` and `data/thermochron_data_central_nepal_projected.csv` (distance of each sample to the MFT). Requires pandas, pyproj and shapely (openpyxl for `--from-spreadsheet`), which are not in the fipy-wedgex environment. Select the section in the calibration with `WEDGEX_XSECTION=central_nepal`.
- `data/modelled_thermochron_data.csv` and `data/modelled_thermochron_profiles.csv` are model outputs written by the main notebook.
- Figures for the manuscript are written to `fig/` and `model_validation/fig/`, at their final size (170 mm wide) with the Tektonika style of `lib/figure_style.py` (Open Sans, 8 pt); `utilities/` holds notebooks for location maps, merging SVG figures and reporting thermochron parameters.

## Other directories

- `TherAPPy/`: a separate, untracked checkout of the TherAPPy thermochronometer library (Dodson and Ketcham 2007 AFT models), not imported by wedgex.
- `manuscript` is a symlink to the paper draft outside the repo. `old_versions/`, `unused_notebooks/`, `corrected_version_by_Leo/`, `heat_flow_model_test/` and `nohup*.out` are legacy or scratch material and mostly gitignored.
