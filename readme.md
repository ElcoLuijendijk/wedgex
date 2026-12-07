# Wedgex

[![tests](https://github.com/ElcoLuijendijk/wedgex/actions/workflows/ci.yml/badge.svg?branch=master&event=push)](https://github.com/ElcoLuijendijk/wedgex/actions/workflows/ci.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.4571576.svg)](https://doi.org/10.5281/zenodo.4571576) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/ElcoLuijendijk/wedgex/master?labpath=wedgex.ipynb)

## Introduction

Wedgex is a new analytical solution for the steady-state deformation and exhumation of an orogenic wedge, i.e. a simplified geometrical representation of a mountain belt. The analytical equation represents transport along a basal detachment, uniform internal deformation, basal and frontal accretion. The resulting rock particle trajectories and can be compared to thermochronology data that record the temperature history of rocks, such as apatite or zircon (U-Th)/He or fission track data.

Conceptual model of an orogenic wedge  |  Modelled particle trajectories, exhumation and thermochronology data
:-------------------------------------:|:-------------------------------------:
![](fig/Wedge_BAFA_small.jpg)          |  ![](fig/wedgex_model_calibrated_small.png)


## Getting started

### in your browser, without installing anything:

Click the [Binder](https://mybinder.org/v2/gh/ElcoLuijendijk/wedgex/master?labpath=wedgex.ipynb) icon at the top of this page. This opens the notebook [wedgex.ipynb](wedgex.ipynb) on [mybinder.org](https://mybinder.org). Starting Binder can take several minutes the first time. Binder sessions are temporary: download any files that you want to keep before closing the browser.

### as a web page, without installing anything:

Open [web/index.html](web/index.html) in a browser, after downloading the repository or the three files in the directory [web](web). The page shows the conceptual model and calculated rock particle paths, temperature histories and the exhumation rate for a wedge with a constant geothermal gradient, and updates them instantly when you move the sliders. It does not include the numerical heat flow model or thermochronometer ages, use the notebook for those.

### with a Jupyter notebook:

Run the jupyter notebook [wedgex.ipynb](wedgex.ipynb) to calculate particle trajectories, exhumation rates and and thermochronometer ages. You can also calibrate parameter values to find the best match to thermochronometer data.

This notebook is organised in three steps. In step 1 you choose the cross-section to model, which sets the geometry of the wedge and the thermochronology data. In step 2 you choose the deformation parameters for the wedge. You can either use the values found by calibrating the model to the data with the separate calibration notebook [wedgex_calibrate.ipynb](wedgex_calibrate.ipynb) or specify your own values. Step 3 contains the other model settings, which normally do not need to be changed. Two cross-sections are included, `kuru_chu` (eastern Bhutan Himalaya, the default) and `central_nepal_ghoshal2020` (central Nepal, with the data set of Ghoshal et al. 2020). The settings of each cross-section are stored in a small text file in the directory [xsections](xsections),which contains the data for the Kuru Chu and central Nepal cross-sections. The section [Your own data](#your-own-data) below explains how to add a new cross-section.


### from the command line:

After installing wedgex (see [Installation](#installation)), the command `wedgex` lists the cross-sections, checks a data file and runs the calibration. Run it from the main wedgex directory:

````bash
wedgex list
wedgex check-data my_data.csv --wedge-length 150
wedgex calibrate --xsection kuru_chu --metric chisq --n-jobs 4
wedgex misfit-map --xsection central_nepal_ghoshal2020 --metric RMSE
````

`wedgex calibrate --help` shows all calibration options. Note that calibration can take many hours and needs about 1.3 GB of memory. The calibration starts from several starting points and prints a line each time one of them is finished. If the calibration is interrupted, run the same command again to start where the calibration left off. The results of the finished starting points are saved in `data/calibration_checkpoints`.

After calibration, `wedgex misfit-map` calculates the model error for a grid of total convergence rates and shares of transport along the basal detachment, with the other velocities fixed at the best calibration. It shows how well these two parameters are constrained by the data: it prints the range of both parameters for which the model error is within 5, 10 and 25 percent of the lowest model error, and saves a figure of the model error in `fig/`, with the convergence of the overriding plate (the total convergence rate times one minus the share of underthrusting) on the vertical axis. These ranges are the values that fit the data almost as well as the best fit, not formal confidence intervals. Without installing wedgex, use `python -m wedgex` instead of `wedgex`.


### or by running a minimal example:

The wedge exhumation equations are contained in a python module named [wedgex/wedgeqs.py](wedgex/wedgeqs.py). See the [minimal_example.py](minimal_example.py) below on how to use the equation to calculate x and y positions of a rock particle inside the wedge over time:

````python
import numpy as np
import matplotlib.pyplot as pl
import wedgex.wedgeqs as wedgeqs

t = np.linspace(0, -10e6, 101)
x0, L = 100e3, 200e3
alpha, beta = 0.05, -0.15
vc, vd, vxa, vya = -8e-3, -2e-3, 0.0, 0.0

x, y = wedgeqs.analytical_solution(t, x0, alpha, beta, L, vc, vd, vxa, vya)

fig, ax = pl.subplots(1, 1)
sc = ax.scatter(x/1000.0, y/1000.0, c=t/1e6, s=5)
cb = fig.colorbar(sc, shrink=0.5)
cb.set_label('Age (Ma)')
ax.set_xlabel('Distance (km)')
ax.set_ylabel('Elevation (km)')
pl.show()
````

This example is also included as a python script: [minimal_example.py](minimal_example.py). Run the minimal example by navigating to the wedgex directory and typing the following in a terminal or windows powershell: `python minimal_example.py`


## Installation

### 1. Download wedgex

Download the [zip file](https://github.com/ElcoLuijendijk/wedgex/archive/refs/heads/master.zip) and unzip it, or [clone](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository) the repository:

````bash
git clone https://github.com/ElcoLuijendijk/wedgex.git
cd wedgex
````

Always run the notebooks, scripts and the `wedgex` command from this main wedgex directory, because it contains the data.

### 2. Install the Python modules

Choose one of the three options below. The only difference is the thermal model that is used to calculate thermochronometer ages:

| Option | Thermal model | Use it for |
|---|---|---|
| A. pip, basic | one-dimensional model (`'1d_advection'`) | exploring the model, the minimal example, the web page and the tests |
| B. pip, with the numerical model | numerical heat flow model (`'numerical'`) | the full model, if FiPy and Gmsh install without problems with pip on your computer |
| C. conda environment (recommended for the full model) | numerical heat flow model (`'numerical'`) | the full model and reproducing the published results |

The published results were calculated with the numerical heat flow model. The one-dimensional model ignores the horizontal transport of heat, and the modelled ages can differ considerably.

**Option A: pip, without the numerical heat flow model.** Create and activate a new [virtual environment](https://docs.python.org/3/library/venv.html) (recommended), and install wedgex with pip:

````bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -e ".[notebook]"
````

**Option B: pip, with the numerical heat flow model.** As option A, but also install FiPy and Gmsh:

````bash
pip install -e ".[notebook,numerical]"
````

**Option C: conda environment with the numerical heat flow model.** Install [conda](https://conda-forge.org/download/) and create the environment from the file [fipy_environment/wedgex-environment.yml](fipy_environment/wedgex-environment.yml). This environment contains all modules, including FiPy, Gmsh and pyproj. Then install the `wedgex` command in this environment:

````bash
conda env create -f fipy_environment/wedgex-environment.yml
conda activate fipy-wedgex
pip install -e . --no-deps
````

Optional extras for options A and B: add `projection` for `wedgex project-data` and `test` for the tests, for instance `pip install -e ".[notebook,projection,test]"`.

### 3. Run wedgex

Activate the environment that you installed wedgex in, go to the main wedgex directory and start the notebook:

````bash
jupyter notebook wedgex.ipynb
````

The notebook checks whether FiPy and Gmsh are available and otherwise switches to the one-dimensional thermal model, with a message. You can also select the thermal model yourself in step 3 of the notebook with `thermal_history_model`: `'numerical'`, `'1d_advection'` or `'fixed_gradient'` (a constant geothermal gradient).

Without any installation, the notebooks and scripts also work from the main wedgex directory if the required modules are available, because the package [wedgex](wedgex) is then imported directly. In that case use `python -m wedgex` instead of the `wedgex` command. The minimal example only needs numpy and matplotlib.

### Troubleshooting the numerical heat flow model

* FiPy runs Gmsh as a separate program and uses the first `gmsh` that it finds on your system path. Always activate the environment before starting Jupyter, otherwise FiPy may use an older Gmsh version that is installed elsewhere on your computer. Check which version is used with `gmsh --version` in the activated environment.
* On macOS the operating system may block Gmsh the first time it runs, because it is not signed by a registered Apple developer. FiPy then reports the misleading error `Gmsh version must be >= 2.0`. To solve this, open System Settings, go to Privacy & Security, click Allow Anyway next to the message about gmsh, and run `gmsh --version` once in a terminal.

### Required Python modules

For reference, these are the modules that the installation options above install:

* The minimal example only requires [numpy](https://numpy.org/) and [matplotlib](https://matplotlib.org/).
* The model and the notebooks also require [pandas](https://pandas.pydata.org/), [scipy](https://www.scipy.org/), [scikit-learn](https://scikit-learn.org), [astropy](https://www.astropy.org/), [Jupyter](https://jupyter.org/) and [ipywidgets](https://ipywidgets.readthedocs.io). The colormaps of the figures come from [cmcrameri](https://pypi.org/project/cmcrameri/); without it the notebooks use matplotlib colormaps, which changes the appearance of the figures.
* The numerical heat flow model ([wedgex/heat_flow_model.py](wedgex/heat_flow_model.py)) requires [FiPy](https://www.ctcms.nist.gov/fipy/) and the mesh generator [Gmsh](https://gmsh.info/).
* The command `wedgex project-data` requires [pyproj](https://pyproj4.github.io/pyproj/), and the tests require [pytest](https://pytest.org).
* The notebooks in the [utilities](utilities) directory, which are used to extract the thermochronology data along the cross-section and to create a location map, also need [geopandas](https://geopandas.org), [shapely](https://shapely.readthedocs.io), [pyproj](https://pyproj4.github.io/pyproj/) and [cartopy](https://scitools.org.uk/cartopy/). These are not included in any of the installation options above.

### Notes for developers

* The file [binder/environment.yml](binder/environment.yml) is a copy of [fipy_environment/wedgex-environment.yml](fipy_environment/wedgex-environment.yml), which is used by Binder. Keep the dependencies in both files the same.
* The file [fipy_environment/scipy-environment.yml](fipy_environment/scipy-environment.yml) contains only the dependencies of FiPy itself, without FiPy and the other modules used by wedgex.

## Your own data

To model your own cross-section, you need a csv file with the thermochronology data and a settings file for the cross-section. Run the following commands from the main wedgex directory.

1. Calculate the distance of each sample to the tip of the wedge. Start with a csv file with one row per age and the columns `longitude`, `latitude`, `system` (`AFT`, `ZHe` or `MAr`), `age` and `age_error_1s` (both in Ma), as in [data/thermochron_data_template_coordinates.csv](data/thermochron_data_template_coordinates.csv), and a line in a GeoJSON file or in a csv file with the columns `longitude` and `latitude`. The line is either the trace of the frontal thrust, and the distance is the shortest distance of each sample to the thrust (as for the central Nepal data):

   ````bash
   wedgex project-data my_samples.csv frontal_thrust.geojson --mode front
   ````

   or a cross-section line that starts at the tip of the wedge, and the distance is measured along this line after projecting the samples onto it (as for the Kuru Chu data). Samples further than `--max-distance` km from the line are left out:

   ````bash
   wedgex project-data my_samples.csv section_line.geojson --mode section --max-distance 15
   ````

   This writes `my_samples_projected.csv`, with the distance in m in the column `projected_distance_along_xsection`. To try this, run `wedgex project-data data/thermochron_data_template_coordinates.csv data/mft_central_nepal.geojson --output test_projected.csv`, which uses the made-up samples of the template and the Main Frontal Thrust in central Nepal. This step needs the module [pyproj](https://pyproj4.github.io/pyproj/), which you can install with `pip install -e ".[projection]"`. A shapefile can be converted to GeoJSON in QGIS (Export, Save Features As).

2. Copy [xsections/kuru_chu.toml](xsections/kuru_chu.toml) to a new file, for instance `xsections/my_section.toml`, and change the settings: the description, the data file, the length of the wedge, the slopes of the surface and the basal detachment (in m/m or in degrees) and the age above which ages are regarded as not reset in the wedge. The name of the file, `my_section`, is the name of the new cross-section.

3. Check the data with `wedgex check-data --xsection my_section`, select the cross-section in the notebook with `xsection = 'my_section'` and find the velocities that fit the data best with `wedgex calibrate --xsection my_section`.

The thermochronology data of a cross-section are stored in a csv file, with one row per age. The file [data/thermochron_data_template.csv](data/thermochron_data_template.csv) shows the required columns. The data are checked when the notebook reads them: missing columns or invalid values stop the notebook with a message that says which lines to correct, and samples outside the wedge or unknown thermochronometers give a warning. Step 1 of the notebook explains how to add a new cross-section.


## Testing

The analytical solution can be tested against numerical particle tracking by running `python -m pytest tests` in the main wedgex directory. This repeats the validation of the analytical solution that is described in the accompanying publication for the two example parameter sets, and requires [pytest](https://pytest.org). If [Node.js](https://nodejs.org) is installed, the tests also check that the JavaScript version of the analytical solution used by the web page gives the same results as the Python version.

## Additional notebooks

* The notebook [model_validation/wedgex_validation.ipynb](model_validation/wedgex_validation.ipynb) contains additional model validation figures and can be used to reproduce several figures in the accompanying publication.
* The notebook [utilities/extract_xsection_data.ipynb](utilities/extract_xsection_data.ipynb) can be used to automatically extract thermochronology data along a cross-section. The cross-section is defined by a shapefile ([data/xsections.shp](data/xsections.shp)), and the thermchronology data are located in a csv file ([data/thermochron_data.csv](data/thermochron_data.csv)).

## Authors
**Elco Luijendijk**, University of Bergen <elco.luijendijk-at-uib.no>


## Reference

This notebook has been published at Zenodo. Please cite the following reference if you publish any work that uses this notebook:

Luijendijk, E. (2021). wedgex: calculate the exhumation of an orogenic wedge. Zenodo. [https://doi.org/10.5281/zenodo.4571576](https://doi.org/10.5281/zenodo.4571576)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.4571576.svg)](https://doi.org/10.5281/zenodo.4571576)


## License
This project is licensed under the GNU lesser general public license (LGPL v3). See the [LICENSE.txt](LICENSE.txt) file for details.


