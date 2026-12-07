# Wedgex

[![tests](https://github.com/ElcoLuijendijk/wedgex/actions/workflows/ci.yml/badge.svg?branch=master&event=push)](https://github.com/ElcoLuijendijk/wedgex/actions/workflows/ci.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.4571576.svg)](https://doi.org/10.5281/zenodo.4571576) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/ElcoLuijendijk/wedgex/master?labpath=wedgex.ipynb)

## Introduction

Wedgex is a new analytical solution for the steady-state deformation and exhumation of an orogenic wedge, i.e. a simplified geometrical representation of a mountain belt. The analytical equation represents transport along a basal detachment, uniform internal deformation, basal and frontal accretion. The resulting rock particle trajectories and can be compared to thermochronology data that record the temperature history of rocks, such as apatite or zircon (U-Th)/He or fission track data.

Conceptual model of an orogenic wedge  |  Modelled particle trajectories, exhumation and thermochronology data
:-------------------------------------:|:-------------------------------------:
![](fig/Wedge_BAFA_small.jpg)          |  ![](fig/wedgex_model_calibrated_small.png)


## Getting started

### in your browser, without installing anything:

Click the [Binder](https://mybinder.org/v2/gh/ElcoLuijendijk/wedgex/master?labpath=wedgex.ipynb) badge at the top of this page. This opens the notebook [wedgex.ipynb](wedgex.ipynb) on [mybinder.org](https://mybinder.org), with all modules installed, including FiPy and Gmsh for the numerical heat flow model. Starting Binder can take several minutes the first time. Binder sessions are temporary: download any files that you want to keep before closing the browser.

### as a web page, without installing anything:

Open [web/index.html](web/index.html) in a browser, after downloading the repository or the three files in the directory [web](web). The page shows the conceptual model and rock particle paths, temperature histories and the exhumation rate for a wedge with a constant geothermal gradient, and updates them instantly when you move the sliders. It uses the same analytical solution as wedgex, translated to JavaScript in [web/wedgex_model.js](web/wedgex_model.js), and works offline. It does not include the numerical heat flow model or thermochronometer ages; use the notebook for those.

### with a Jupyter notebook:

Run the jupyter notebook [wedgex.ipynb](wedgex.ipynb) to calculate particle trajectories and thermochronometer ages and, optionally, to calibrate parameter values to find the best match to thermochronometer data.

The notebook is organised in three steps. In step 1 you choose the cross-section to model, which sets the geometry of the wedge and the thermochronology data. In step 2 you choose the velocities in the wedge, either the values found by calibrating the model to the data with [wedgex_calibrate.ipynb](wedgex_calibrate.ipynb) or your own values. Step 3 contains the other model settings, which normally do not need to be changed. Two cross-sections are included, `kuru_chu` (eastern Bhutan Himalaya, the default) and `central_nepal`. The settings of each cross-section are stored in a small text file in the directory [xsections](xsections), for instance [xsections/kuru_chu.toml](xsections/kuru_chu.toml), and the section [Your own data](#your-own-data) below explains how to add a new cross-section.

At the end of the notebook you can explore the model with sliders for the velocities in the wedge. The figure of the modelled and measured ages is updated within a few seconds with the numerical thermal model, or within a second with the one-dimensional thermal model. This needs the module [ipywidgets](https://ipywidgets.readthedocs.io), which is included in the installation below.

### from the command line:

After installing wedgex (see below), the command `wedgex` lists the cross-sections, checks a data file and runs the calibration. Run it from the main wedgex directory:

````bash
wedgex list
wedgex check-data my_data.csv --wedge-length 150
wedgex calibrate --xsection central_nepal --metric chisq --n-jobs 4
wedgex misfit-map --xsection central_nepal --metric chisq
````

`wedgex calibrate --help` shows all calibration options. The calibration can take many hours and each parallel calibration needs about 1.3 GB of memory. The calibration starts from several starting points and prints a line each time one of them is finished. If the calibration is interrupted, run the same command again: the results of the finished starting points are saved in `data/calibration_checkpoints` and are not calculated again.

After a calibration, `wedgex misfit-map` calculates the model error for a grid of total convergence rates and shares of transport along the basal detachment, with the other velocities fixed at the best calibration. It shows how well these two parameters are constrained by the data: it prints the range of both parameters for which the model error is within 5, 10 and 25 percent of the lowest model error, and saves a figure of the model error in `fig/`. These ranges are the values that fit the data almost as well as the best fit, not formal confidence intervals. Without installing wedgex, use `python -m wedgex` instead of `wedgex`.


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

* Download the zip file or [clone](https://docs.github.com/en/github/creating-cloning-and-archiving-repositories/cloning-a-repository) the repository.
* Unzip the file, navigate to the directory and run the minimal example or one of the [Jupyter](https://jupyter.org/) notebooks.

Run the scripts and notebooks from the main wedgex directory, which contains the data. The Python modules are in the package [wedgex](wedgex), which can be installed with pip as described below or imported directly from the main wedgex directory.

### Quick installation, without the numerical heat flow model

Navigate to the wedgex directory in a terminal and install wedgex and the required modules with pip, preferably in a new [virtual environment](https://docs.python.org/3/library/venv.html):

````bash
pip install -e ".[notebook]"
jupyter notebook wedgex.ipynb
````

The notebook then uses a one-dimensional thermal model (`thermal_history_model = '1d_advection'`) instead of the numerical heat flow model, because FiPy and Gmsh are not installed. This is fine for exploring the model, but the modelled ages can differ considerably from those of the numerical model, which was used for the published results. For the full installation including the numerical model, use `pip install -e ".[notebook,numerical]"`, which installs FiPy and Gmsh with pip, or the conda environment described below.

### Your own data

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


## Required Python modules

The minimal example only requires [numpy](https://numpy.org/) and [matplotlib](https://matplotlib.org/).

The notebooks require in addition [ipywidgets](https://ipywidgets.readthedocs.io), [pandas](https://pandas.pydata.org/), [scipy](https://www.scipy.org/), [scikit-learn](https://scikit-learn.org), [astropy](https://www.astropy.org/), and [Jupyter](https://jupyter.org/) to run the notebooks. The colormap package [cmcrameri](https://pypi.org/project/cmcrameri/) is used for the colormaps of the figures; without it the notebooks use matplotlib colormaps, which changes the colors of the temperature field figure. The command `wedgex project-data` needs [pyproj](https://pyproj4.github.io/pyproj/). The notebooks in the [utilities](utilities) directory, which are used to extract the thermochronology data along the cross-section and to create a location map, also need [geopandas](https://geopandas.org), [shapely](https://shapely.readthedocs.io), [pyproj](https://pyproj4.github.io/pyproj/) and [cartopy](https://scitools.org.uk/cartopy/). These are not included in the conda environment file below.

The numerical heat flow model ([wedgex/heat_flow_model.py](wedgex/heat_flow_model.py)), which is used to calculate the temperature field of the wedge in the main notebook, requires [FiPy](https://www.ctcms.nist.gov/fipy/) and the mesh generator [Gmsh](https://gmsh.info/). The heat flow model is optional: without FiPy and Gmsh the main notebook automatically uses a one-dimensional thermal model (`thermal_history_model = '1d_advection'`). A fixed geothermal gradient (`'fixed_gradient'`) is also available.


## Installing the heat flow model

The easiest way to install all modules including FiPy and Gmsh is to create a new [conda](https://conda-forge.org/download/) environment using the environment file [fipy_environment/wedgex-environment.yml](fipy_environment/wedgex-environment.yml). Navigate to the wedgex directory in a terminal and type:

````bash
conda env create -f fipy_environment/wedgex-environment.yml
conda activate fipy-wedgex
````

Then start Jupyter in this environment and open the notebook [wedgex.ipynb](wedgex.ipynb):

````bash
jupyter notebook wedgex.ipynb
````

Note the following:

* FiPy runs Gmsh as a separate program and uses the first `gmsh` that it finds on your system path. Always activate the environment before starting Jupyter, otherwise FiPy may use an older Gmsh version that is installed elsewhere on your computer. You can check which version is used by typing `gmsh --version` in the activated environment.
* On macOS the operating system may block Gmsh the first time it runs, because it is not signed by a registered Apple developer. FiPy then reports the misleading error `Gmsh version must be >= 2.0`. To solve this, open System Settings, go to Privacy & Security, click Allow Anyway next to the message about gmsh, and run `gmsh --version` once in a terminal.
* The file [binder/environment.yml](binder/environment.yml) is a copy of this environment file, which is used by Binder. Keep the dependencies in both files the same.
* The file [fipy_environment/scipy-environment.yml](fipy_environment/scipy-environment.yml) contains only the dependencies of FiPy itself, without FiPy and the other modules used by wedgex.

## Testing

The analytical solution can be tested against numerical particle tracking by running `python -m pytest tests` in the main wedgex directory. This repeats the validation of the analytical solution that is described in the accompanying publication for the two example parameter sets, and requires [pytest](https://pytest.org). If [Node.js](https://nodejs.org) is installed, the tests also check that the JavaScript version of the analytical solution used by the web page gives the same results as the Python version.

## Additional notebooks

* The notebook [model_validation/wedgex_validation.ipynb](model_validation/wedgex_validation.ipynb) contains additional model validation figures and can be used to reproduce several figures in the accompanying publication.
* The notebook [utilities/extract_xsection_data.ipynb](utilities/extract_xsection_data.ipynb) can be used to automatically extract thermochronology data along a cross-section. The cross-section is defined by a shapefile ([data/xsections.shp](data/xsections.shp)), and the thermchronology data are located in a csv file ([data/thermochron_data.csv](data/thermochron_data.csv)).

## Authors
**Elco Luijendijk**, University of Göttingen & RWTH Aachen, <elco.luijendijk-at-posteo.de>


## Reference

This notebook has been published at Zenodo. Please cite the following reference if you publish any work that uses this notebook:

Luijendijk, E. (2021). wedgex: calculate the exhumation of an orogenic wedge. Zenodo. [https://doi.org/10.5281/zenodo.4571576](https://doi.org/10.5281/zenodo.4571576)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.4571576.svg)](https://doi.org/10.5281/zenodo.4571576)


## License
This project is licensed under the GNU lesser general public license (LGPL v3). See the [LICENSE.txt](LICENSE.txt) file for details.


