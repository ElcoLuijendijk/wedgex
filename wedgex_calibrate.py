#!/usr/bin/env python
# coding: utf-8

# # Wedgex
# 
# Use an analytical solution for particle trajectories in an orogenic wedge, use the particle depths to calculate thermochronometer cooling ages and compare to thermochronology data. 
# 
# 
# ## Workflow:
# 
# * This notebook was designed to calibrate the wedge exhumation model, i.e. let the model find the parameter values that provides the best fit to thermochronology data. 
# * To change the parameters to calibrate or the starting values adjust the `params_to_change` and `params` variables, see the examples below.
# 
# The default parameters and data are based on the Kuru Chu cross-section in the Himalayas, a well studied cross section which was explored Long et al. (2012, https://doi.org/10.1029/2012TC003155), Coutand et al. (2014, https://doi.org/10.1002/2013JB010891) and McQuarrie and Ehlers (2015, https://doi.org/10.1002/2014TC003783).
# 
# The thermochronology data that are used are located in the file [data/thermochron_data_projected.csv](data/thermochron_data_projected.csv). This file was created by a separate notebook [utilities/extract_xsection_data.ipynb](utilities/extract_xsection_data.ipynb), which automatically extracts thermochronology data along a cross-section.

# ## Import modules

# In[1]:


import os
import string
import itertools
import datetime
import pickle
import shutil
import numpy as np
import matplotlib.pyplot as pl
import pandas as pd

import sklearn.metrics

import scipy.optimize
import scipy.stats

import astropy.units as u

# equations for particle trajectories
import wedgex.wedgeqs as wedgeqs

# settings of the cross-sections that can be modelled
import wedgex.xsections as xsections

# function wrappers to run multiple models and compare modelled and measured thermochron ages
import wedgex.wedgex_model_functions as wedgex_model_functions

# optional: advective-conductive heat flow model, requires FiPy and Gmsh
try:
    import wedgex.heat_flow_model as hf
except ImportError:
    print("could not import the heat flow model because FiPy is not installed, only thermal_history_model = 'fixed_gradient' can be used")


# In[2]:


pl.rcParams['mathtext.default'] = 'regular'


# In[3]:


try:
    from cmcrameri import cm
    cmap = cm.batlow
except ImportError:
    cmap = 'viridis'


# ## Filenames

# In[4]:


# name of file with thermochron data
thermochron_data_file = 'data/thermochron_data_projected.csv'

# column with distance
distance_column = 'projected_distance_along_xsection'
thermochronometer_col = 'system'

# filename for output file with modelled ages thermochron samples
thermochron_output_file = 'data/modelled_thermochron_data.csv'

# output file with modelled ages vs distance
thermochron_profile_file = 'data/modelled_thermochron_profiles.csv'


# ## Model parameters

# In[5]:


year = 365.25 * 24 * 3600.

model_run_name = 'default'

# compressional, transport and accretion velocity
vc = -5e-3 * u.m / u.year
vd = -5e-3 * u.m / u.year
vxa = 1e-9 * u.m / u.year
vya = 1e-9 * u.m / u.year

# convergence velocity of the downgoing plate
# note this is the horizontal component, the downgoing component is calculated usign the wedge slope
v_downgoing = 1.0e-3 * u.m / u.year

# option to calibrate parameters or to run the model with default parameters
calibrate_parameters = False

# parameters to optimize and starting values 
#model_run_name = 'calibrated'

params_to_change = ['convergence', 'conv_part', 'deform_part', 'vxa', 'vya']
params = [20e-3 * u.m / u.year, 0.5, 0.5, 1e-5, 1e-5]

#params_to_change = ['vc', 'vd']#, 'vxa', 'vya']
#params = [2e-3 * u.m / u.year, -8e-3 * u.m / u.year]#, 1e-5 * u.m / u.year, 1e-5 * u.m / u.year]

#params_to_change = ['vc', 'vd']#, 'vxa', 'vya']
#params = [-2e-3 * u.m / u.year, -8e-3 * u.m / u.year]#, 1e-5 * u.m / u.year, 1e-5 * u.m / u.year]

#model_run_name = 'detachment_cal'
#params_to_change = ['vd']
#params = [-3e-3]

#model_run_name = 'compression_cal'
#params_to_change = ['vc']
#params = [-3e-3]

#model_run_name = 'accretion_cal'
#params_to_change = ['vxa', 'vya']
#params = [1e-5, 1e-5]


# lenght of wedge (m)
L = 200e3 * u.m

# slope of topography (m/m)
# for McQuarrie & Ehlers: ~ 4km over 117 km 
alpha = 0.034

# slope of bottom of wedge (m/m)
# for McQuarrie & Ehlers: detachment depth at N edge xsection (117 km) = ~20 km
beta = -0.17

# disctance between surface points (m)
x_interval = 5e3 * u.m

x_first_pt = 1e3 * u.m

# number of rows in the orogenic wedge. Used for figures only, no function in the actual model
n_rows = 100

# modelled timespan (years)
max_time = 2e8 * u.year

# timestep size (years)
dt = 1e4 * u.year

# thermochronology model. choose between 'simple', 'Dodson'
#thermochron_model = 'simple'
thermochron_model = 'Dodson'

# names of thermochronometers, should match the names in your input file
thermochron_systems = ['AFT', 'ZHe', 'MAr']

# only low-T thermochron
#thermochron_systems = ['AHe', 'AFT', 'ZHe', 'ZFT']

# excluding low-T
#thermochron_systems = ['ZHe', 'ZFT', 'MAr']

# resetting temperatures (degr. C)
resetting_temperatures = [70.0 * u.deg_C, 110.0 * u.deg_C, 180.0 * u.deg_C, 230.0 * u.deg_C, 325.0 * u.deg_C]

# default exhumation rate, used to calculate ages from the undeformed foreland 
# that have not been reset inside the wedge (m/yr)
default_exhumation_rate = 1e-4 * u.m / u.year

# option to remove non-reset ages from database
remove_non_reset_ages = True

# limit for estimating which ages are reset or not (Ma)
reset_age_limit =  100.0 

# thermal history model. options: 'numerical' for numeircal steady-state model, 'fixed_gradient' for fixed geothermal gradient
thermal_history_model = 'numerical'

# geothermal gradient, used to convert resetting temp to depth (degr. C/m) in the case of a fixed_gradient thermal model
geothermal_gradient = 0.015 * u.deg_C / u.m

# surface temperature at sea lvl (degr. C)
surface_temperature_sea_lvl = 24.0 * u.deg_C

# adiabatic lapse rate (C/m), used to calculate surface temperatures
lapse_rate = -7.0 / 1e3 * u.deg_C / u.m

# model domain length of downgoing plate
Lxmin = 100e3 * u.m

# cellsizes
#cellsize_wedge = 2000.0 * u.m
#cellsize_footwall = 5000.0 * u.m

# cellsizes for the numerical mesh that is used for the numerical heat flow model
cellsize_wedge_top = 250.0 * u.m
cellsize_wedge_bottom = 2000.0 * u.m
cellsize_footwall = 5000.0 * u.m

# vertical size downgoing plate
Ly = 110e3 * u.m

# temperature boundary conditions
lab_temp = 1300 * u.deg_C

# thermal parameters
K = 2.5 * u.W / (u.m * u.K)
rho = 2700.0 * u.kg / u.m**3
c = 800.0 * u.J / (u.kg * u.K)

# heat prod at surface
#H0 = 2.25e-6 * u.W / u.m**3
H0 = 2.75e-6 * u.W / u.m**3

# e-folding depth heat prod
e_folding_depth = 17500.0


# In[ ]:





# ## Additional model calibration options

# In[6]:


calibration_params = {'calibration_metric': 'RMSE', 'limit_params': True, 'xtol': 1e-8, 'ftol': 1e-8}

# metric to calibrate the models. use 'MAE' or 'chisq'
calibration_metric = os.environ.get('WEDGEX_CALIBRATION_METRIC', 'RMSE')

# https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html
opt_method = "Nelder-Mead"

# limit parameters to realistic limits
# if True the model will limit vc <= 0, vd <= 0, vxa >= 0, vya >=0
limit_params = True

# convergence criteria for the optimization algorithm. the calibration uses parameters that are divided by a typical
# value (the largest absolute value of the range of starting values) and a model error that is divided by its value
# at the starting point, so that these are relative values: xatol for the parameters and fatol for the model error.
# see https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html for more info
xatol = 1e-3
fatol = 1e-4

# max number of iterations. a calibration with five parameters typically needs several hundred iterations to converge
maxiter = 1000

# number of starting points for the calibration. the first starting point uses the values in params,
# the others are drawn by latin hypercube sampling within the ranges in starting_value_ranges
n_starting_points = 8

# number of calibrations that are run in parallel, can also be set with the environment variable WEDGEX_N_JOBS.
# each calibration needs about 1.3 GB of memory with the default mesh, so on a machine with 16 GB of memory
# not more than about 4 to 6 calibrations should run at the same time
n_jobs = int(os.environ.get('WEDGEX_N_JOBS', 4))

# range of starting values for each parameter, in the same units as params (m/yr for velocities)
starting_value_ranges = {'convergence': [5e-3, 3e-2], 'conv_part': [0.1, 0.9], 'deform_part': [0.1, 0.9],
                         'vxa': [0.0, 1e-4], 'vya': [0.0, 1e-4], 'vc': [-1e-2, 0.0], 'vd': [-1e-2, 0.0],
                         'alpha': [0.01, 0.1], 'beta': [-0.3, -0.05]}

# lower and upper limits of the calibrated parameters. the upper limit of the total convergence rate (m/yr) excludes
# solutions with unrealistically fast underthrusting of the lower plate. it is set above the geodetic convergence rates
# of about 17 to 21 mm/yr across the Himalayas and can be changed with the environment variable WEDGEX_MAX_CONVERGENCE
max_convergence = float(os.environ.get('WEDGEX_MAX_CONVERGENCE', 25e-3))
parameter_bounds = {'convergence': [0.0, max_convergence], 'conv_part': [0.0, 1.0], 'deform_part': [0.0, 1.0]}

# seed for the random generator, so that the starting points can be reproduced
random_seed = 1


# ## Cross-section specific settings
# 
# Settings that differ between cross-sections. The settings of each cross-section (data file, geometry and age limit of reset ages) are defined in a settings file per cross-section in the directory [xsections](xsections), for instance [xsections/kuru_chu.toml](xsections/kuru_chu.toml). The cross-section is selected with the variable xsection, or with the environment variable WEDGEX_XSECTION when running the calibration as a script, for instance `WEDGEX_XSECTION=central_nepal_ghoshal2020 python wedgex_calibrate.py`. The thermal parameters are the same for all cross-sections, so that differences in the results reflect the kinematics.

# In[ ]:


# cross-section to calibrate, kuru_chu is the default case
xsection = os.environ.get('WEDGEX_XSECTION', 'kuru_chu')

# the settings of each cross-section are defined in xsections/<name>.toml
settings = xsections.get_xsection_settings(xsection)
thermochron_data_file = settings['thermochron_data_file']
L = settings['L'] * u.m
alpha = settings['alpha']
beta = settings['beta']
reset_age_limit = settings['reset_age_limit']
model_run_name = xsection

print('cross-section: %s, data file: %s, alpha = %0.3f, beta = %0.3f, L = %s' % (xsection, thermochron_data_file, alpha, beta, L))


# ## Model experiments and sensitivity tests
# 
# Model experiments in which the share of transport along the basal detachment (deform_part) is fixed instead of calibrated: detachment_only (deform_part = 1, no internal deformation) and compression_only (deform_part = 0, no transport along the detachment). The experiment is selected with the environment variable WEDGEX_EXPERIMENT, the default is full, in which deform_part is calibrated. For a sensitivity test of the thermal model the heat production at the surface (W m-3) can be changed with the environment variable WEDGEX_HEAT_PRODUCTION, and the e-folding depth of the heat production (m) with WEDGEX_E_FOLDING_DEPTH. The thermal model can be replaced with the environment variable WEDGEX_THERMAL_MODEL, for instance `WEDGEX_THERMAL_MODEL=1d_advection` for a one-dimensional geotherm with vertical advection in each column, to test the effect of the two-dimensional temperature field. The total convergence rate can be fixed instead of calibrated with the environment variable WEDGEX_FIXED_CONVERGENCE (m/yr), for instance to test whether the thermochronometer ages are consistent with geodetic convergence rates. The experiment, the heat production, the e-folding depth, the fixed convergence rate and a thermal model other than the numerical model are added to the name of the output files.

# In[ ]:


experiment = os.environ.get('WEDGEX_EXPERIMENT', 'full')

# parameters that are fixed in each model experiment
experiment_settings = {'full': {},
                       'detachment_only': {'deform_part': 1.0},
                       'compression_only': {'deform_part': 0.0}}
fixed_params = experiment_settings[experiment]

# optional fixed total convergence rate (m/yr), for instance the geodetic convergence rate, set with the environment variable WEDGEX_FIXED_CONVERGENCE
if 'WEDGEX_FIXED_CONVERGENCE' in os.environ:
    fixed_params = dict(fixed_params, convergence=float(os.environ['WEDGEX_FIXED_CONVERGENCE']))

# remove the fixed parameters from the parameters that are calibrated
calibrated = [i for i, p in enumerate(params_to_change) if p not in fixed_params]
params_to_change = [params_to_change[i] for i in calibrated]
params = [params[i] for i in calibrated]

if experiment != 'full':
    model_run_name = '%s_%s' % (model_run_name, experiment)
if 'convergence' in fixed_params:
    model_run_name = '%s_C_%0.1fmm' % (model_run_name, fixed_params['convergence'] * 1e3)

# optional change of the heat production at the surface for a sensitivity test of the thermal model
if 'WEDGEX_HEAT_PRODUCTION' in os.environ:
    H0 = float(os.environ['WEDGEX_HEAT_PRODUCTION']) * u.W / u.m**3
    model_run_name = '%s_H0_%0.2e' % (model_run_name, H0.value)
if 'WEDGEX_E_FOLDING_DEPTH' in os.environ:
    e_folding_depth = float(os.environ['WEDGEX_E_FOLDING_DEPTH'])
    model_run_name = '%s_ef_%0.0fkm' % (model_run_name, e_folding_depth / 1e3)

# optional thermal model for a sensitivity test, for instance '1d_advection' for a one-dimensional geotherm with vertical advection in each column instead of the two-dimensional numerical model
if 'WEDGEX_THERMAL_MODEL' in os.environ:
    thermal_history_model = os.environ['WEDGEX_THERMAL_MODEL']
    if thermal_history_model != 'numerical':
        model_run_name = '%s_%s' % (model_run_name, thermal_history_model)

print('experiment: %s, fixed parameters: %s, calibrated parameters: %s' % (experiment, fixed_params, params_to_change))
print('heat production at the surface: %s, e-folding depth: %0.0f m, thermal model: %s, run name: %s' % (H0, e_folding_depth, thermal_history_model, model_run_name))


# ## Set up initial particle positions and timesteps

# In[7]:


# x-coordinates of starting points:
x0s = np.arange(0, L.to(u.m).value + x_interval.to(u.m).value, x_interval.to(u.m).value) * u.m
x0s[0] = x_first_pt

# timesteps (years)
t = np.arange(0, -max_time.to(u.year).value - dt.to(u.year).value, -dt.to(u.year).value) * u.year

print('particle starting points (m from tip of wedge):\n', x0s)

print('timesteps (yr):\n', t / 1e6)


# ## Load thermochron data
# 
# Ages that are equal to or older than `reset_age_limit` are regarded as not reset in the wedge and are removed when `remove_non_reset_ages` is `True`.

# In[8]:


df = xsections.load_thermochron_data(thermochron_data_file,
                                     reset_age_limit if remove_non_reset_ages is True else None,
                                     wedge_length=L.to(u.m).value, modelled_systems=thermochron_systems)


# ## Get sample data

# In[10]:


# get sample positions from dataframe
x0_samples = df[distance_column].values * u.m

# calculate surface temperature
#df['surface_T'] = surface_temperature_sea_lvl - lapse_rate * df['elevation']
#df['resetting_depth'] = (df['resetting_temp'] - df['surface_T']) / geothermal_gradient

#df.head()

measured_ages = df['age'].values * 1e6 * u.year
#data_distance = df['age'].values
measured_ages_sigma = df['age_error_1s'].values * 1e6 * u.year
#resetting_temperatures_samples = df['resetting_temp'].values

thermochron_system_samples = df[thermochronometer_col].values


# ## Parameter calibration

# In[11]:


import importlib
importlib.reload(wedgex_model_functions)

import warnings
warnings.filterwarnings('ignore')

params_ = []

for p in params:
    if type(p) == u.quantity.Quantity:
        params_.append(p.value)
    else:
        params_.append(p)

#params_ = [p.value for p in params]
#params_ = params

args = (params_to_change, limit_params, t, x0_samples, alpha, beta, L, vc, vd, vxa, vya, 
        surface_temperature_sea_lvl, lapse_rate, geothermal_gradient,
        measured_ages, measured_ages_sigma, default_exhumation_rate,
        calibration_metric, 
        thermal_history_model, Ly, Lxmin, cellsize_wedge_top, cellsize_wedge_bottom, cellsize_footwall, 
        lab_temp, K, rho, c, H0, e_folding_depth, v_downgoing, thermochron_model, thermochron_systems, thermochron_system_samples,
        resetting_temperatures,
        False, True, fixed_params, parameter_bounds)

# test run
#init_results = wedgex_model_functions.compare_modelled_and_measured_ages(params_, *args)

print('using %s metric to calibrate model ' % calibration_metric)

print('starting optimization, this may take a while, especially in combination with the numerical heat flow model ....')
#opt_results = scipy.optimize.fmin(wedgex_model_functions.compare_modelled_and_measured_ages, 
#                                  params_, args=args, 
#                                  maxiter=maxiter, xtol=xtol, ftol=ftol, full_output=True)
opt_options = {"maxiter": maxiter, "xatol": xatol, "fatol": fatol}

# typical value of each parameter, used to scale the parameters during the calibration
parameter_scales = [max(abs(v) for v in starting_value_ranges[p]) for p in params_to_change]

# starting points: the values in params, followed by points drawn by latin hypercube sampling
starting_points = [params_]
if n_starting_points > 1:
    sampler = scipy.stats.qmc.LatinHypercube(d=len(params_to_change), seed=random_seed)
    lower = [starting_value_ranges[p][0] for p in params_to_change]
    upper = [starting_value_ranges[p][1] for p in params_to_change]
    starting_points += list(scipy.stats.qmc.scale(sampler.random(n_starting_points - 1), lower, upper))

# make sure that all starting points are within the parameter limits
lower_bounds = [parameter_bounds[p][0] if p in parameter_bounds else -np.inf for p in params_to_change]
upper_bounds = [parameter_bounds[p][1] if p in parameter_bounds else np.inf for p in params_to_change]
starting_points = [np.clip(sp, lower_bounds, upper_bounds) for sp in starting_points]
print('parameter limits: %s' % parameter_bounds)

print('running %i calibrations, %i in parallel' % (len(starting_points), n_jobs))

# the result of each starting point is saved in this directory as soon as it is finished. if the calibration is
# interrupted, run it again with the same settings to continue: finished starting points are not calibrated again.
# the directory is removed when all results are saved
checkpoint_dir = f"data/calibration_checkpoints/{model_run_name}_{calibration_metric}"

all_opt_results = wedgex_model_functions.calibrate_from_multiple_starting_points(
    wedgex_model_functions.compare_modelled_and_measured_ages, starting_points, args,
    method=opt_method, options=opt_options, n_jobs=n_jobs, scales=parameter_scales,
    checkpoint_dir=checkpoint_dir)

# continue with the best calibration
opt_results = all_opt_results[0]

print('done optimizing')


# In[ ]:


params = opt_results.x
opt_error = opt_results.fun

print('optimized parameter values ', params)
print('optimized model error ', opt_error)


# ## Save calibration results 

# In[ ]:


param_tries, model_errors = opt_results.final_simplex

dfr = pd.DataFrame(index=np.arange(len(model_errors)), columns=params_to_change + ['model_error'])

for i, p in enumerate(params_to_change):
    dfr[p] = param_tries[:, i]

dfr["model_error"] = model_errors

# with limit_params the model runs with zero accretion for negative values of vxa and vya, so save the values that were used
if limit_params is True:
    for p in ['vxa', 'vya']:
        if p in params_to_change:
            dfr[p] = dfr[p].clip(lower=0.0)

today = datetime.datetime.now()
today_str = '%i-%i-%i' % (today.day, today.month, today.year)
fn = f"data/calibrated_parameters_{model_run_name}_{calibration_metric}_{today_str}.csv"
dfr.to_csv(fn, index_label="calibrated_parameter")

dfr


# ## Save the results of all starting points
# 
# The table shows the starting values, the calibrated values and the model error for each starting point, sorted from the best to the worst fit. Similar calibrated values for different starting points indicate that the optimum does not depend on the starting values.

# In[ ]:


rows = []
for i, r in enumerate(all_opt_results):
    row = {'rank': i + 1, 'model_error': r.fun, 'n_evaluations': r.nfev, 'success': r.success}
    for j, p in enumerate(params_to_change):
        row['start_' + p] = r.x0[j]
        row['calibrated_' + p] = r.x[j]
        # negative accretion velocities are run as zero accretion when limit_params is True
        if limit_params is True and p in ['vxa', 'vya']:
            row['calibrated_' + p] = max(r.x[j], 0.0)
    rows.append(row)

df_starts = pd.DataFrame(rows)

fn_starts = f"data/calibrated_parameters_{model_run_name}_{calibration_metric}_{today_str}_all_starting_points.csv"
df_starts.to_csv(fn_starts, index=False)

df_starts


# ## Save input data as pickle file

# In[ ]:


fnp = f"data/calibrated_parameters_{model_run_name}_{calibration_metric}_{today_str}.pck"
fout = open(fnp, "wb")
pickle.dump(args, fout)
fout.close()

# all results are saved, the results of the separate starting points are no longer needed
shutil.rmtree(checkpoint_dir, ignore_errors=True)


# In[ ]:


lapse_rate, c


# In[ ]:




