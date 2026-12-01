"""
Compare the calibrated full model with the model experiments using the Akaike and Bayesian information criteria.

The script reads the most recent calibration results written by wedgex_calibrate.ipynb for each cross-section, misfit metric and model experiment: full (transport along the basal detachment and internal deformation calibrated), detachment_only (no internal deformation) and compression_only (no transport along the basal detachment). For each combination it reports the best model error, the number of calibrated parameters k, and the information criteria:

* RMSE metric, assuming normally distributed errors with equal variance: AIC = n ln(RMSE^2) + 2 k and BIC = n ln(RMSE^2) + k ln(n), with RMSE in Myr.
* chisq metric, using the uncertainty of each age: AIC = chisq + 2 k and BIC = chisq + k ln(n).

Here n is the number of thermochronometer ages that are used in the calibration. The difference with the lowest value (delta AIC) is reported for each cross-section and metric. A difference of more than about 10 is usually taken as strong support for the model with the lowest value.

Run from the main wedgex directory: python utilities/compare_model_experiments.py

The results are written to data/model_experiments_comparison.csv.
"""

import glob
import os

import numpy as np
import pandas as pd

# settings of the cross-sections, the same as in wedgex_calibrate.ipynb
xsection_settings = {'kuru_chu': {'thermochron_data_file': 'data/thermochron_data_projected.csv', 'reset_age_limit': 100.0},
                     'central_nepal': {'thermochron_data_file': 'data/thermochron_data_central_nepal_projected.csv',
                                       'reset_age_limit': 30.0}}
thermochron_systems = ['AFT', 'ZHe', 'MAr']

# number of calibrated parameters in each experiment
n_parameters = {'full': 5, 'detachment_only': 4, 'compression_only': 4}

output_file = 'data/model_experiments_comparison.csv'


def number_of_ages(xsection):
    """
    Number of thermochronometer ages used in the calibration, after removing ages that are not reset.
    """

    settings = xsection_settings[xsection]
    d = pd.read_csv(settings['thermochron_data_file'])
    used = (d['age'] < settings['reset_age_limit']) & d['system'].isin(thermochron_systems)
    return int(used.sum())


def best_model_error(xsection, experiment, metric):
    """
    Lowest model error in the most recent calibration result for a cross-section, model experiment and metric.
    """

    name = xsection if experiment == 'full' else '%s_%s' % (xsection, experiment)
    files = [f for f in glob.glob('data/calibrated_parameters_%s_%s_*.csv' % (name, metric))
             if 'all_starting_points' not in f]
    if not files:
        return None, None
    fn = max(files, key=os.path.getmtime)
    return pd.read_csv(fn)['model_error'].min(), fn


rows = []
for xsection in xsection_settings:
    n = number_of_ages(xsection)
    for metric in ['RMSE', 'chisq']:
        for experiment, k in n_parameters.items():
            error, fn = best_model_error(xsection, experiment, metric)
            if error is None:
                continue
            if metric == 'RMSE':
                rmse_myr = error / 1e6
                log_likelihood_term = n * np.log(rmse_myr ** 2)
            else:
                log_likelihood_term = error
            rows.append({'cross_section': xsection, 'metric': metric, 'experiment': experiment, 'n_ages': n,
                         'n_parameters': k, 'model_error': error,
                         'AIC': log_likelihood_term + 2 * k, 'BIC': log_likelihood_term + k * np.log(n),
                         'result_file': fn})

df = pd.DataFrame(rows)
if len(df) > 0:
    for column in ['AIC', 'BIC']:
        df['delta_' + column] = df[column] - df.groupby(['cross_section', 'metric'])[column].transform('min')
    df.to_csv(output_file, index=False)
    print(df.drop(columns='result_file').round(2).to_string(index=False))
    print('written to %s' % output_file)
else:
    print('no calibration results found')
