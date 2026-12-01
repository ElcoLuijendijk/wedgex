"""
Calculate a map of the model error as a function of the share of transport along the basal detachment and the total convergence rate.

The map shows how well these two parameters are constrained by the thermochronology data, and whether they trade off against each other. The other calibrated parameters (conv_part, vxa and vya) are fixed at the values of the best calibration for the cross-section and misfit metric. The model setup is taken from wedgex_calibrate.py, which is executed up to the start of the calibration.

Run from the main wedgex directory, with the environment variables of the calibration to select the cross-section and metric:

WEDGEX_XSECTION=kuru_chu WEDGEX_CALIBRATION_METRIC=RMSE python utilities/misfit_map.py

Optional environment variables: WEDGEX_N_JOBS for the number of parallel model runs (default 4). The results are written to data/misfit_map_<cross-section>_<metric>.csv and fig/misfit_map_<cross-section>_<metric>.png.
"""

import contextlib
import glob
import os
import sys

import joblib
import numpy as np
import pandas as pd
import cmcrameri.cm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as pl

# grid of the share of transport along the basal detachment (deform_part) and the total convergence rate (m/yr)
deform_part_values = np.linspace(0.0, 1.0, 21)
convergence_values = np.logspace(np.log10(3e-3), np.log10(6e-2), 20)


def load_setup():
    """
    Execute wedgex_calibrate.py up to the calibration and return its variables.
    """

    sys.path.insert(0, os.getcwd())
    src = open('wedgex_calibrate.py').read()
    src = src[:src.index('all_opt_results = ')]
    ns = {}
    with contextlib.redirect_stdout(open(os.devnull, 'w')):
        exec(compile(src, 'wedgex_calibrate.py', 'exec'), ns)
    return ns


def model_error(params, args):
    """
    Model error for one set of parameters, without screen output.
    """

    import lib.wedgex_model_functions as wedgex_model_functions
    with contextlib.redirect_stdout(open(os.devnull, 'w')):
        return wedgex_model_functions.compare_modelled_and_measured_ages(params, *args)


def main():
    ns = load_setup()
    xsection, metric = ns['xsection'], ns['calibration_metric']
    params_to_change = ns['params_to_change']
    n_jobs = int(os.environ.get('WEDGEX_N_JOBS', 4))

    # make sure that the parallel worker processes can import the lib directory of wedgex
    os.environ['PYTHONPATH'] = os.pathsep.join([p for p in [os.getcwd(), os.environ.get('PYTHONPATH', '')] if p])

    # best calibration for this cross-section and metric
    files = [f for f in glob.glob('data/calibrated_parameters_%s_%s_*.csv' % (xsection, metric))
             if 'all_starting_points' not in f]
    calibration_file = max(files, key=os.path.getmtime)
    best = pd.read_csv(calibration_file).sort_values('model_error').iloc[0]
    print('cross-section %s, metric %s, best calibration from %s:' % (xsection, metric, calibration_file))
    print(best.to_string())

    grid = [(dp, conv) for conv in convergence_values for dp in deform_part_values]
    parameter_sets = []
    for dp, conv in grid:
        values = {'convergence': conv, 'conv_part': best['conv_part'], 'deform_part': dp,
                  'vxa': best['vxa'], 'vya': best['vya']}
        parameter_sets.append([values[p] for p in params_to_change])

    print('calculating the model error for %i parameter combinations, %i in parallel' % (len(grid), n_jobs))
    # the map covers values outside the parameter limits of the calibration, so the limits are not applied here
    args = ns['args'][:-1] + (None,)
    errors = joblib.Parallel(n_jobs=n_jobs, backend='loky')(
        joblib.delayed(model_error)(p, args) for p in parameter_sets)

    df = pd.DataFrame(grid, columns=['deform_part', 'convergence'])
    df['model_error'] = errors
    fn = 'data/misfit_map_%s_%s.csv' % (xsection, metric)
    df.to_csv(fn, index=False)
    print('written to %s' % fn)

    # figure of the model error, relative to the best value on the grid
    z = df.pivot(index='convergence', columns='deform_part', values='model_error')
    fig, ax = pl.subplots(1, 1, figsize=(5, 4))
    relative = z.values / np.nanmin(z.values)
    cf = ax.pcolormesh(z.columns, z.index * 1e3, relative, shading='nearest', cmap='cmc.lapaz',
                       norm=matplotlib.colors.LogNorm(vmin=1.0, vmax=max(2.0, np.nanpercentile(relative, 90))))
    ax.contour(z.columns, z.index * 1e3, relative, levels=[1.05, 1.1, 1.25], colors='white', linewidths=0.8)
    ax.plot(best['deform_part'], best['convergence'] * 1e3, marker='*', color='red', markersize=12, ls='none',
            label='best calibration')
    ax.set_yscale('log')
    ax.set_xlabel('Share of transport along the basal detachment')
    ax.set_ylabel('Total convergence rate (mm/a)')
    ax.set_title('%s, %s' % (xsection.replace('_', ' '), metric), fontsize='medium')
    ax.legend(loc='upper right', fontsize='small')
    cb = fig.colorbar(cf, ax=ax)
    cb.set_label('Model error relative to the minimum')
    fig.tight_layout()
    fn_fig = 'fig/misfit_map_%s_%s.png' % (xsection, metric)
    fig.savefig(fn_fig, dpi=200)
    print('figure saved as %s' % fn_fig)


if __name__ == '__main__':
    main()
