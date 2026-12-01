"""
Combine the misfit maps of both cross-sections and both measures of model fit in one figure.

The script reads the model errors written by utilities/misfit_map.py (data/misfit_map_<cross-section>_<metric>.csv) and the best calibrations (data/calibrated_parameters_<cross-section>_<metric>_<date>.csv). The model error is shown relative to the lowest value on the grid.

Run from the main wedgex directory: python utilities/plot_misfit_maps.py

The figure is saved as fig/misfit_maps.png and fig/misfit_maps.pdf.
"""

import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

xsections = [('kuru_chu', 'Kuru Chu'), ('central_nepal', 'central Nepal')]
metrics = [('RMSE', 'RMSE'), ('chisq', r'$\chi^2$')]
contour_levels = [1.05, 1.1, 1.25]

fig, axs = pl.subplots(2, 2, figsize=(8, 6.5), sharex=True, sharey=True, layout='constrained')

for i, (xsection, xs_label) in enumerate(xsections):
    for j, (metric, metric_label) in enumerate(metrics):
        ax = axs[i, j]
        fn = 'data/misfit_map_%s_%s.csv' % (xsection, metric)
        if not os.path.exists(fn):
            ax.set_title('%s, %s: no results' % (xs_label, metric_label), fontsize='medium')
            continue
        df = pd.read_csv(fn)
        z = df.pivot(index='convergence', columns='deform_part', values='model_error')
        relative = z.values / np.nanmin(z.values)
        cf = ax.pcolormesh(z.columns, z.index * 1e3, relative, shading='nearest', cmap='viridis',
                           norm=matplotlib.colors.LogNorm(vmin=1.0, vmax=10.0))
        ax.contour(z.columns, z.index * 1e3, relative, levels=contour_levels, colors='white', linewidths=0.8)

        files = [f for f in glob.glob('data/calibrated_parameters_%s_%s_*.csv' % (xsection, metric))
                 if 'all_starting_points' not in f]
        if files:
            best = pd.read_csv(max(files, key=os.path.getmtime)).sort_values('model_error').iloc[0]
            ax.plot(best['deform_part'], best['convergence'] * 1e3, marker='*', color='red', markersize=11,
                    ls='none', label='best calibration')

        ax.set_yscale('log')
        ax.set_title('%s, %s' % (xs_label, metric_label), fontsize='medium')
        ax.text(0.02, 0.98, 'abcd'[i * 2 + j], transform=ax.transAxes, ha='left', va='top', fontweight='bold',
                color='white')

axs[0, 0].legend(loc='upper right', fontsize='small')
fig.supxlabel('Share of transport along the basal detachment')
fig.supylabel('Total convergence rate (mm/a)')
cb = fig.colorbar(cf, ax=axs, shrink=0.6, extend='max')
cb.set_label('Model error relative to the minimum')

for ext in ['png', 'pdf']:
    fig.savefig('fig/misfit_maps.%s' % ext, dpi=200)
print('figure saved as fig/misfit_maps.png and fig/misfit_maps.pdf')
