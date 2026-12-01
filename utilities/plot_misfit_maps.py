"""
Combine the misfit maps of both cross-sections and both measures of model fit in one figure.

The script reads the model errors written by utilities/misfit_map.py (data/misfit_map_<cross-section>_<metric>.csv) and the best calibrations (data/calibrated_parameters_<cross-section>_<metric>_<date>.csv). The model error is shown relative to the lowest value on the grid.

Run from the main wedgex directory: python utilities/plot_misfit_maps.py

The figure is saved as fig/misfit_maps.png and fig/misfit_maps.pdf.
"""

import glob
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
from cmcrameri import cm

# the scripts are run from the main wedgex directory, which contains the lib directory
sys.path.insert(0, os.getcwd())
import lib.figure_style

xsections = [('kuru_chu', 'Kuru Chu'), ('central_nepal', 'central Nepal')]
metrics = [('RMSE', 'RMSE'), ('chisq', r'$\chi^2$')]
contour_levels = [1.05, 1.1, 1.25]

# upper limit of the color scale, relative to the minimum model error, which shows the detail near the optimum
max_relative_error = 3.0

lib.figure_style.set_tektonika_style()

fig, axs = pl.subplots(2, 2, figsize=(lib.figure_style.text_width, lib.figure_style.text_width * 0.8), sharex=True, sharey=True, layout='constrained')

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
        cf = ax.pcolormesh(z.columns, z.index * 1e3, relative, shading='nearest', cmap=cm.lapaz,
                           norm=matplotlib.colors.LogNorm(vmin=1.0, vmax=max_relative_error))
        ax.contour(z.columns, z.index * 1e3, relative, levels=contour_levels, colors='white', linewidths=0.8)

        files = [f for f in glob.glob('data/calibrated_parameters_%s_%s_*.csv' % (xsection, metric))
                 if 'all_starting_points' not in f]
        if files:
            best = pd.read_csv(max(files, key=os.path.getmtime)).sort_values('model_error').iloc[0]
            ax.plot(best['deform_part'], best['convergence'] * 1e3, marker='*', color='red', markersize=8,
                    ls='none', label='best calibration')

        ax.set_yscale('log')
        ax.set_yticks([3, 5, 10, 20, 50])
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title('%s, %s' % (xs_label, metric_label), fontsize='medium')
        ax.text(0.02, 0.98, 'abcd'[i * 2 + j], transform=ax.transAxes, ha='left', va='top', fontweight='bold')

axs[0, 0].legend(loc='upper right', fontsize='small')
fig.supxlabel('Share of transport along the basal detachment')
fig.supylabel('Total convergence rate (mm/a)')
cb = fig.colorbar(cf, ax=axs, shrink=0.6, extend='max')
cb.set_ticks([1.0, 1.5, 2.0, 3.0])
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%0.1f'))
cb.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
cb.set_label('Model error relative to the minimum')

for ext in ['png', 'pdf']:
    fig.savefig('fig/misfit_maps.%s' % ext, dpi=200)
print('figure saved as fig/misfit_maps.png and fig/misfit_maps.pdf')
