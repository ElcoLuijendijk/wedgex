"""
Combine the misfit maps of both cross-sections in one figure with three panels.

The panels show Kuru Chu calibrated with the RMSE and with chisq, and central Nepal (data set of Ghoshal et al. 2020) calibrated with the RMSE. Central Nepal has no chisq map, because 40 MAr ages of Table S1 of Ghoshal et al. (2020) have no error.

The script reads the model errors written by utilities/misfit_map.py (data/misfit_map_<cross-section>_<metric>.csv) and the best calibrations (data/calibrated_parameters_<cross-section>_<metric>_<date>.csv). The model error is shown relative to the lowest value on the grid. The vertical axis shows the convergence of the overriding plate, (1 - conv_part) times the total convergence rate, which is exact because conv_part is fixed at the calibrated value in each map.

Run from the main wedgex directory: python utilities/plot_misfit_maps.py

The figure is saved as fig/misfit_maps.png and fig/misfit_maps.pdf.
"""

import os
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
from cmcrameri import cm

# the scripts are run from the main wedgex directory, which contains the lib directory
sys.path.insert(0, os.getcwd())
import wedgex.figure_style
from wedgex.xsections import find_calibration_file, read_best_calibration

# cross-section, label, metric and label of the metric of each panel. The data set of
# Ghoshal et al. (2020) contains MAr ages without errors, so it is only calibrated with
# the RMSE
panels = [
    ("kuru_chu", "Kuru Chu", "RMSE", "RMSE"),
    ("kuru_chu", "Kuru Chu", "chisq", r"$\chi^2$"),
    ("central_nepal_ghoshal2020", "central Nepal", "RMSE", "RMSE"),
]
contour_levels = [1.05, 1.1, 1.25]

# upper limit of the color scale, relative to the minimum model error, which shows the detail near the optimum
max_relative_error = 3.0

wedgex.figure_style.set_tektonika_style()

fig, axs = pl.subplots(
    1,
    len(panels),
    figsize=(wedgex.figure_style.text_width, wedgex.figure_style.text_width * 0.42),
    sharex=True,
    layout="constrained",
)

# the panels of the same cross-section share the vertical axis
axs[1].sharey(axs[0])

# vertical extent of the maps of each cross-section, which differs slightly between the
# panels because the share of underthrusting differs between the calibrations
section_limits = {xsection: [0.0, np.inf] for xsection, _, _, _ in panels}

for i, (xsection, xs_label, metric, metric_label) in enumerate(panels):
    ax = axs[i]
    fn = f"data/misfit_map_{xsection}_{metric}.csv"
    if not os.path.exists(fn):
        ax.axis("off")
        continue
    calibration_file = find_calibration_file(xsection, metric)
    if calibration_file is None:
        ax.set_title(f"{xs_label}, {metric_label}: no calibration", fontsize="medium")
        continue
    best = read_best_calibration(calibration_file)
    # the share of underthrusting (conv_part) is fixed in the map, so the convergence of the
    # overriding plate is a constant fraction of the total convergence rate
    overriding_fraction = 1.0 - best["conv_part"]

    df = pd.read_csv(fn)
    z = df.pivot(index="convergence", columns="deform_part", values="model_error")
    relative = z.values / np.nanmin(z.values)
    overriding_convergence = z.index * overriding_fraction * 1e3
    cf = ax.pcolormesh(
        z.columns,
        overriding_convergence,
        relative,
        shading="nearest",
        cmap=cm.lapaz,
        norm=matplotlib.colors.LogNorm(vmin=1.0, vmax=max_relative_error),
    )
    ax.contour(
        z.columns,
        overriding_convergence,
        relative,
        levels=contour_levels,
        colors="white",
        linewidths=0.8,
    )
    limits = section_limits[xsection]
    limits[0] = max(limits[0], overriding_convergence.min())
    limits[1] = min(limits[1], overriding_convergence.max())
    ax.plot(
        best["deform_part"],
        best["convergence"] * overriding_fraction * 1e3,
        marker="*",
        color="red",
        markersize=8,
        ls="none",
        label="best calibration",
    )

    ax.set_yscale("log")
    ax.set_yticks([2, 3, 5, 10, 20, 50])
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_title(f"{xs_label}, {metric_label}", fontsize="medium")
    ax.text(
        0.02,
        0.98,
        "abc"[i],
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontweight="bold",
    )

for ax, (xsection, _, _, _) in zip(axs, panels):
    y_min, y_max = section_limits[xsection]
    if np.isfinite(y_max):
        ax.set_ylim(y_min, y_max)

axs[0].legend(loc="upper right", fontsize="small")
fig.supxlabel("Share of transport along the basal detachment")
fig.supylabel("Convergence of the overriding plate (mm/a)")
cb = fig.colorbar(cf, ax=axs, shrink=0.6, extend="max")
cb.set_ticks([1.0, 1.5, 2.0, 3.0])
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%0.1f"))
cb.ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
cb.set_label("Model error relative to the minimum")

for ext in ["png", "pdf"]:
    fig.savefig(f"fig/misfit_maps.{ext}", dpi=200)
print("figure saved as fig/misfit_maps.png and fig/misfit_maps.pdf")
