"""
Plot the difference between modelled and measured thermochronometer ages against distance along the cross-section.

Clusters of large residuals near individual faults would indicate where deformation is localized, and where the assumption of distributed deformation does not hold. The script reads the tables of measured and modelled ages that are written by wedgex.ipynb (data/modelled_thermochron_data_<cross-section>_<metric>.csv). The positions of the main faults along the cross-sections are shown as vertical lines if they are given in fault_positions below.

Run from the main wedgex directory: python utilities/plot_residuals.py

The figure is saved as fig/residuals.png.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pl
import pandas as pd

# the scripts are run from the main wedgex directory, which contains the lib directory
sys.path.insert(0, os.getcwd())
import wedgex.figure_style

runs = [
    ("kuru_chu", "RMSE", "Kuru Chu"),
    ("central_nepal_ghoshal2020", "RMSE", "central Nepal"),
]

# distance of the main faults from the tip of the wedge along each cross-section (km). TODO: add the positions of the
# MBT, MCT and Kakhtang thrust (Kuru Chu, from Long et al. 2012) and of the MBT and MCT (central Nepal)
fault_positions = {"kuru_chu": {}, "central_nepal_ghoshal2020": {}}

markers = {"AFT": "o", "ZHe": "s", "MAr": "^"}
colors = {"AFT": "tab:blue", "ZHe": "tab:green", "MAr": "tab:orange"}

wedgex.figure_style.set_tektonika_style()

fig, axs = pl.subplots(
    len(runs), 1, figsize=(wedgex.figure_style.text_width, 2.5 * len(runs)), sharex=True
)

for ax, (xsection, metric, label) in zip(axs, runs):
    fn = f"data/modelled_thermochron_data_{xsection}_{metric}.csv"
    if not os.path.exists(fn):
        ax.set_title(f"{label}: no model results found", fontsize="medium")
        continue
    d = pd.read_csv(fn)
    d["residual"] = d["modelled_age_Ma"] - d["measured_age_Ma"]
    for system, g in d.groupby("thermochronometer"):
        ax.errorbar(
            g["distance_to_wedge_tip_km"],
            g["residual"],
            yerr=g["measured_age_error_1s_Ma"],
            marker=markers.get(system, "o"),
            color=colors.get(system, "gray"),
            ls="none",
            label=system,
            markersize=5,
            elinewidth=0.8,
        )
    for fault, position in fault_positions[xsection].items():
        ax.axvline(position, color="gray", ls="--", lw=0.8)
        ax.text(
            position,
            ax.get_ylim()[1],
            fault,
            ha="center",
            va="bottom",
            fontsize="small",
            color="gray",
        )
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Modelled minus measured age (Myr)")
    ax.set_title(f"{label}, calibrated with {metric}", fontsize="medium")
    ax.legend(fontsize="small", frameon=False)

axs[-1].set_xlabel("Distance from the tip of the wedge (km)")
fig.tight_layout()
fig.savefig("fig/residuals.png", dpi=200)
print("figure saved as fig/residuals.png")
