"""Calculate the model error per thermochronometer system.

Ghoshal et al. (2020, Tectonics 39, e2020TC006399, Text S1) quantify the fit of their
thermo-kinematic models with the root mean square error (RMSE) of each
thermochronometer system and report the mean of these values. This script calculates
the same measure for the calibrated wedgex models, so that the fit can be compared
directly with their models. It reads the tables of measured and modelled ages that
are written by wedgex.ipynb (data/modelled_thermochron_data_<section>_<metric>.csv).

Ghoshal et al. (2020) average the modelled ages over a window of 1 km on each side of
a sample. The modelled ages of wedgex change smoothly with distance, so this is not
needed here.

Run from the main wedgex directory:

    python utilities/rmse_per_system.py
"""

import os

import numpy as np
import pandas as pd

runs = [("kuru_chu", "RMSE"), ("central_nepal_ghoshal2020", "RMSE")]


def rmse_per_system(d: pd.DataFrame) -> pd.DataFrame:
    """Return the number of ages, mean error and RMSE of each system.

    Args:
        d: Table of measured and modelled ages written by wedgex.ipynb.

    Returns:
        Table with the columns n, ME and RMSE (Ma) for each thermochronometer,
        where the error is the measured minus the modelled age.
    """
    residual = d["measured_age_Ma"] - d["modelled_age_Ma"]
    grouped = residual.groupby(d["thermochronometer"])
    return pd.DataFrame(
        {
            "n": grouped.size(),
            "ME": grouped.mean(),
            "RMSE": grouped.apply(lambda r: np.sqrt(np.mean(r**2))),
        }
    )


def main() -> None:
    """Print the RMSE of each system and their mean for each model run."""
    for xsection, metric in runs:
        fn = f"data/modelled_thermochron_data_{xsection}_{metric}.csv"
        if not os.path.exists(fn):
            print(f"{fn} not found, run wedgex.ipynb for this cross-section first")
            continue
        d = pd.read_csv(fn)
        table = rmse_per_system(d)
        residual = d["measured_age_Ma"] - d["modelled_age_Ma"]
        print(f"{xsection}, calibrated with {metric}:")
        print(table.round(2).to_string())
        print(f"mean of the RMSE of each system: {table['RMSE'].mean():.2f} Ma")
        print(f"RMSE of all ages: {np.sqrt(np.mean(residual**2)):.2f} Ma\n")


if __name__ == "__main__":
    main()
