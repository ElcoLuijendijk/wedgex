"""Settings of the cross-sections that can be modelled with wedgex.

Each cross-section is an entry in the dictionary XSECTIONS. The key is the short name
that is used to select the cross-section in the notebooks, for instance
xsection = 'kuru_chu', and in the names of the output files. Each entry contains:

description: one line that describes the location of the cross-section.

references: the sources of the geometry and the data.

thermochron_data_file: csv file with one row per thermochronology age. The file needs
the columns projected_distance_along_xsection (distance of the sample to the tip of
the wedge, in m), system (the thermochronometer, AFT, ZHe or MAr), age and
age_error_1s (both in Ma). See utilities/extract_xsection_data.ipynb and
utilities/prepare_central_nepal_data.py for two ways to make this file.

L: length of the wedge, measured horizontally from the tip of the wedge (m).

alpha: slope of the topographic surface, as elevation gain per horizontal distance
(m/m). This value is positive, the surface rises away from the wedge tip.

beta: slope of the basal detachment, as depth gain per horizontal distance (m/m).
This value is negative, the detachment deepens away from the wedge tip.

reset_age_limit: ages that are equal to or older than this value (Ma) are regarded as
not reset in the wedge and are removed before the model is compared to the data.

The thermal parameters and the kinematic parameters (the velocities) are not part of
these settings. The velocities are either calibrated with wedgex_calibrate.ipynb or
specified by the user in the main notebook wedgex.ipynb.

To add a new cross-section, add an entry with the same keys to XSECTIONS.

The module also contains functions to read the thermochronology data and the results
of the calibration.
"""

import glob
import math
import os

import pandas as pd

XSECTIONS = {
    "kuru_chu": {
        "description": "Kuru Chu cross-section, eastern Bhutan Himalaya",
        "references": "Long et al. (2012), Coutand et al. (2014), "
        "McQuarrie and Ehlers (2015)",
        "thermochron_data_file": "data/thermochron_data_projected.csv",
        "L": 200e3,
        "alpha": 0.034,
        "beta": -0.17,
        "reset_age_limit": 100.0,
    },
    # distance to the Main Frontal Thrust calculated with
    # utilities/prepare_central_nepal_data.py
    # the basal slope follows the planar Main Himalayan Thrust with a dip of 10 degrees
    # the surface slope approximates an elevation of 5 km at 150 km from the Main
    # Frontal Thrust
    # MAr ages above 30 Ma are not reset and are removed
    "central_nepal": {
        "description": "Central Nepal Himalaya, samples between 84 and 85.7 E, "
        "distance measured to the Main Frontal Thrust",
        "references": "compilation of McQuarrie and Ehlers (2017), "
        "basal dip of 10 degrees of Bollinger et al. (2006)",
        "thermochron_data_file": "data/thermochron_data_central_nepal_projected.csv",
        "L": 200e3,
        "alpha": 0.033,
        "beta": -0.176,
        "reset_age_limit": 30.0,
    },
}


def get_xsection_settings(xsection: str) -> dict:
    """Return the settings of one cross-section.

    Args:
        xsection: Short name of the cross-section, one of the keys of XSECTIONS.

    Returns:
        Dictionary with the settings of the cross-section.

    Raises:
        KeyError: If the cross-section is not defined in XSECTIONS.
    """
    if xsection not in XSECTIONS:
        available = ", ".join(XSECTIONS.keys())
        message = (
            f"cross-section '{xsection}' is not defined in lib/xsections.py, "
            f"choose one of: {available}"
        )
        raise KeyError(message)
    return XSECTIONS[xsection]


def describe_xsections() -> str:
    """Return a readable overview of all available cross-sections.

    Returns:
        Text with one block per cross-section, listing the geometry and data file.
    """
    lines = []
    for name, settings in XSECTIONS.items():
        surface_dip = math.degrees(math.atan(settings["alpha"]))
        basal_dip = math.degrees(math.atan(-settings["beta"]))
        lines.append(f"{name}: {settings['description']}")
        lines.append(f"    references: {settings['references']}")
        lines.append(f"    data file: {settings['thermochron_data_file']}")
        lines.append(
            f"    wedge length {settings['L'] / 1e3:0.0f} km, "
            f"surface slope {settings['alpha']} ({surface_dip:0.1f} degrees), "
            f"basal slope {settings['beta']} ({basal_dip:0.1f} degrees), "
            f"ages of {settings['reset_age_limit']:0.0f} Ma or older are removed"
        )
    return "\n".join(lines)


def load_thermochron_data(
    filename: str, reset_age_limit: float | None = None, verbose: bool = True
) -> pd.DataFrame:
    """Read the thermochronology data of a cross-section.

    Args:
        filename: csv file with one row per thermochronology age, see the
            description of thermochron_data_file at the top of this module.
        reset_age_limit: Ages that are equal to or older than this value (Ma) are
            regarded as not reset in the wedge and are removed. Use None to keep
            all ages.
        verbose: Print which thermochronometers are in the file and which ages are
            removed.

    Returns:
        Table with the thermochronology data.
    """
    df = pd.read_csv(filename)
    if verbose:
        print("thermochron data systems in file: ", df["system"].unique())

    if reset_age_limit is not None:
        not_reset = df["age"] >= reset_age_limit
        if verbose:
            print(
                f"removing {not_reset.sum()} of {len(df)} ages that are equal to or "
                f"older than {reset_age_limit} Ma:"
            )
            print(df.loc[not_reset, ["system", "age"]])
        df = df[~not_reset]

    return df


def find_calibration_file(name: str, metric: str) -> str | None:
    """Find the most recent calibration result of a cross-section.

    Args:
        name: Name of the model run, which is the name of the cross-section,
            optionally followed by the name of a model experiment, for instance
            kuru_chu or kuru_chu_detachment_only.
        metric: Misfit metric of the calibration, for instance RMSE or chisq.

    Returns:
        Name of the most recent result file
        data/calibrated_parameters_<name>_<metric>_<date>.csv, or None if there is
        no result.
    """
    pattern = f"data/calibrated_parameters_{name}_{metric}_*.csv"
    candidates = [f for f in glob.glob(pattern) if "all_starting_points" not in f]
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)


def read_best_calibration(filename: str) -> pd.Series:
    """Read the calibrated parameters with the lowest model error.

    Args:
        filename: Calibration result file written by wedgex_calibrate.ipynb.

    Returns:
        Row of the result file with the lowest model error, with the columns
        convergence (m/yr), conv_part, deform_part, vxa and vya (m/yr) and
        model_error.
    """
    df = pd.read_csv(filename)
    return df.loc[df["model_error"].idxmin()]


def read_published_results(filename: str) -> tuple:
    """Read the published model results of McQuarrie and Ehlers (2015).

    These are only available for the Kuru Chu cross-section.

    Args:
        filename: csv file with the distance (column X, km) and the measured and
            modelled AFT, ZHe and MAr ages (Ma).

    Returns:
        The table as it is stored in the file, and a table with one row per
        measured age, with the columns distance, measured_age, modelled_age and
        thermochron_system.
    """
    df = pd.read_csv(filename)
    measured_columns = ["data_AFT", "data_Zhe", "data_ArAr"]
    modelled_columns = ["AFT_model", "Zhe_model", "Ar_Ar_model"]

    tables = []
    for measured_column, modelled_column in zip(measured_columns, modelled_columns):
        ind = df[measured_column].notnull()
        tables.append(
            pd.DataFrame(
                {
                    "distance": df.loc[ind, "X"].values,
                    "measured_age": df.loc[ind, measured_column].values,
                    "modelled_age": df.loc[ind, modelled_column].values,
                    "thermochron_system": measured_column,
                }
            )
        )

    return df, pd.concat(tables, ignore_index=True)
