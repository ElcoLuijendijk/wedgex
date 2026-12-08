"""Settings of the cross-sections that can be modelled with wedgex.

Each cross-section is defined by a settings file in the directory xsections, for
instance xsections/kuru_chu.toml. The name of the file without .toml is the short
name that is used to select the cross-section in the notebooks, for instance
xsection = 'kuru_chu', on the command line and in the names of the output files. To
add a new cross-section, copy one of these files and change the settings. The file
xsections/kuru_chu.toml explains each setting:

description: one line that describes the location of the cross-section.

references: the sources of the geometry and the data.

thermochron_data_file: csv file with one row per thermochronology age, relative to
the main wedgex directory. See data/thermochron_data_template.csv for the format.

wedge_length_km: length of the wedge, measured horizontally from the tip (km).

alpha or surface_slope_degrees: slope of the topographic surface, in m/m or in
degrees. This value is positive, the surface rises away from the wedge tip.

beta or detachment_dip_degrees: slope of the basal detachment, as a negative value in
m/m (the detachment deepens away from the wedge tip) or as a positive dip in degrees.

reset_age_limit_Ma: ages that are equal to or older than this value (Ma) are regarded
as not reset in the wedge and are removed before the model is compared to the data.

The settings are returned as a dictionary with the keys description, references,
thermochron_data_file, L (m), alpha (m/m), beta (m/m), reset_age_limit (Ma) and
settings_file. The thermal parameters and the velocities are not part of these
settings. The velocities are either calibrated with wedgex_calibrate.ipynb or
specified by the user in the main notebook wedgex.ipynb.

The module also contains functions to read the thermochronology data and the results
of the calibration.
"""

import glob
import math
import os
import tomllib

import numpy as np
import pandas as pd

# directory with the settings files of the cross-sections, relative to the main
# wedgex directory
XSECTION_DIR = "xsections"

REQUIRED_SETTINGS = [
    "description",
    "references",
    "thermochron_data_file",
    "wedge_length_km",
    "reset_age_limit_Ma",
]

# columns that the thermochronology data file needs
REQUIRED_COLUMNS = [
    "projected_distance_along_xsection",
    "system",
    "age",
    "age_error_1s",
]

# thermochronometers with kinetic parameters in wedgex/thermochron_functions.py
SUPPORTED_SYSTEMS = ["AFT", "AHe", "ZFT", "ZHe", "MAr"]


def read_xsection_file(filename: str) -> dict:
    """Read and check the settings file of one cross-section.

    Args:
        filename: Settings file (.toml) of the cross-section.

    Returns:
        Dictionary with the settings, with the length of the wedge L in m and the
        slopes alpha and beta in m/m.

    Raises:
        ValueError: If settings are missing or have an invalid value. The message
            names the file and the setting.
    """
    with open(filename, "rb") as settings_file:
        try:
            raw = tomllib.load(settings_file)
        except tomllib.TOMLDecodeError as error:
            message = f"{filename} is not a valid settings file: {error}"
            raise ValueError(message) from error

    problems = [f"the setting {key} is missing" for key in REQUIRED_SETTINGS]
    problems = [p for p, key in zip(problems, REQUIRED_SETTINGS) if key not in raw]

    pairs = [("alpha", "surface_slope_degrees"), ("beta", "detachment_dip_degrees")]
    for slope, degrees in pairs:
        if (slope in raw) == (degrees in raw):
            problems.append(f"give either {slope} or {degrees}, but not both")
    if problems:
        raise ValueError(f"problems in {filename}: " + "; ".join(problems))

    if "alpha" in raw:
        alpha = float(raw["alpha"])
    else:
        alpha = math.tan(math.radians(raw["surface_slope_degrees"]))
    if "beta" in raw:
        beta = float(raw["beta"])
    else:
        beta = -math.tan(math.radians(raw["detachment_dip_degrees"]))

    settings = {
        "description": raw["description"],
        "references": raw["references"],
        "thermochron_data_file": raw["thermochron_data_file"],
        "L": float(raw["wedge_length_km"]) * 1e3,
        "alpha": alpha,
        "beta": beta,
        "reset_age_limit": float(raw["reset_age_limit_Ma"]),
        "settings_file": filename,
    }

    checks = [
        (settings["L"] > 0, "wedge_length_km must be larger than zero"),
        (alpha > 0, "the surface slope must be positive"),
        (
            beta < 0,
            (
                "beta must be negative, or detachment_dip_degrees positive, because "
                "the detachment deepens away from the tip of the wedge"
            ),
        ),
        (settings["reset_age_limit"] > 0, "reset_age_limit_Ma must be positive"),
    ]
    problems = [message for ok, message in checks if not ok]
    if problems:
        raise ValueError(f"problems in {filename}: " + "; ".join(problems))
    return settings


def load_xsections(directory: str = XSECTION_DIR) -> dict:
    """Read the settings files of all cross-sections in a directory.

    Args:
        directory: Directory with one .toml file per cross-section.

    Returns:
        Dictionary with the name of each cross-section as key and its settings as
        value, sorted by name.
    """
    files = sorted(glob.glob(os.path.join(directory, "*.toml")))
    names = [os.path.splitext(os.path.basename(f))[0] for f in files]
    return {name: read_xsection_file(f) for name, f in zip(names, files)}


def get_xsection_settings(xsection: str, directory: str = XSECTION_DIR) -> dict:
    """Return the settings of one cross-section.

    Args:
        xsection: Short name of the cross-section, the name of its settings file
            without .toml.
        directory: Directory with the settings files.

    Returns:
        Dictionary with the settings of the cross-section.

    Raises:
        KeyError: If there is no settings file for the cross-section.
    """
    filename = os.path.join(directory, f"{xsection}.toml")
    if not os.path.exists(filename):
        files = sorted(glob.glob(os.path.join(directory, "*.toml")))
        available = ", ".join(os.path.splitext(os.path.basename(f))[0] for f in files)
        if not available:
            available = (
                f"none, the directory {directory} was not found or is empty. Run "
                "wedgex from the main wedgex directory"
            )
        message = (
            f"cross-section '{xsection}' not found, there is no file {filename}. "
            f"Available cross-sections: {available}"
        )
        raise KeyError(message)
    return read_xsection_file(filename)


def describe_xsections(directory: str = XSECTION_DIR) -> str:
    """Return a readable overview of all available cross-sections.

    Args:
        directory: Directory with the settings files.

    Returns:
        Text with one block per cross-section, listing the geometry and data file.
    """
    lines = []
    for name, settings in load_xsections(directory).items():
        surface_dip = math.degrees(math.atan(settings["alpha"]))
        basal_dip = math.degrees(math.atan(-settings["beta"]))
        lines.append(f"{name}: {settings['description']}")
        lines.append(f"    references: {settings['references']}")
        lines.append(f"    settings file: {settings['settings_file']}")
        lines.append(f"    data file: {settings['thermochron_data_file']}")
        lines.append(
            f"    wedge length {settings['L'] / 1e3:0.0f} km, "
            f"surface slope {settings['alpha']} ({surface_dip:0.1f} degrees), "
            f"basal slope {settings['beta']} ({basal_dip:0.1f} degrees), "
            f"ages of {settings['reset_age_limit']:0.0f} Ma or older are removed"
        )
    return "\n".join(lines)


def check_thermochron_data(
    df: pd.DataFrame,
    wedge_length: float | None = None,
    modelled_systems: list | None = None,
) -> list:
    """Check the thermochronology data for problems that would stop or distort a model.

    Args:
        df: Thermochronology data, as read from the csv file.
        wedge_length: Length of the wedge (m). Samples outside the wedge are
            reported when given.
        modelled_systems: Names of the thermochronometers that are modelled.
            Samples of other thermochronometers are reported when given.

    Returns:
        Warnings, as a list of sentences. Problems that do not stop the model are
        reported here.

    Raises:
        ValueError: If columns are missing, or if the distance, age or age
            uncertainty of a sample is missing or not a valid number.
    """
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        message = (
            f"the thermochronology data file misses the columns {missing_columns}. "
            f"The file needs the columns {REQUIRED_COLUMNS}, see "
            "data/thermochron_data_template.csv for an example."
        )
        raise ValueError(message)

    # line numbers in the csv file, the first line contains the column names
    line_numbers = df.index.to_numpy() + 2

    def lines(bad: np.ndarray) -> list:
        return [int(n) for n in line_numbers[bad]]

    errors = []
    numbers = {}
    for column in ["projected_distance_along_xsection", "age", "age_error_1s"]:
        numbers[column] = pd.to_numeric(df[column], errors="coerce")
        bad = numbers[column].isna().to_numpy()
        if bad.any():
            errors.append(
                f"column {column} has missing or non-numeric values on lines "
                f"{lines(bad)}"
            )
    bad = df["system"].isna().to_numpy()
    if bad.any():
        errors.append(f"column system has missing values on lines {lines(bad)}")
    bad = (numbers["age_error_1s"] <= 0).to_numpy()
    if bad.any():
        errors.append(
            "the age uncertainty age_error_1s must be larger than zero, "
            f"which is not the case on lines {lines(bad)}"
        )
    bad = (numbers["age"] < 0).to_numpy()
    if bad.any():
        errors.append(f"negative ages on lines {lines(bad)}")
    if errors:
        raise ValueError("problems in the thermochronology data:\n" + "\n".join(errors))

    warnings = []
    systems = list(df["system"].unique())
    unsupported = [x for x in systems if x not in SUPPORTED_SYSTEMS]
    if unsupported:
        warnings.append(
            f"the thermochronometers {unsupported} are not known to wedgex, which "
            f"has kinetic parameters for {SUPPORTED_SYSTEMS}. Check the spelling in "
            "the column system."
        )
    if modelled_systems is not None:
        not_modelled = [x for x in systems if x not in modelled_systems]
        if not_modelled:
            warnings.append(
                f"the data contain ages of {not_modelled}, which are not in "
                "thermochron_systems. These ages are not used."
            )
    distance = df["projected_distance_along_xsection"]
    outside = (distance < 0).sum()
    if wedge_length is not None:
        outside += (distance > wedge_length).sum()
    if outside > 0:
        warnings.append(
            f"{outside} samples lie outside the wedge, i.e. at a negative distance "
            "or further from the tip than the length of the wedge. Check the "
            "distances, which should be in m, and the length of the wedge."
        )
    return warnings


def load_thermochron_data(
    filename: str,
    reset_age_limit: float | None = None,
    wedge_length: float | None = None,
    modelled_systems: list | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Read and check the thermochronology data of a cross-section.

    Args:
        filename: csv file with one row per thermochronology age, see the
            description of thermochron_data_file at the top of this module.
        reset_age_limit: Ages that are equal to or older than this value (Ma) are
            regarded as not reset in the wedge and are removed. Use None to keep
            all ages.
        wedge_length: Length of the wedge (m), used to check the sample locations.
        modelled_systems: Names of the thermochronometers that are modelled. Ages
            of other thermochronometers are removed. Use None to keep all ages.
        verbose: Print which thermochronometers are in the file, which ages are
            removed and the warnings of the data check.

    Returns:
        Table with the thermochronology data.

    Raises:
        ValueError: If the data contain problems that stop the model, see
            check_thermochron_data.
    """
    df = pd.read_csv(filename)
    warnings = check_thermochron_data(df, wedge_length, modelled_systems)
    if verbose:
        print("thermochron data systems in file: ", list(df["system"].unique()))
        for warning in warnings:
            print("warning: " + warning)

    if modelled_systems is not None:
        df = df[df["system"].isin(modelled_systems)]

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
        model_error. Negative accretion velocities vxa and vya are set to zero,
        because the calibration with limit_params=True runs the model with zero
        accretion for negative values.
    """
    df = pd.read_csv(filename)
    best = df.loc[df["model_error"].idxmin()].copy()
    for name in ["vxa", "vya"]:
        if name in best.index:
            best[name] = max(best[name], 0.0)
    return best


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
