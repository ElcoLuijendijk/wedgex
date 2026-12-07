"""Make the supplementary table of measured and modelled thermochronometer ages.

The table lists, for both cross-sections of the manuscript, every age that is used in
the calibration with its sample location, the distance to the tip of the wedge, the
measured age and its 1 sigma error, the modelled age of the best calibration with the
RMSE and the reference. It combines the projected data files of the cross-sections
with the modelled ages written by wedgex.ipynb
(data/modelled_thermochron_data_<section>_RMSE.csv).

Run from the main wedgex directory:

    python utilities/make_supplementary_table.py

The table is written to data/supplementary_table_thermochron_ages.csv.
"""

import os
import sys

import pandas as pd

# the script is run from the main wedgex directory, which contains the wedgex package
sys.path.insert(0, os.getcwd())
from wedgex.xsections import get_xsection_settings

sections = [("kuru_chu", "Kuru Chu"), ("central_nepal_ghoshal2020", "central Nepal")]
metric = "RMSE"
ghoshal_compilation = "data/source/thermochron_compilation_ghoshal2020.csv"
output_file = "data/supplementary_table_thermochron_ages.csv"

# references of the Kuru Chu data file and the full references
kuru_chu_references = {
    "Long_2012(Tectonics)": "Long et al. (2012)",
    "Coutland_2014(AGU_Publications)": "Coutand et al. (2014)",
    "Grujic_2006(Geology)*1": "Grujic et al. (2006)",
    "Adams_2013(Lithosphere)": "Adams et al. (2013)",
}

# number of decimals of each column in the table
decimals = {
    "longitude": 5,
    "latitude": 5,
    "elevation_m": 0,
    "distance_to_wedge_tip_km": 2,
    "measured_age_Ma": 3,
    "measured_age_error_1s_Ma": 3,
    "modelled_age_Ma": 2,
    "measured_minus_modelled_age_Myr": 2,
}

output_columns = [
    "cross_section",
    "sample",
    "thermochronometer",
    "longitude",
    "latitude",
    "elevation_m",
    "distance_to_wedge_tip_km",
    "measured_age_Ma",
    "measured_age_error_1s_Ma",
    "modelled_age_Ma",
    "measured_minus_modelled_age_Myr",
    "reference",
    "note",
]


def add_input_data(modelled: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Add location, elevation and reference of each age from the model input.

    Ages are matched on thermochronometer, age and distance, because many samples of
    the central Nepal data set have no name.

    Args:
        modelled: Measured and modelled ages written by wedgex.ipynb.
        data: Projected thermochronology data of the cross-section.

    Returns:
        Table of modelled ages with the columns of the model input added.
    """
    data = data.assign(
        thermochronometer=data["system"],
        distance_key=(data["projected_distance_along_xsection"] / 1e3).round(3),
        age_key=data["age"].round(4),
    )
    modelled = modelled.assign(
        distance_key=modelled["distance_to_wedge_tip_km"].round(3),
        age_key=modelled["measured_age_Ma"].round(4),
    )
    keys = ["thermochronometer", "distance_key", "age_key"]
    columns = keys + ["longitude", "latitude", "elevation", "reference"]
    if "sample" in data.columns:
        columns.append("sample")
    merged = modelled.drop(columns="sample").merge(
        data[columns].drop_duplicates(subset=keys), on=keys, how="left"
    )
    if merged["reference"].isna().any() or len(merged) != len(modelled):
        raise ValueError("not all modelled ages could be matched to the model input")
    return merged.drop(columns=["distance_key", "age_key"])


def add_ghoshal_notes(d: pd.DataFrame) -> pd.DataFrame:
    """Add the notes of the compilation of Ghoshal et al. (2020).

    Args:
        d: Table of the central Nepal ages.

    Returns:
        Table with the column note, which marks MAr ages without an error in Table S1.
    """
    c = pd.read_csv(ghoshal_compilation)
    c = c.assign(
        thermochronometer=c["system"],
        lon_key=c["longitude"].round(5),
        lat_key=c["latitude"].round(5),
        age_key=c["age_Ma"].round(4),
    )
    d = d.assign(
        lon_key=d["longitude"].round(5),
        lat_key=d["latitude"].round(5),
        age_key=d["measured_age_Ma"].round(4),
    )
    keys = ["thermochronometer", "lon_key", "lat_key", "age_key"]
    notes = c[keys + ["note"]].drop_duplicates(subset=keys)
    d = d.merge(notes, on=keys, how="left")
    return d.drop(columns=["lon_key", "lat_key", "age_key"])


def main() -> None:
    """Combine the measured and modelled ages of both cross-sections in one table."""
    parts = []
    for xsection, label in sections:
        settings = get_xsection_settings(xsection)
        data = pd.read_csv(settings["thermochron_data_file"])
        modelled = pd.read_csv(
            f"data/modelled_thermochron_data_{xsection}_{metric}.csv"
        )
        d = add_input_data(modelled, data)
        if xsection == "central_nepal_ghoshal2020":
            d = add_ghoshal_notes(d)
        else:
            d["reference"] = d["reference"].map(kuru_chu_references)
            d["note"] = (
                "age and error from the compilation of McQuarrie and Ehlers (2015)"
            )
        d["cross_section"] = label
        d["elevation_m"] = d["elevation"]
        d["measured_minus_modelled_age_Myr"] = (
            d["measured_age_Ma"] - d["modelled_age_Ma"]
        )
        for column in output_columns:
            if column not in d.columns:
                d[column] = None
        d = d[output_columns].sort_values(
            ["thermochronometer", "distance_to_wedge_tip_km"]
        )
        parts.append(d)
        print(f"{label}: {len(d)} ages")

    table = pd.concat(parts, ignore_index=True).round(decimals)
    if table["reference"].isna().any():
        raise ValueError("unknown reference in the Kuru Chu data")
    table.to_csv(output_file, index=False)
    print(f"written {len(table)} ages to {output_file}")


if __name__ == "__main__":
    main()
