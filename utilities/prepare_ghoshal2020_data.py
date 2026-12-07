"""Prepare the central Nepal data set of Ghoshal et al. (2020) for wedgex.

Ghoshal et al. (2020, Tectonics 39, e2020TC006399) compared thermochronometer ages
with thermo-kinematic models of balanced cross-sections along the Budhi Gandaki and
Trishuli valleys in central Nepal. Their supporting information Table S1 lists all
ages that they used, with coordinates: their new MAr and ZHe ages and published
ages within 50 km of the two section lines. This script converts Table S1 so that
the analytical solution can be compared with their model on the same data.

Steps:

1. With the option --from-spreadsheet, read Table S1 (file
   tect21388-sup-0003-2020tc006399-ts01.xlsx of the supporting information, not part
   of the repository) and write all ages to
   data/source/thermochron_compilation_ghoshal2020.csv. Errors are converted from
   2 sigma to 1 sigma. Elevations of the new ZHe samples are taken from Table S3,
   if that file is in the same directory. MAr ages without an error in Table S1 get
   an error of 0.2 Ma (1 sigma), the median error of the MAr ages of Herman et al.
   (2010, Table 1); these values are marked in the column note. The model error
   based on the RMSE does not use the errors.
2. Read the compilation and write the bedrock ages to
   data/thermochron_data_ghoshal2020.csv. The detrital MAr ages (first quartile of
   detrital ages from river sediment, Wobus et al. 2003 and 2006) are not used,
   because the analytical solution models bedrock samples.
3. Calculate the shortest distance of each sample to the trace of the Main Frontal
   Thrust in data/mft_central_nepal.geojson, as for the central Nepal data set
   (utilities/prepare_central_nepal_data.py), and write the result to
   data/thermochron_data_ghoshal2020_projected.csv.

Run from the main wedgex directory:

    python utilities/prepare_ghoshal2020_data.py
    python utilities/prepare_ghoshal2020_data.py --from-spreadsheet --si-dir <dir>

Requires pandas and pyproj, and openpyxl for the option --from-spreadsheet.
"""

import argparse
import os
import sys

import pandas as pd

# the scripts are run from the main wedgex directory, which contains the wedgex package
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "utilities"))
import prepare_central_nepal_data as central_nepal

table_s1 = "tect21388-sup-0003-2020tc006399-ts01.xlsx"
table_s3 = "tect21388-sup-0005-2020tc006399-ts03.xlsx"
default_si_dir = "manuscript/literature/Ghoshal2020"
compilation_file = "data/source/thermochron_compilation_ghoshal2020.csv"
mft_file = "data/mft_central_nepal.geojson"

source_reference = "Ghoshal et al. (2020), Tectonics 39, Table S1"

# error (1 sigma, Ma) for MAr ages without an error in Table S1
default_mar_error_1s = 0.2

# references as written in Table S1 and the full references
reference_names = {
    "Copeland91": "Copeland et al. (1991)",
    "harrison": "Harrison et al., as listed in Table S1",
    "Herman et al 2010": "Herman et al. (2010)",
    "Herman et al. 2010": "Herman et al. (2010)",
    "Herman et al., 2010": "Herman et al. (2010)",
    "Macfarlane et al.Tect.1993": "Macfarlane (1993), Tectonics",
    "This publication": "Ghoshal et al. (2020)",
    "Wobus et al., 2003": "Wobus et al. (2003)",
    "Wobus et al., 2006": "Wobus et al. (2006)",
    "Robert et al. 2009": "Robert et al., listed as 2009 in Table S1",
}

compilation_columns = [
    "sample",
    "longitude",
    "latitude",
    "elevation_m",
    "age_Ma",
    "age_error_1s_Ma",
    "system",
    "sample_type",
    "reference",
    "note",
]


def read_table_s1(si_dir: str) -> pd.DataFrame:
    """Read all ages of Table S1 of Ghoshal et al. (2020).

    Args:
        si_dir: Directory with the supporting information files.

    Returns:
        Table with one row per age in the columns of the compilation.
    """
    fn = os.path.join(si_dir, table_s1)
    parts = []

    mar = pd.read_excel(fn, sheet_name="MArData").dropna(subset=["Longitude"])
    error_2s = pd.to_numeric(mar["Error (2σ)"], errors="coerce")
    missing = error_2s.isna()
    parts.append(
        pd.DataFrame(
            {
                "sample": mar["ID"].astype(str).str.strip().replace("", None),
                "longitude": mar["Longitude"],
                "latitude": mar["Latitude"],
                "elevation_m": mar["Elevation (m)"],
                "age_Ma": mar["Age (Ma)"],
                "age_error_1s_Ma": (error_2s / 2.0).where(
                    ~missing, default_mar_error_1s
                ),
                "system": "MAr",
                "sample_type": mar["Type"].str.rstrip("*").str.lower(),
                "reference": mar["Article"],
                "note": missing.map(
                    {
                        True: f"no error in Table S1, error set to {default_mar_error_1s:0.1f} Ma",
                        False: "",
                    }
                ),
            }
        )
    )

    zhe = pd.read_excel(fn, sheet_name="ZHeData").dropna(subset=["Longitude"])
    parts.append(
        pd.DataFrame(
            {
                "sample": zhe["ID"].str.replace(" ", "-"),
                "longitude": zhe["Longitude"],
                "latitude": zhe["Latitude"],
                "elevation_m": None,
                "age_Ma": zhe["Age (Ma)"],
                "age_error_1s_Ma": zhe["Error (2σ)"] / 2.0,
                "system": "ZHe",
                "sample_type": "bedrock",
                "reference": zhe["Article"],
                "note": "",
            }
        )
    )

    aft = pd.read_excel(fn, sheet_name="AFTData").dropna(subset=["Longitude"])
    parts.append(
        pd.DataFrame(
            {
                "sample": aft["ID"],
                "longitude": aft["Longitude"],
                "latitude": aft["Latitude"],
                "elevation_m": None,
                "age_Ma": aft["Age (Ma)"],
                "age_error_1s_Ma": aft["Error - 1σ (Ma)"],
                "system": "AFT",
                "sample_type": "bedrock",
                "reference": aft["Article"],
                "note": "",
            }
        )
    )

    d = pd.concat(parts, ignore_index=True)
    d["reference"] = (
        d["reference"].str.strip().map(reference_names).fillna(d["reference"])
        + ", compiled in "
        + source_reference
    )
    d["reference"] = d["reference"].str.replace(
        "Ghoshal et al. (2020), compiled in ", ""
    )
    return d


def add_elevations_table_s3(d: pd.DataFrame, si_dir: str) -> pd.DataFrame:
    """Add the elevations of the new ZHe samples from Table S3.

    Args:
        d: Compilation of Table S1.
        si_dir: Directory with the supporting information files.

    Returns:
        Compilation with elevations of the new ZHe samples where available.
    """
    fn = os.path.join(si_dir, table_s3)
    if not os.path.exists(fn):
        print("Table S3 not found, the ZHe samples have no elevation")
        return d
    s3 = pd.read_excel(fn, sheet_name="Data summary")
    names = s3["Sample name"].astype(str).str.replace(" ", "")
    elevation = dict(zip(names, s3["Elevation (m)"]))
    is_zhe = d["system"] == "ZHe"
    d.loc[is_zhe, "elevation_m"] = d.loc[is_zhe, "sample"].map(elevation)
    return d


def read_compilation(fn: str) -> pd.DataFrame:
    """Read the bedrock ages of the compilation in the format used by wedgex.

    Args:
        fn: Compilation file.

    Returns:
        Table in the column format of the central Nepal data set.
    """
    c = pd.read_csv(fn)
    c = c.loc[c["sample_type"] == "bedrock"]
    d = pd.DataFrame(
        {
            "figure": source_reference,
            "cross-section_name": "Central Nepal, Ghoshal et al. (2020)",
            "sample": c["sample"],
            "longitude": c["longitude"],
            "latitude": c["latitude"],
            "elevation": c["elevation_m"],
            "age": c["age_Ma"],
            "age_error_1s": c["age_error_1s_Ma"],
            "system": c["system"],
            "reference": c["reference"],
        }
    )
    for column in central_nepal.output_columns:
        if column not in d.columns:
            d[column] = None
    return d[central_nepal.output_columns]


def main() -> None:
    """Convert Table S1 and project the samples onto the Main Frontal Thrust."""
    parser = argparse.ArgumentParser(
        description="Prepare the data set of Ghoshal et al. (2020) for wedgex"
    )
    parser.add_argument("--from-spreadsheet", action="store_true")
    parser.add_argument("--si-dir", default=default_si_dir)
    parser.add_argument("--output-dir", default="data")
    arguments = parser.parse_args()

    data_file = os.path.join(arguments.output_dir, "thermochron_data_ghoshal2020.csv")
    projected_file = os.path.join(
        arguments.output_dir, "thermochron_data_ghoshal2020_projected.csv"
    )

    if arguments.from_spreadsheet:
        print(f"step 0: reading Table S1 in {arguments.si_dir}")
        c = read_table_s1(arguments.si_dir)
        c = add_elevations_table_s3(c, arguments.si_dir)
        os.makedirs(os.path.dirname(compilation_file), exist_ok=True)
        c[compilation_columns].to_csv(compilation_file, index=False)
        print(f"written {len(c)} ages to {compilation_file}")

    print(f"step 1: reading the bedrock ages of {compilation_file}")
    d = read_compilation(compilation_file)
    d.to_csv(data_file, index=False)
    print(f"written {len(d)} ages to {data_file}")

    print("step 2: calculating the distance of the samples to the Main Frontal Thrust")
    d = central_nepal.project_samples(pd.read_csv(data_file), mft_file)
    d.to_csv(projected_file, index=False)
    print("distance to the Main Frontal Thrust (km) per thermochronometer:")
    summary = d.groupby("system")["projected_distance_along_xsection"].describe()
    print((summary.drop(columns="count") / 1e3).round(1))
    print(f"written to {projected_file}")


if __name__ == "__main__":
    main()
