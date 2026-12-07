"""Command line interface of wedgex.

Examples, run from the main wedgex directory:

    wedgex list
    wedgex check-data --xsection central_nepal_ghoshal2020
    wedgex check-data my_data.csv --wedge-length 150
    wedgex project-data samples.csv frontal_thrust.geojson --mode front
    wedgex calibrate --xsection kuru_chu --metric chisq --n-jobs 4
    wedgex misfit-map --xsection central_nepal_ghoshal2020 --metric RMSE

Without installing wedgex, use python -m wedgex instead of wedgex.
"""

import argparse
import os
import runpy
import sys

from wedgex import projection, xsections

CALIBRATION_SCRIPT = "wedgex_calibrate.py"
MISFIT_MAP_SCRIPT = "utilities/misfit_map.py"


def list_xsections(args: argparse.Namespace) -> int:
    """Print the cross-sections that are defined in the directory xsections.

    Args:
        args: Parsed command line arguments, not used.

    Returns:
        Exit code, zero.
    """
    print(xsections.describe_xsections())
    return 0


def check_data(args: argparse.Namespace) -> int:
    """Check a thermochronology data file and report problems.

    Args:
        args: Parsed command line arguments with the data file, the name of a
            cross-section and the length of the wedge (km).

    Returns:
        Exit code, zero if the data can be used and one if not.
    """
    filename = args.file
    wedge_length = None
    reset_age_limit = None
    if args.xsection is not None:
        settings = xsections.get_xsection_settings(args.xsection)
        wedge_length = settings["L"]
        reset_age_limit = settings["reset_age_limit"]
        if filename is None:
            filename = settings["thermochron_data_file"]
    if args.wedge_length is not None:
        wedge_length = args.wedge_length * 1e3
    if filename is None:
        print("give a data file or the name of a cross-section with --xsection")
        return 1

    try:
        df = xsections.load_thermochron_data(filename, wedge_length=wedge_length)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}")
        return 1

    # ages that can be modelled: known thermochronometers, reset in the wedge
    usable = df["system"].isin(xsections.SUPPORTED_SYSTEMS)
    if reset_age_limit is not None:
        usable &= df["age"] < reset_age_limit
    print(f"{filename}: {usable.sum()} of {len(df)} ages can be modelled")
    return 0


def project_data(args: argparse.Namespace) -> int:
    """Calculate the distance of each sample to the tip of the wedge.

    Args:
        args: Parsed command line arguments with the sample file, the line file and
            the projection options.

    Returns:
        Exit code, zero if the distances were calculated and one if not.
    """
    import pandas as pd

    output = args.output
    if output is None:
        output = os.path.splitext(args.samples)[0] + "_projected.csv"

    try:
        samples = pd.read_csv(args.samples)
        line = projection.read_line(args.line, name=args.line_name)
        projected = projection.project_samples(samples, line, args.mode, args.crs)
    except (ValueError, ImportError, FileNotFoundError, KeyError) as error:
        print(f"error: {error}")
        return 1

    if args.max_distance is not None:
        close = projected["distance_to_line"] <= args.max_distance * 1e3
        print(
            f"{(~close).sum()} of {len(projected)} samples are further than "
            f"{args.max_distance} km from the line and are left out"
        )
        projected = projected.loc[close]

    projected.to_csv(output, index=False)
    distance_km = projected["projected_distance_along_xsection"] / 1e3
    print(f"written {len(projected)} samples to {output}")
    if "system" in projected.columns:
        print("distance to the tip of the wedge (km) per thermochronometer:")
        summary = distance_km.groupby(projected["system"]).describe()
        print(summary[["count", "min", "mean", "max"]].round(1).to_string())
    print(
        "check the distances, then add the file to the settings of a cross-section "
        "in the directory xsections"
    )
    return 0


def run_script(script: str, settings: dict) -> int:
    """Run one of the wedgex scripts with settings in environment variables.

    Args:
        script: Script in the main wedgex directory.
        settings: Names and values of the environment variables.

    Returns:
        Exit code, zero if the script ran and one if the script was not found.
    """
    if not os.path.exists(script):
        print(
            f"error: {script} not found, run this command from the main wedgex "
            "directory"
        )
        return 1

    for name, value in settings.items():
        os.environ[name] = str(value)

    # the parallel model runs are separate processes, which need to find the
    # wedgex package when it is not installed
    paths = [os.getcwd(), os.environ.get("PYTHONPATH", "")]
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
    sys.path.insert(0, os.getcwd())

    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as error:
        return int(error.code or 0)
    return 0


def calibrate(args: argparse.Namespace) -> int:
    """Calibrate the velocities of the wedge with wedgex_calibrate.py.

    The options are passed to the calibration script as environment variables.

    Args:
        args: Parsed command line arguments with the calibration options.

    Returns:
        Exit code, zero if the calibration ran and one if the calibration script
        was not found.
    """
    xsections.get_xsection_settings(args.xsection)
    settings = {
        "WEDGEX_XSECTION": args.xsection,
        "WEDGEX_CALIBRATION_METRIC": args.metric,
        "WEDGEX_N_JOBS": args.n_jobs,
        "WEDGEX_EXPERIMENT": args.experiment,
        "WEDGEX_MAX_CONVERGENCE": args.max_convergence / 1e3,
    }
    if args.fixed_convergence is not None:
        settings["WEDGEX_FIXED_CONVERGENCE"] = args.fixed_convergence / 1e3
    if args.heat_production is not None:
        settings["WEDGEX_HEAT_PRODUCTION"] = args.heat_production
    if args.e_folding_depth is not None:
        settings["WEDGEX_E_FOLDING_DEPTH"] = args.e_folding_depth * 1e3
    return run_script(CALIBRATION_SCRIPT, settings)


def misfit_map(args: argparse.Namespace) -> int:
    """Calculate the model error on a grid of two velocity parameters.

    Runs utilities/misfit_map.py, which needs the result of a calibration.

    Args:
        args: Parsed command line arguments with the cross-section, metric and
            number of parallel model runs.

    Returns:
        Exit code, zero if the misfit map was calculated and one if not.
    """
    xsections.get_xsection_settings(args.xsection)
    settings = {
        "WEDGEX_XSECTION": args.xsection,
        "WEDGEX_CALIBRATION_METRIC": args.metric,
        "WEDGEX_N_JOBS": args.n_jobs,
    }
    return run_script(MISFIT_MAP_SCRIPT, settings)


def build_parser() -> argparse.ArgumentParser:
    """Define the commands and options of the command line interface.

    Returns:
        The argument parser.
    """
    parser = argparse.ArgumentParser(
        prog="wedgex",
        description="Exhumation of an orogenic wedge and thermochronology. Run the "
        "commands from the main wedgex directory, which contains the data.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    parser_list = commands.add_parser("list", help="list the available cross-sections")
    parser_list.set_defaults(function=list_xsections)

    parser_check = commands.add_parser(
        "check-data", help="check a thermochronology data file"
    )
    parser_check.add_argument("file", nargs="?", help="csv file with the data")
    parser_check.add_argument(
        "--xsection", help="check the data file of this cross-section"
    )
    parser_check.add_argument(
        "--wedge-length", type=float, help="length of the wedge (km)"
    )
    parser_check.set_defaults(function=check_data)

    parser_project = commands.add_parser(
        "project-data",
        help="calculate the distance of samples to the tip of the wedge from their "
        "longitude and latitude",
        description="Calculate the distance of each sample to the tip of the wedge, "
        "which the model needs in the column projected_distance_along_xsection. "
        "With --mode front this is the shortest distance to the trace of the frontal "
        "thrust. With --mode section the samples are projected onto a cross-section "
        "line, and the distance is measured along the line from its first point, "
        "which should be the tip of the wedge. Needs the module pyproj.",
    )
    parser_project.add_argument(
        "samples", help="csv file with the samples, with columns longitude, latitude"
    )
    parser_project.add_argument(
        "line",
        help="GeoJSON file with the line, or a csv file with the columns longitude "
        "and latitude with one row per point of the line",
    )
    parser_project.add_argument(
        "--mode",
        choices=["front", "section"],
        default="front",
        help="distance to the frontal thrust (front, default) or along a "
        "cross-section line (section)",
    )
    parser_project.add_argument(
        "--max-distance",
        type=float,
        help="leave out samples that are further from the line than this (km)",
    )
    parser_project.add_argument(
        "--line-name", help="name of the line, if the GeoJSON file has several lines"
    )
    parser_project.add_argument(
        "--crs",
        help="projected coordinate system in m, such as EPSG:32645 (default: the "
        "UTM zone of the samples)",
    )
    parser_project.add_argument(
        "--output", help="output file (default: the sample file + _projected.csv)"
    )
    parser_project.set_defaults(function=project_data)

    parser_cal = commands.add_parser(
        "calibrate",
        help="find the velocities that fit the data best, this can take hours",
    )
    parser_cal.add_argument(
        "--xsection", default="kuru_chu", help="cross-section (default kuru_chu)"
    )
    parser_cal.add_argument(
        "--metric",
        default="RMSE",
        choices=["RMSE", "chisq"],
        help="misfit metric, RMSE or the error-weighted chisq (default RMSE)",
    )
    parser_cal.add_argument(
        "--n-jobs",
        type=int,
        default=4,
        help="number of calibrations that run at the same time, each needs about "
        "1.3 GB of memory (default 4)",
    )
    parser_cal.add_argument(
        "--experiment",
        default="full",
        choices=["full", "detachment_only", "compression_only"],
        help="calibrate the share of detachment transport (full), or fix it at one "
        "(detachment_only) or zero (compression_only)",
    )
    parser_cal.add_argument(
        "--max-convergence",
        type=float,
        default=25.0,
        help="upper limit of the total convergence rate (mm/yr, default 25)",
    )
    parser_cal.add_argument(
        "--fixed-convergence",
        type=float,
        help="fix the total convergence rate at this value (mm/yr)",
    )
    parser_cal.add_argument(
        "--heat-production",
        type=float,
        help="heat production at the surface (W/m3), for sensitivity tests",
    )
    parser_cal.add_argument(
        "--e-folding-depth",
        type=float,
        help="e-folding depth of the heat production (km), for sensitivity tests",
    )
    parser_cal.set_defaults(function=calibrate)

    parser_map = commands.add_parser(
        "misfit-map",
        help="model error for a grid of convergence rates and shares of detachment "
        "transport, after a calibration",
        description="Calculate the model error for a grid of total convergence rates "
        "and shares of transport along the basal detachment, with the other "
        "velocities fixed at the best calibration. Prints the range of both "
        "parameters for which the model error is within 5, 10 and 25 percent of the "
        "minimum, and saves a figure in fig/. Needs the result of wedgex calibrate "
        "for the same cross-section and metric, and runs 420 models.",
    )
    parser_map.add_argument(
        "--xsection", default="kuru_chu", help="cross-section (default kuru_chu)"
    )
    parser_map.add_argument(
        "--metric",
        default="RMSE",
        choices=["RMSE", "chisq"],
        help="misfit metric of the calibration (default RMSE)",
    )
    parser_map.add_argument(
        "--n-jobs",
        type=int,
        default=4,
        help="number of models that run at the same time (default 4)",
    )
    parser_map.set_defaults(function=misfit_map)
    return parser


def main(argv: list | None = None) -> None:
    """Run the command line interface.

    Args:
        argv: Command line arguments, by default those of the current process.
    """
    args = build_parser().parse_args(argv)
    sys.exit(args.function(args))
