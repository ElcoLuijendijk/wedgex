"""
Calculate a map of the model error as a function of the share of transport along the basal detachment and the total convergence rate.

The map shows how well these two parameters are constrained by the thermochronology data, and whether they trade off against each other. The other calibrated parameters (conv_part, vxa and vya) are fixed at the values of the best calibration for the cross-section and misfit metric. The model setup is taken from wedgex_calibrate.py, which is executed up to the start of the calibration.

Run from the main wedgex directory, with the environment variables of the calibration to select the cross-section and metric:

WEDGEX_XSECTION=kuru_chu WEDGEX_CALIBRATION_METRIC=RMSE python utilities/misfit_map.py

or with the command line interface: wedgex misfit-map --xsection kuru_chu --metric RMSE

Optional environment variables: WEDGEX_N_JOBS for the number of parallel model runs (default 4). The results are written to data/misfit_map_<cross-section>_<metric>.csv and fig/misfit_map_<cross-section>_<metric>.png.

The script also reports the range of each of the two parameters for which the model error is within 5, 10 and 25 percent of the lowest model error on the grid, and writes these ranges to data/misfit_ranges_<cross-section>_<metric>.csv. These are the parameter values that fit the data almost as well as the best fit. They are not formal confidence intervals: they depend on the chosen threshold, and the other parameters are kept fixed.
"""

import contextlib
import os
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as pl

# grid of the share of transport along the basal detachment (deform_part) and the total convergence rate (m/yr)
deform_part_values = np.linspace(0.0, 1.0, 21)
convergence_values = np.logspace(np.log10(3e-3), np.log10(6e-2), 20)

# thresholds of the model error, relative to the lowest model error on the grid
thresholds = [1.05, 1.1, 1.25]


def parameter_ranges(df):
    """
    Range of deform_part and convergence for which the model error is within each threshold of the minimum.

    The column at_grid_edge shows whether the range reaches the edge of the grid, which means that the real range may be wider.
    """

    relative = df["model_error"] / df["model_error"].min()
    rows = []
    for threshold in thresholds:
        good = df.loc[relative <= threshold]
        row = {"threshold": threshold}
        for column, values in [
            ("deform_part", deform_part_values),
            ("convergence", convergence_values),
        ]:
            row[column + "_min"] = good[column].min()
            row[column + "_max"] = good[column].max()
            row[column + "_at_grid_edge"] = bool(
                np.isclose(good[column].min(), values.min())
                or np.isclose(good[column].max(), values.max())
            )
        rows.append(row)
    return pd.DataFrame(rows)


def load_setup():
    """
    Execute wedgex_calibrate.py up to the calibration and return its variables.
    """

    sys.path.insert(0, os.getcwd())
    src = open("wedgex_calibrate.py").read()
    src = src[: src.index("all_opt_results = ")]
    ns = {}
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        exec(compile(src, "wedgex_calibrate.py", "exec"), ns)
    return ns


def model_error(params, args):
    """
    Model error for one set of parameters, without screen output.
    """

    from wedgex import wedgex_model_functions

    with contextlib.redirect_stdout(open(os.devnull, "w")):
        return wedgex_model_functions.compare_modelled_and_measured_ages(params, *args)


def main():
    ns = load_setup()
    from wedgex.xsections import find_calibration_file, read_best_calibration

    xsection, metric = ns["xsection"], ns["calibration_metric"]
    params_to_change = ns["params_to_change"]
    n_jobs = int(os.environ.get("WEDGEX_N_JOBS", 4))

    # make sure that the parallel worker processes can import the lib directory of wedgex
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [p for p in [os.getcwd(), os.environ.get("PYTHONPATH", "")] if p]
    )

    # best calibration for this cross-section and metric
    calibration_file = find_calibration_file(xsection, metric)
    if calibration_file is None:
        print(
            "error: no calibration results found for %s and %s, run the calibration first"
            % (xsection, metric)
        )
        sys.exit(1)
    best = read_best_calibration(calibration_file)
    print(
        "cross-section %s, metric %s, best calibration from %s:"
        % (xsection, metric, calibration_file)
    )
    print(best.to_string())

    grid = [(dp, conv) for conv in convergence_values for dp in deform_part_values]
    parameter_sets = []
    for dp, conv in grid:
        values = {
            "convergence": conv,
            "conv_part": best["conv_part"],
            "deform_part": dp,
            "vxa": best["vxa"],
            "vya": best["vya"],
        }
        parameter_sets.append([values[p] for p in params_to_change])

    print(
        "calculating the model error for %i parameter combinations, %i in parallel"
        % (len(grid), n_jobs)
    )
    # the map covers values outside the parameter limits of the calibration, so the limits are not applied here
    args = ns["args"][:-1] + (None,)
    errors = joblib.Parallel(n_jobs=n_jobs, backend="loky")(
        joblib.delayed(model_error)(p, args) for p in parameter_sets
    )

    df = pd.DataFrame(grid, columns=["deform_part", "convergence"])
    df["model_error"] = errors
    fn = "data/misfit_map_%s_%s.csv" % (xsection, metric)
    df.to_csv(fn, index=False)
    print("written to %s" % fn)

    ranges = parameter_ranges(df)
    fn_ranges = "data/misfit_ranges_%s_%s.csv" % (xsection, metric)
    ranges.to_csv(fn_ranges, index=False)
    print(
        "parameter values with a model error within a given factor of the lowest model error on the grid:"
    )
    for _, row in ranges.iterrows():
        edge = (
            " (reaches the edge of the grid)"
            if row["deform_part_at_grid_edge"] or row["convergence_at_grid_edge"]
            else ""
        )
        print(
            "    within %0.0f percent: share of detachment transport %0.2f to %0.2f, convergence %0.1f to %0.1f mm/yr%s"
            % (
                (row["threshold"] - 1) * 100,
                row["deform_part_min"],
                row["deform_part_max"],
                row["convergence_min"] * 1e3,
                row["convergence_max"] * 1e3,
                edge,
            )
        )
    print("written to %s" % fn_ranges)

    # figure of the model error, relative to the best value on the grid
    z = df.pivot(index="convergence", columns="deform_part", values="model_error")
    fig, ax = pl.subplots(1, 1, figsize=(5, 4))
    relative = z.values / np.nanmin(z.values)
    # conv_part is fixed, so the convergence of the overriding plate scales with the total convergence
    overriding_convergence = z.index * (1.0 - best["conv_part"]) * 1e3
    try:
        import cmcrameri.cm

        cmap = cmcrameri.cm.lapaz
    except ImportError:
        cmap = "viridis"
    cf = ax.pcolormesh(
        z.columns,
        overriding_convergence,
        relative,
        shading="nearest",
        cmap=cmap,
        norm=matplotlib.colors.LogNorm(
            vmin=1.0, vmax=max(2.0, np.nanpercentile(relative, 90))
        ),
    )
    ax.contour(
        z.columns,
        overriding_convergence,
        relative,
        levels=thresholds,
        colors="white",
        linewidths=0.8,
    )
    ax.plot(
        best["deform_part"],
        best["convergence"] * (1.0 - best["conv_part"]) * 1e3,
        marker="*",
        color="red",
        markersize=12,
        ls="none",
        label="best calibration",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Share of transport along the basal detachment")
    ax.set_ylabel("Convergence of the overriding plate (mm/a)")
    ax.set_title("%s, %s" % (xsection.replace("_", " "), metric), fontsize="medium")
    ax.legend(loc="upper right", fontsize="small")
    cb = fig.colorbar(cf, ax=ax)
    cb.set_label("Model error relative to the minimum")
    fig.tight_layout()
    fn_fig = "fig/misfit_map_%s_%s.png" % (xsection, metric)
    fig.savefig(fn_fig, dpi=200)
    print("figure saved as %s" % fn_fig)


if __name__ == "__main__":
    main()
