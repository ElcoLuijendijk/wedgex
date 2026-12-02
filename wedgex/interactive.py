"""Explore the wedgex model interactively with sliders in a Jupyter notebook.

The sliders change the velocities of the wedge, and the figure with the modelled and
measured thermochronometer ages is updated when a slider is released. The models use
a time step of 50 kyr and no uncertainty range of the ages. An update takes less than
a second with the thermal models '1d_advection' and 'fixed_gradient', and a few
seconds with the numerical thermal model, which needs FiPy and Gmsh. This needs the
ipywidgets module.
"""

import importlib.util
import shutil

import astropy.units as u
import matplotlib.pyplot as pl
import numpy as np
import pandas as pd

from wedgex import wedgex_figures
from wedgex import wedgex_model_functions as wmf

# mesh of the numerical thermal model, used if these settings are not given
DEFAULT_MESH = {
    "Lxmin": 100e3 * u.m,
    "cellsize_wedge_top": 250.0 * u.m,
    "cellsize_wedge_bottom": 2000.0 * u.m,
    "cellsize_footwall": 5000.0 * u.m,
}

DEFAULT_START = {
    "conv": 20.0,
    "conv_part": 0.5,
    "deform_part": 0.5,
    "vxa": 0.01,
    "vya": 0.01,
}


def run_fast_model(
    df: pd.DataFrame,
    L: u.Quantity,
    alpha: float,
    beta: float,
    velocities: tuple,
    thermal_history_model: str,
    thermal_parameters: dict,
    thermochron_systems: list,
    t: u.Quantity,
    x0s: u.Quantity,
    v_downgoing: u.Quantity | None = None,
    distance_column: str = "projected_distance_along_xsection",
) -> dict:
    """Run the model for one set of velocities, without the age uncertainty range.

    Args:
        df: Thermochronology data, with ages in Ma and distances in m.
        L: Length of the wedge.
        alpha: Slope of the land surface (m/m).
        beta: Slope of the basal detachment (m/m).
        velocities: Compression, detachment and accretion velocities vc, vd, vxa
            and vya.
        thermal_history_model: 'numerical', '1d_advection' or 'fixed_gradient'.
        thermal_parameters: Thermal parameters with the keys
            surface_temperature_sea_lvl, lapse_rate, geothermal_gradient, lab_temp,
            Ly, K, rho, c, H0 and e_folding_depth, and for the numerical model
            optionally the mesh settings Lxmin, cellsize_wedge_top,
            cellsize_wedge_bottom and cellsize_footwall.
        thermochron_systems: Names of the modelled thermochronometers.
        t: Time steps, negative values back in time from the present.
        x0s: Distance from the tip of the wedge of the particles at the surface.
        v_downgoing: Velocity of the downgoing plate, needed for the numerical
            thermal model.
        distance_column: Column with the distance to the tip of the wedge.

    Returns:
        Dictionary with the particle trajectories (xp, yp), the modelled ages along
        the surface (ages), the exhumation rate and the model fit (fit).
    """
    vc, vd, vxa, vya = velocities
    p = dict(DEFAULT_MESH, **thermal_parameters)

    temperature_field = None
    if thermal_history_model == "numerical":
        temperature_field = wmf.calculate_temperature_field(
            L,
            p["Ly"],
            alpha,
            beta,
            p["Lxmin"],
            p["cellsize_wedge_top"],
            p["cellsize_wedge_bottom"],
            p["cellsize_footwall"],
            vd,
            vc,
            vxa,
            vya,
            v_downgoing,
            p["surface_temperature_sea_lvl"],
            p["lapse_rate"],
            p["lab_temp"],
            p["K"],
            p["rho"],
            p["c"],
            p["H0"],
            p["e_folding_depth"],
        )
    thermal_args = (
        alpha,
        beta,
        L,
        vc,
        vd,
        vxa,
        vya,
        p["surface_temperature_sea_lvl"],
        p["lapse_rate"],
        p["geothermal_gradient"],
        p["lab_temp"],
        p["Ly"],
        p["K"],
        p["rho"],
        p["c"],
        p["H0"],
        p["e_folding_depth"],
    )

    xp_, yp_, dp_ = wmf.run_model_multiple_samples(
        t, x0s, alpha, beta, L, vc, vd, vxa, vya
    )
    xp, yp, dp = xp_ * u.m, yp_ * u.m, dp_ * u.m
    T_points = wmf.calculate_thermal_history(
        thermal_history_model,
        xp,
        yp,
        dp,
        *thermal_args,
        temperature_field=temperature_field,
    )
    ages, _, _ = wmf.calculate_age_profiles(
        t, T_points, thermochron_systems, "Dodson", None, uncertainty_range=False
    )

    x0_samples = df[distance_column].values * u.m
    xs_, ys_, ds_ = wmf.run_model_multiple_samples(
        t, x0_samples, alpha, beta, L, vc, vd, vxa, vya
    )
    T_samples = wmf.calculate_thermal_history(
        thermal_history_model,
        xs_ * u.m,
        ys_ * u.m,
        ds_ * u.m,
        *thermal_args,
        temperature_field=temperature_field,
    )
    sample_ages = wmf.calculate_sample_ages(
        t, T_samples, df["system"].values, thermochron_systems, "Dodson", None
    )
    fit = wmf.calculate_model_fit(
        df["age"].values * 1e6 * u.year,
        df["age_error_1s"].values * 1e6 * u.year,
        sample_ages,
        np.max(np.abs(t)),
    )

    exhumation_rate = np.diff(dp, axis=1)[:, 0] / (t[0] - t[1])
    return {
        "xp": xp,
        "yp": yp,
        "ages": ages,
        "exhumation_rate": exhumation_rate,
        "fit": fit,
    }


def numerical_model_available() -> bool:
    """Check whether FiPy and Gmsh, needed by the numerical thermal model, exist.

    Returns:
        True if FiPy can be imported and the gmsh program is on the path.
    """
    fipy_installed = importlib.util.find_spec("fipy") is not None
    return fipy_installed and shutil.which("gmsh") is not None


def explore_model(
    df: pd.DataFrame,
    L: u.Quantity,
    alpha: float,
    beta: float,
    thermal_parameters: dict,
    thermochron_systems: list,
    figure_options: dict,
    start: dict | None = None,
    thermal_history_model: str = "1d_advection",
    dt: u.Quantity = 5e4 * u.year,
    max_time: u.Quantity = 2e8 * u.year,
) -> None:
    """Show sliders for the velocities of the wedge and the resulting ages.

    Args:
        df: Thermochronology data, with ages in Ma and distances in m.
        L: Length of the wedge.
        alpha: Slope of the land surface (m/m).
        beta: Slope of the basal detachment (m/m).
        thermal_parameters: Thermal parameters, see run_fast_model.
        thermochron_systems: Names of the modelled thermochronometers.
        figure_options: Keyword arguments of wedgex_figures.plot_model_results
            that set the style of the figure, for instance the colors and the
            figure size.
        start: Starting values of the sliders, with the keys conv (mm/yr),
            conv_part, deform_part, vxa and vya (mm/yr).
        thermal_history_model: Thermal model that is selected at the start:
            'numerical', '1d_advection' or 'fixed_gradient'. The numerical model
            can only be selected if FiPy and Gmsh are installed, and takes a few
            seconds per update.
        dt: Time step of the model.
        max_time: Modelled time span.
    """
    try:
        import ipywidgets
    except ImportError:
        print(
            "the interactive figure needs the ipywidgets module, install it with "
            "pip install ipywidgets or conda install ipywidgets"
        )
        return

    start = dict(DEFAULT_START, **(start or {}))
    t = np.arange(0, -max_time.to(u.year).value - dt.to(u.year).value, -dt.value)
    t = t * u.year
    x0s = np.arange(0, L.to(u.m).value + 5e3, 5e3) * u.m
    x0s[0] = 1e3 * u.m

    thermal_models = ["1d_advection", "fixed_gradient"]
    if numerical_model_available():
        thermal_models = ["numerical", *thermal_models]
    if thermal_history_model not in thermal_models:
        thermal_history_model = "1d_advection"

    def update(conv, conv_part, deform_part, vxa, vya, thermal_model):
        vc, vd, v_downgoing = wmf.convergence_to_velocities(
            conv * 1e-3 * u.m / u.year, conv_part, deform_part
        )
        velocities = (vc, vd, vxa * 1e-3 * u.m / u.year, vya * 1e-3 * u.m / u.year)
        results = run_fast_model(
            df,
            L,
            alpha,
            beta,
            velocities,
            thermal_model,
            thermal_parameters,
            thermochron_systems,
            t,
            x0s,
            v_downgoing=v_downgoing,
        )
        ages = results["ages"]
        wedgex_figures.plot_model_results(
            df,
            x0s,
            results["xp"],
            results["yp"],
            t,
            L,
            alpha,
            beta,
            ages,
            ages,
            ages,
            results["exhumation_rate"],
            results["fit"]["R2"],
            results["fit"]["MAE"] * u.year,
            thermochron_systems,
            show_uncertainty_range=False,
            **figure_options,
        )
        pl.show()

    slider_style = {"description_width": "initial"}
    layout = ipywidgets.Layout(width="60%")

    def slider(description, value, low, high, step, readout_format):
        return ipywidgets.FloatSlider(
            value=value,
            min=low,
            max=high,
            step=step,
            description=description,
            readout_format=readout_format,
            continuous_update=False,
            style=slider_style,
            layout=layout,
        )

    ipywidgets.interact(
        update,
        conv=slider("total convergence (mm/yr)", start["conv"], 1.0, 40.0, 0.5, ".1f"),
        conv_part=slider(
            "fraction taken up by the downgoing plate",
            start["conv_part"],
            0.0,
            1.0,
            0.01,
            ".2f",
        ),
        deform_part=slider(
            "fraction of wedge convergence along the detachment",
            start["deform_part"],
            0.0,
            1.0,
            0.01,
            ".2f",
        ),
        vxa=slider(
            "frontal accretion velocity (mm/yr)", start["vxa"], 0.0, 0.1, 0.001, ".3f"
        ),
        vya=slider(
            "basal accretion velocity (mm/yr)", start["vya"], 0.0, 0.1, 0.001, ".3f"
        ),
        thermal_model=ipywidgets.Dropdown(
            options=thermal_models,
            value=thermal_history_model,
            description="thermal model",
            style=slider_style,
        ),
    )
