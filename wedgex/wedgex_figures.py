"""Figures of the wedgex model results.

The functions in this module make the figures of the main notebook wedgex.ipynb. Each
function returns the matplotlib figure, which can then be saved by the notebook.
Model results are passed as astropy quantities, as they are used in the notebook.
"""

import itertools
import string

import astropy.units as u
import matplotlib.pyplot as pl
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from wedgex import wedgex_model_functions

DEGREE_SYMBOL = chr(176)


def add_subplot_labels(axes: list, first_label: int = 0) -> None:
    """Remove the top and right axis lines and add a letter to each panel.

    Args:
        axes: The panels of the figure.
        first_label: Index of the letter of the first panel, 0 for a.
    """
    for i, ax in enumerate(axes):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.text(
            0.01,
            1.01,
            string.ascii_lowercase[i + first_label],
            weight="bold",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize="medium",
        )


def plot_xsection_check(
    df: pd.DataFrame,
    L: u.Quantity,
    alpha: float,
    beta: float,
    reset_age_limit: float,
    distance_column: str = "projected_distance_along_xsection",
    system_column: str = "system",
) -> pl.Figure:
    """Show the thermochronology data and the geometry of a cross-section.

    The figure is meant as a quick check of the input of a new cross-section, before
    the model is run.

    Args:
        df: Thermochronology data, with ages in Ma and distances in m.
        L: Length of the wedge.
        alpha: Slope of the land surface (m/m).
        beta: Slope of the basal detachment (m/m).
        reset_age_limit: Ages equal to or older than this value (Ma) are removed.
        distance_column: Column with the distance to the tip of the wedge.
        system_column: Column with the name of the thermochronometer.

    Returns:
        The figure, with the ages in the upper panel and the wedge in the lower.
    """
    distance = df[distance_column] / 1e3
    x_wedge = np.array([0, L.to(u.km).value])

    fig, axs = pl.subplots(2, 1, figsize=(170 / 25.4, 110 / 25.4), sharex=True)

    for system in df[system_column].unique():
        ind = df[system_column] == system
        axs[0].errorbar(
            distance[ind],
            df.loc[ind, "age"],
            yerr=2 * df.loc[ind, "age_error_1s"],
            ls="None",
            marker="o",
            markersize=3,
            label=system,
        )

    # only show the age limit when it falls within the range of the data
    if reset_age_limit < df["age"].max():
        axs[0].axhline(
            reset_age_limit,
            color="gray",
            ls="--",
            label="ages above this line are removed",
        )
    axs[0].set_ylabel("Age (Ma)")
    axs[0].legend()

    axs[1].fill_between(
        x_wedge, alpha * x_wedge, beta * x_wedge, color="lightgray", label="wedge"
    )
    axs[1].plot(
        distance,
        alpha * distance,
        ls="None",
        marker="v",
        markersize=3,
        color="black",
        label="samples",
    )
    axs[1].set_xlabel("Distance from the tip of the wedge (km)")
    axs[1].set_ylabel("Elevation (km)")
    axs[1].legend(loc="lower left")

    fig.tight_layout()
    return fig


def plot_temperature_field(
    grid: dict,
    temperature_field: tuple,
    xp: u.Quantity,
    yp: u.Quantity,
    t: u.Quantity,
    L: u.Quantity,
    alpha: float,
    beta: float,
    thermochron_systems: list,
    thermochron_markers: list,
    thermochron_colors: list,
    cmap_heat,
    fig_width: float,
    profile_distances: tuple = (50e3, 100e3, 150e3),
    max_profile_depth: float = 20.0,
) -> pl.Figure:
    """Show the modelled temperature field, geotherms and temperature histories.

    Args:
        grid: Temperatures and heat flux on a regular grid, as returned by
            heat_flow_model.interpolate_model_results_to_grid.
        temperature_field: x and y coordinates and temperatures of the cells of the
            numerical model, as returned by calculate_temperature_field.
        xp: Horizontal position of particles that end at the surface, over time.
        yp: Vertical position of these particles over time.
        t: Time steps, negative values back in time from the present.
        L: Length of the wedge.
        alpha: Slope of the land surface (m/m).
        beta: Slope of the basal detachment (m/m).
        thermochron_systems: Names of the thermochronometers.
        thermochron_markers: Marker of each thermochronometer.
        thermochron_colors: Color of each thermochronometer.
        cmap_heat: Colormap of the temperature field.
        fig_width: Width of the figure (inch).
        profile_distances: Distances from the tip of the wedge (m) of the geotherms
            and particle trajectories that are shown in panels b and c.
        max_profile_depth: Depth (km) to which the profiles are shown in panel a.

    Returns:
        The figure, with the temperature field (a), geotherms (b) and the
        temperature history of particles with their closure ages (c).
    """
    Tx, Ty, T = temperature_field[:3]
    xTm, yTm, Tm = grid["xT"], grid["yT"], grid["T"]
    L_ = L.to(u.m).value

    fig = pl.figure(figsize=(fig_width, fig_width / 1.5), constrained_layout=True)
    gs = GridSpec(2, 2, figure=fig)
    ax = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    # show the wedge only, not the full model domain
    xlim = [-L_ / 10 / 1e3, L_ / 1e3]
    ylim = [beta * L_ * 1.15 / 1000.0, alpha * L_ * 1.15 / 1000.0]

    sci = ax.contourf(
        xTm / 1e3,
        yTm / 1e3,
        Tm,
        cmap=cmap_heat,
        vmin=-25,
        vmax=600,
        levels=np.arange(-50, 700, 50),
    )

    # isotherms every 100 degrees C
    isotherms = ax.contour(
        xTm / 1e3,
        yTm / 1e3,
        Tm,
        levels=np.arange(100, 700, 100),
        colors="black",
        linewidths=0.5,
    )
    ax.clabel(isotherms, fmt="%0.0f", fontsize="small", inline_spacing=2)

    cb = fig.colorbar(sci, ax=ax, shrink=0.75, location="right")
    cb.set_label(f"Temperature ({DEGREE_SYMBOL}C)")

    ax.streamplot(
        grid["xq"] / 1e3,
        grid["yq"] / 1e3,
        grid["qx"],
        grid["qy"],
        color="0.4",
        linewidth=0.6,
        density=1.0,
        integration_direction="backward",
    )

    (leg_wedge,) = ax.plot([0, L_ / 1e3], [0, alpha * L_ / 1e3], color="black", ls="--")
    ax.plot([0, L_ / 1e3], [0, beta * L_ / 1e3], color="black", ls="--")

    # panel with geotherms at the profile locations
    target_dist = np.array(profile_distances)
    depth_grid = xTm * alpha - yTm
    x_unique = np.unique(xTm)
    target_dist2 = np.array(
        [x_unique[np.argmin(np.abs(x_unique - td))] for td in target_dist]
    )
    line_colors = ["tab:purple", "tab:gray", "tab:cyan"]

    for t1, t2, color in zip(target_dist, target_dist2, line_colors):
        ind = xTm == t2
        ygt = yTm[ind] / 1e3
        dgt = depth_grid[ind] / 1e3
        zgt = Tm[ind]
        ind2 = dgt < max_profile_depth
        ax2.plot(zgt, dgt, label=f"{t1 / 1e3:0.0f} km", color=color)
        ax.plot(
            [t1 / 1e3, t1 / 1e3],
            [t1 / 1e3 * alpha, ygt[ind2].min()],
            lw=3.0,
            color=color,
        )

        ind10 = (dgt < 10) & (~np.isnan(zgt))
        gradient_10km = (zgt[ind10].max() - zgt[ind10].min()) / (
            dgt[ind10].max() - dgt[ind10].min()
        )
        print(f"gradient in upper 10 km = {gradient_10km}")
    ax2.legend()

    # panel with the temperature history of the particles that end at the profiles
    xp0 = xp[:, 0].copy()
    xp0[-1] = L
    indp = np.zeros_like(xp0.value, dtype=bool)
    for td in target_dist:
        indp[np.argmin(np.abs(xp0.value - td))] = True
    xp_plot = xp[indp]
    yp_plot = yp[indp]

    for xp_plot_i, yp_plot_i, color in zip(xp_plot, yp_plot, line_colors):
        (leg_trajectory,) = ax.plot(
            xp_plot_i / 1e3, yp_plot_i / 1e3, color=color, ls="--", lw=3.0
        )

    T_history_plot = wedgex_model_functions.interpolate_thermal_history(
        xp_plot, yp_plot, Tx, Ty, T
    )

    for i, Thi in enumerate(T_history_plot):
        ind = ~np.isnan(Thi)
        tplot = t[ind].to(u.year).value / 1e6
        (leg_history,) = ax3.plot(Thi[ind], tplot, color=line_colors[i])

    # closure ages and temperatures of the particles, with their uncertainty range
    shape = (len(target_dist), len(thermochron_systems))
    ages = [np.zeros(shape) * u.year for _ in range(3)]
    closure_temps = [np.zeros(shape) * u.K for _ in range(3)]

    for i, Thi in enumerate(T_history_plot):
        Tpi = Thi.to(u.K, equivalencies=u.temperature())
        ind = ~np.isnan(Tpi)
        for j, thermochron_system in enumerate(thermochron_systems):
            results = wedgex_model_functions.closure_age_range(
                -t[ind], Tpi[ind], thermochron_system
            )
            for k, (age, closure_temp) in enumerate(results):
                ages[k][i, j] = age
                closure_temps[k][i, j] = closure_temp

    for j, thermochron_system, marker, color in zip(
        itertools.count(), thermochron_systems, thermochron_markers, thermochron_colors
    ):
        temps_c = [
            ct[:, j].to(u.deg_C, equivalencies=u.temperature()) for ct in closure_temps
        ]
        times = [-age[:, j].to(u.year) / 1e6 for age in ages]
        ax3.scatter(
            temps_c[0],
            times[0],
            marker=marker,
            color=color,
            label=thermochron_system,
            zorder=100,
        )
        ax3.scatter(temps_c[1], times[1], marker="|", color=color, s=125, zorder=100)
        if thermochron_system == thermochron_systems[-1]:
            ax3.scatter(
                temps_c[2],
                times[2],
                marker="|",
                color=color,
                s=125,
                zorder=100,
                label="uncertainty range",
            )
        else:
            ax3.scatter(
                temps_c[2], times[2], marker="|", color=color, s=125, zorder=100
            )
    ax3.legend(frameon=False)

    add_subplot_labels([ax, ax2, ax3])

    ax.set_xlabel("Distance from tip of wedge (km)")
    ax.set_ylabel("Elevation (km)")
    ax2.set_xlabel(f"Temperature ({DEGREE_SYMBOL}C)")
    ax2.set_ylabel("Depth (km)")
    ax3.set_ylabel(r"Time ($\times 10^{6} \; a$)")
    ax3.set_xlabel(f"Temperature ({DEGREE_SYMBOL}C)")

    ax.legend(
        [leg_wedge, leg_history, leg_trajectory],
        ["Wedge", "Profile", "Particle trajectory"],
        bbox_to_anchor=(0.03, 1.03),
        loc="lower left",
        frameon=False,
        ncol=3,
    )

    ax.set_xlim(xlim[0], xlim[1])
    ax.set_ylim(ylim[0], ylim[1])
    ax2.set_ylim(20, 0)
    ax2.set_xlim(0, 600)
    ax3.set_ylim(-35, 0)
    ax3.set_xlim(0, 600)

    return fig


def plot_model_results(
    df: pd.DataFrame,
    x0s: u.Quantity,
    xp: u.Quantity,
    yp: u.Quantity,
    t: u.Quantity,
    L: u.Quantity,
    alpha: float,
    beta: float,
    modelled_ages: u.Quantity,
    modelled_ages_min: u.Quantity,
    modelled_ages_max: u.Quantity,
    exhumation_rate: u.Quantity,
    R2: float,
    MAE: u.Quantity,
    thermochron_systems: list,
    thermochron_systems_plot: list,
    thermochron_markers: list,
    thermochron_colors: list,
    thermochron_colors2: list,
    fig_width: float,
    fig_height: float,
    isochrons: list | None = None,
    max_age_fig: u.Quantity = 20e6 * u.year,
    log_scale_ages: bool = False,
    add_legend: bool = True,
    velocities: tuple | None = None,
    first_subplot: int = 0,
    starting_pt_int: int = 4,
    arrow_int: int = 250,
    arrow_scale: float = 2.0,
    legend_fontsize: str = "small",
    distance_column: str = "projected_distance_along_xsection",
    system_column: str = "system",
    show_uncertainty_range: bool = True,
) -> pl.Figure:
    """Show the modelled and measured ages and the particle trajectories.

    Args:
        df: Thermochronology data, with ages in Ma and distances in m.
        x0s: Distance from the tip of the wedge of the particles at the surface.
        xp: Horizontal position of these particles over time.
        yp: Vertical position of these particles over time.
        t: Time steps, negative values back in time from the present.
        L: Length of the wedge.
        alpha: Slope of the land surface (m/m).
        beta: Slope of the basal detachment (m/m).
        modelled_ages: Modelled age at the surface, one column per thermochronometer.
        modelled_ages_min: Lower limit of the modelled ages.
        modelled_ages_max: Upper limit of the modelled ages.
        exhumation_rate: Exhumation rate of each particle at the surface.
        R2: Coefficient of determination of the modelled sample ages.
        MAE: Mean absolute error of the modelled sample ages.
        thermochron_systems: Names of the modelled thermochronometers.
        thermochron_systems_plot: Names of the thermochronometers of the data.
        thermochron_markers: Marker of each thermochronometer.
        thermochron_colors: Line color of each thermochronometer.
        thermochron_colors2: Fill color of the uncertainty range.
        fig_width: Width of the figure (inch).
        fig_height: Height of the figure relative to its width.
        isochrons: Ages of the isochrons that are shown. Use None to show five
            isochrons evenly spread over the modelled time.
        max_age_fig: Maximum age on the y axis.
        log_scale_ages: Use a logarithmic axis for the ages.
        add_legend: Add legends to the panels.
        velocities: Tuple with vc, vd, vxa and vya, which are shown in panel a when
            given.
        first_subplot: Index of the letter of the first panel, 0 for a.
        starting_pt_int: Show the trajectory of one in this number of particles.
        arrow_int: Draw an arrow every this number of time steps.
        arrow_scale: Scale of the arrows, higher values give smaller arrows.
        legend_fontsize: Font size of the legends.
        distance_column: Column with the distance to the tip of the wedge.
        system_column: Column with the name of the thermochronometer.
        show_uncertainty_range: Show the range of the modelled ages.

    Returns:
        The figure, with the ages and exhumation rate in the upper panel and the
        particle trajectories and isochrons in the lower panel.
    """
    xcoords = np.linspace(0, L, 101)
    y_top = xcoords * alpha
    y_bottom = xcoords * beta

    legs = []
    labels = []

    fig, axs = pl.subplots(
        2, 1, figsize=(fig_width, fig_width * fig_height), sharex=True
    )

    # panel with modelled and measured thermochronometer ages
    x0s_km = x0s.to(u.m).value / 1e3
    for i, thc, color, color2 in zip(
        itertools.count(), thermochron_systems, thermochron_colors, thermochron_colors2
    ):
        if thc not in df[system_column].values:
            continue
        ages_best = modelled_ages[:, i].to(u.yr).value / 1e6
        ages_min = modelled_ages_min[:, i].to(u.yr).value / 1e6
        ages_max = modelled_ages_max[:, i].to(u.yr).value / 1e6
        if show_uncertainty_range:
            lt_range = axs[0].fill_between(
                x0s_km,
                ages_min,
                ages_best,
                color=color2,
                alpha=0.7,
                edgecolor=color,
                ls="--",
            )
            axs[0].fill_between(
                x0s_km,
                ages_best,
                ages_max,
                color=color2,
                alpha=0.7,
                edgecolor=color,
                ls="--",
            )
        (lt,) = axs[0].plot(x0s_km, ages_best, color=color)
        legs.append(lt)
        labels.append(f"{thc} model")
        if show_uncertainty_range and thc == thermochron_systems[-1]:
            legs.append(lt_range)
            labels.append("uncertainty range")

    for thc, marker, color in zip(
        thermochron_systems_plot, thermochron_markers, thermochron_colors
    ):
        ix = df[system_column] == thc
        if np.any(ix):
            sc = axs[0].errorbar(
                df.loc[ix, distance_column] / 1e3,
                df.loc[ix, "age"],
                yerr=df.loc[ix, "age_error_1s"] * 2,
                ls="None",
                color=color,
                marker=marker,
            )
            legs.append(sc)
            labels.append(f"{thc} data")

    if log_scale_ages:
        axs[0].set_yscale("log")
    else:
        axs[0].set_ylim(0, max_age_fig.to(u.year).value / 1e6)
    axs[0].set_ylabel("Age (Ma)")

    text = rf"$R^2$ = {R2:0.2f}, MAE={MAE.to(u.year).value / 1e6:0.2f} Ma"
    if velocities is not None:
        values = [v.to(u.m / u.year).value for v in velocities]
        text += "\n"
        vc_, vd_, vxa_, vya_ = values
        text += (
            rf"$v_c$={vc_:0.1e}, $v_d$={vd_:0.1e}, "
            rf"$v_{{xa}}$={vxa_:0.1e}, $v_{{ya}}$={vya_:0.1e} m/a"
        )
    txt = axs[0].text(
        0.03,
        0.97,
        text,
        transform=axs[0].transAxes,
        ha="left",
        va="top",
        fontsize="small",
    )
    txt.set_bbox({"facecolor": "white", "alpha": 0.5, "color": "white"})

    # second axis with the exhumation rate
    axr = axs[0].twinx()
    (le,) = axr.plot(xp[:, 0] / 1e3, exhumation_rate, color="gray", ls="--")
    legs.append(le)
    labels.append("exhumation")
    axr.set_ylabel(r"Exhumation rate ($m a^{-1}$)")
    axr.set_ylim(0, axr.get_ylim()[-1] * 1.25)

    if add_legend:
        axs[0].legend(
            legs,
            labels,
            fontsize=legend_fontsize,
            loc="lower right",
            facecolor="white",
            framealpha=1.0,
        )

    # panel with particle trajectories, outside the wedge the trajectories are hidden
    ax = axs[-1]
    xpi, ypi = xp.copy(), yp.copy()
    outside = xpi > L
    xpi[outside] = np.nan
    ypi[outside] = np.nan

    for xl, yl in zip(xpi[::starting_pt_int], ypi[::starting_pt_int]):
        (leg_traj,) = ax.plot(xl / 1e3, yl / 1e3, ls="--", color="black")
        x, y = xl[::-arrow_int] / 1e3, yl[::-arrow_int] / 1e3
        U, V = x[1:] - x[:-1], y[1:] - y[:-1]
        ax.quiver(
            x[:-1].value,
            y[:-1].value,
            U.value,
            V.value,
            scale_units="xy",
            angles="xy",
            scale=arrow_scale,
        )

    if isochrons is None:
        isochron_ts = np.linspace(0, xpi.shape[1] - 1, 5).astype(int)
        isochron_ages = [-t[nti] for nti in isochron_ts]
    else:
        isochron_ts = [np.argmin(np.abs(-t - chron)) for chron in isochrons]
        isochron_ages = isochrons

    text_buffer = 5
    for nti, isochron_age in zip(isochron_ts, isochron_ages):
        (leg_tsl,) = ax.plot(
            xpi[:, nti] / 1e3, ypi[:, nti] / 1e3, color="gray", ls="-", lw=1.5
        )
        label = f"{isochron_age.to(u.year).value / 1e6} Ma"
        yt = ypi[:, nti].value / 1e3
        xt = xpi[:, nti].value / 1e3 + text_buffer
        ind = (~np.isnan(xt)) & (~np.isnan(yt))
        if np.any(ind):
            ax.text(
                L.value / 1e3 + text_buffer,
                yt[ind][-1],
                label,
                ha="left",
                va="center",
                weight="bold",
                color="gray",
            )

    legs_tc = []
    labels_tc = []
    for i, thc, marker, color in zip(
        itertools.count(),
        thermochron_systems_plot,
        thermochron_markers,
        thermochron_colors,
    ):
        ix = df[system_column] == thc
        if np.any(ix):
            labels_tc.append(f"{thc} data location")
            # samples without a reported elevation are shown at the surface of the
            # wedge, the elevation column is optional
            if "elevation" in df.columns:
                sample_elevation = df.loc[ix, "elevation"].copy()
            else:
                sample_elevation = pd.Series(np.nan, index=df.index[ix])
            no_elevation = sample_elevation.isna()
            sample_elevation[no_elevation] = (
                alpha * df.loc[ix, distance_column][no_elevation]
            )
            li = ax.scatter(
                df.loc[ix, distance_column] / 1e3,
                sample_elevation / 1e3,
                edgecolor=color,
                facecolor="None",
                marker=marker,
                zorder=10 - i,
                lw=1.5,
                s=75,
            )
            legs_tc.append(li)

    (leg_bnd,) = ax.plot(xcoords / 1e3, y_top / 1e3, color="black", ls="--", lw=1.5)
    ax.plot(xcoords / 1e3, y_bottom / 1e3, color="black", ls="--", lw=1.5)

    ax.set_xlabel("Distance from tip of wedge (km)")
    ax.set_ylabel("Elevation (km)")

    add_subplot_labels(axs, first_subplot)
    axr.spines["top"].set_visible(False)

    if add_legend:
        legs = [leg_traj, leg_tsl, leg_bnd] + legs_tc
        labels = ["particle trajectories", "isochron", "wedge boundary"] + labels_tc
        axs[-1].legend(legs, labels, loc="lower left", ncol=2, fontsize=legend_fontsize)

    fig.tight_layout()
    return fig


def plot_published_comparison(
    df: pd.DataFrame,
    df_published: pd.DataFrame,
    df_published_ages: pd.DataFrame,
    x0s: u.Quantity,
    modelled_ages: u.Quantity,
    R2: float,
    MAE: u.Quantity,
    R2_published: float,
    MAE_published: float,
    thermochron_systems: list,
    thermochron_systems_plot: list,
    thermochron_markers: list,
    thermochron_colors: list,
    fig_width: float,
    max_age_fig: u.Quantity = 20e6 * u.year,
    log_scale_ages: bool = False,
    legend_fontsize: str = "small",
    distance_column: str = "projected_distance_along_xsection",
    system_column: str = "system",
) -> pl.Figure:
    """Compare the modelled ages with the models of McQuarrie and Ehlers (2015).

    Args:
        df: Thermochronology data, with ages in Ma and distances in m.
        df_published: Published model results, as read by
            xsections.read_published_results.
        df_published_ages: Published measured and modelled ages, one row per age.
        x0s: Distance from the tip of the wedge of the particles at the surface.
        modelled_ages: Modelled age at the surface, one column per thermochronometer.
        R2: Coefficient of determination of this model.
        MAE: Mean absolute error of this model.
        R2_published: Coefficient of determination of the published model.
        MAE_published: Mean absolute error of the published model (years).
        thermochron_systems: Names of the modelled thermochronometers.
        thermochron_systems_plot: Names of the thermochronometers of the data.
        thermochron_markers: Marker of each thermochronometer.
        thermochron_colors: Color of each thermochronometer.
        fig_width: Width of the figure (inch).
        max_age_fig: Maximum age on the y axis.
        log_scale_ages: Use a logarithmic axis for the ages.
        legend_fontsize: Font size of the legend.
        distance_column: Column with the distance to the tip of the wedge.
        system_column: Column with the name of the thermochronometer.

    Returns:
        The figure.
    """
    published_columns = {
        "AFT": {"data_col": "data_AFT", "model_col": "AFT_model"},
        "ZHe": {"data_col": "data_Zhe", "model_col": "Zhe_model"},
        "MAr": {"data_col": "data_ArAr", "model_col": "Ar_Ar_model"},
    }

    legs = []
    labels = []

    fig, ax = pl.subplots(1, 1, figsize=(fig_width, fig_width / 1.5))

    x0s_km = x0s.to(u.m).value / 1e3
    lp = None
    for i, thc, color in zip(
        itertools.count(), thermochron_systems, thermochron_colors
    ):
        if thc not in df[system_column].values:
            continue
        (lt,) = ax.plot(x0s_km, modelled_ages[:, i].to(u.year).value / 1e6, color=color)
        legs.append(lt)
        labels.append(f"{thc} model")
        if thc in published_columns:
            (lp,) = ax.plot(
                df_published["X"],
                df_published[published_columns[thc]["model_col"]],
                color=color,
                ls=":",
                lw=2.0,
            )

    sc2 = None
    for thc, marker, color in zip(
        thermochron_systems_plot, thermochron_markers, thermochron_colors
    ):
        ix = df[system_column] == thc
        if not np.any(ix):
            continue
        ind2 = (
            df_published_ages["thermochron_system"]
            == published_columns[thc]["data_col"]
        )
        sc2 = ax.scatter(
            df_published_ages.loc[ind2, "distance"].values,
            df_published_ages.loc[ind2, "measured_age"].values,
            color="gray",
            marker=marker,
            edgecolor="black",
            lw=0.5,
        )
        sc = ax.errorbar(
            df.loc[ix, distance_column] / 1e3,
            df.loc[ix, "age"],
            yerr=df.loc[ix, "age_error_1s"] * 2,
            ls="None",
            color=color,
            marker=marker,
        )
        legs.append(sc)
        labels.append(f"{thc} data")

    if lp is not None:
        legs.append(lp)
        labels.append("Models, McQuarrie & Ehlers (2015)")
    if sc2 is not None:
        legs.append(sc2)
        labels.append("Data locations McQuarrie & Ehlers (2015)")

    if log_scale_ages:
        ax.set_yscale("log")
    else:
        ax.set_ylim(0, max_age_fig.to(u.year).value / 1e6)

    ax.set_xlim(0, 200)
    ax.set_ylabel("Age (Ma)")
    ax.set_xlabel("Distance from tip of wedge (km)")

    text = (
        rf"analytical solution: $R^2$={R2:0.2f}, "
        rf"MAE={MAE.to(u.year).value / 1e6:0.2f} Ma"
    )
    text += "\n"
    text += (
        rf"McQuarrie & Ehlers (2015): $R^2$={R2_published:0.2f}, "
        rf"MAE={MAE_published / 1e6:0.2f} Ma"
    )
    txt = ax.text(
        0.03, 0.97, text, transform=ax.transAxes, ha="left", va="top", fontsize="medium"
    )
    txt.set_bbox({"facecolor": "white", "alpha": 0.5, "color": "white"})

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        legs,
        labels,
        fontsize=legend_fontsize,
        facecolor="white",
        framealpha=1,
        bbox_to_anchor=(0.05, 1),
        loc="lower left",
        ncol=2,
    )

    fig.tight_layout()
    return fig
