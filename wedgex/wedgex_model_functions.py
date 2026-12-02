"""
This contains the core model functions for wedgex
"""

import os
import sys
import itertools
import warnings
import numpy as np
import hashlib
import pickle
import time
import scipy.optimize
import scipy.spatial
import sklearn.metrics
import joblib
import wedgex.wedgeqs as wedgeqs
import scipy.interpolate
import astropy.units as u

import wedgex.thermochron_functions as thermochron_functions


def _scaled_objective(scaled_params, objective, scales, normalization, *args):
    """
    Objective function for scaled parameters, normalized by the value of the objective function at the starting point. Used by _minimize_from_starting_point.
    """

    return objective(np.asarray(scaled_params) * scales, *args) / normalization


def _minimize_and_save(index, objective, x0, args, method, options, scales, checkpoint_file):
    """
    Run a single calibration and save the result to checkpoint_file, if given. Returns the index of the starting point and the result. Used by calibrate_from_multiple_starting_points.
    """

    result = _minimize_from_starting_point(objective, x0, args, method, options, scales)
    if checkpoint_file is not None:
        # write to a temporary file first, so that an interrupted run leaves no incomplete file
        with open(checkpoint_file + '.tmp', 'wb') as f:
            pickle.dump(result, f)
        os.replace(checkpoint_file + '.tmp', checkpoint_file)
    return index, result


def checkpoint_file_name(checkpoint_dir, objective, x0, args, method, options, scales):
    """
    Return the name of the file with the result of the calibration from one starting point.

    The name contains a hash of the objective function, its arguments, the starting point and the optimization settings, so that a saved result is only reused for exactly the same calibration.
    """

    content = hashlib.sha1()
    content.update(objective.__name__.encode())
    content.update(pickle.dumps(args))
    content.update(np.asarray(x0, dtype=float).tobytes())
    content.update(repr((method, options, scales)).encode())
    return os.path.join(checkpoint_dir, 'start_%s.pck' % content.hexdigest()[:16])


def _minimize_from_starting_point(objective, x0, args, method, options, scales=None):
    """
    Run a single model calibration from one starting point. Used by calibrate_from_multiple_starting_points.

    If scales is given, the optimization uses parameters divided by these scales and an objective function that is divided by its value at the starting point. This means that all parameters and the objective function are of the order of one, so that the convergence criteria of the optimization method are relative values. The results are converted back to the original parameters and objective function.
    """

    warnings.filterwarnings('ignore')

    if scales is None:
        return scipy.optimize.minimize(objective, x0, args=args, method=method, options=options)

    scales = np.asarray(scales, dtype=float)
    normalization = objective(np.asarray(x0), *args)
    result = scipy.optimize.minimize(_scaled_objective, np.asarray(x0) / scales,
                                     args=(objective, scales, normalization) + tuple(args),
                                     method=method, options=options)

    result.x = result.x * scales
    result.fun = result.fun * normalization
    if 'final_simplex' in result:
        simplex, values = result.final_simplex
        result.final_simplex = (simplex * scales, values * normalization)

    return result


def calibrate_from_multiple_starting_points(objective, starting_points, args, method='Nelder-Mead', options=None,
                                            n_jobs=4, scales=None, checkpoint_dir=None):
    """
    Calibrate model parameters from several starting points, running the calibrations in parallel.

    Each calibration is a separate call of scipy.optimize.minimize. Running calibrations from different starting points shows whether the optimum depends on the starting values, and the calibrations can be run in parallel because they are independent. The calibrations are run in separate processes using the loky backend of joblib, which unlike the standard multiprocessing module does not execute the main script again in each process.

    Parameters
    ----------
    objective : function
        Function to minimize, for instance compare_modelled_and_measured_ages
    starting_points : list of array-like
        Starting values of the parameters for each calibration
    args : tuple
        Additional arguments for the objective function
    method : string
        Optimization method, see scipy.optimize.minimize
    options : dict
        Options for the optimization method, see scipy.optimize.minimize
    n_jobs : int
        Number of calibrations that are run in parallel
    scales : array-like, optional
        Typical values of the parameters. If given, the optimization uses parameters divided by these values and an objective function normalized by its value at the starting point, so that the convergence criteria are relative values. This is recommended for parameters with very different magnitudes.
    checkpoint_dir : string, optional
        Directory in which the result of each starting point is saved as soon as it is finished. If the calibration is interrupted and run again with the same settings, the saved results are used and only the remaining starting points are calibrated.

    Returns
    -------
    results : list
        Results of scipy.optimize.minimize for each starting point, sorted from the lowest to the highest value of the objective function. Each result includes the starting point as x0.
    """

    # make sure that the worker processes can import the lib directory of wedgex
    wedgex_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    python_path = os.environ.get('PYTHONPATH', '')
    if wedgex_dir not in python_path.split(os.pathsep):
        os.environ['PYTHONPATH'] = os.pathsep.join([p for p in [wedgex_dir, python_path] if p])

    n = len(starting_points)
    results = [None] * n
    checkpoint_files = [None] * n
    if checkpoint_dir is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        for i, x0 in enumerate(starting_points):
            checkpoint_files[i] = checkpoint_file_name(checkpoint_dir, objective, x0, args, method, options, scales)
            if os.path.exists(checkpoint_files[i]):
                with open(checkpoint_files[i], 'rb') as f:
                    results[i] = pickle.load(f)
                print('starting point %i of %i: result of an earlier run read from %s, model error %0.4g'
                      % (i + 1, n, checkpoint_files[i], results[i].fun))

    todo = [i for i in range(n) if results[i] is None]
    start_time = time.time()
    tasks = joblib.Parallel(n_jobs=n_jobs, backend='loky', return_as='generator_unordered')(
        joblib.delayed(_minimize_and_save)(i, objective, starting_points[i], args, method, options, scales,
                                           checkpoint_files[i])
        for i in todo)
    for k, (i, result) in enumerate(tasks):
        results[i] = result
        minutes = (time.time() - start_time) / 60.0
        print('starting point %i of %i done, %i of %i calibrations finished after %0.0f minutes, '
              'model error %0.4g after %i model runs'
              % (i + 1, n, k + 1, len(todo), minutes, result.fun, result.nfev), flush=True)

    for result, x0 in zip(results, starting_points):
        result.x0 = np.array(x0)

    return sorted(results, key=lambda result: result.fun)


def calculate_closure_age_simple(time, temp, resetting_temp):
    """
    calculate thermochronometer closure age using a fixed closure temperature
    """

    # ind = np.isnan(temp==False)

    Tr = resetting_temp.to(u.K, equivalencies=u.temperature())

    age = np.interp([Tr], temp, time, left=np.nan, right=np.nan)[0]

    # try:
    #    age = np.interp([Tr], temp, time, left=np.nan, right=np.nan)[0]
    # except:
    #    print([Tr], temp, time)
    #    raise ValueError

    return age


def misfit_function(M, sigma, C):
    """
    misfit function following PECUBE
    """

    n = len(M)

    misfit = 1.0 / n * np.sqrt(np.sum((M - C) ** 2 / (sigma ** 2)))

    return misfit


def run_model_multiple_samples(t, x0s, alpha, beta, L, vc, vd, vxa, vya):
    """
    Calculate particles trajectories for multiple samples / starting points
    and calculate particle depths

    Parameters
    ----------
    t : array-like
        Time (years)
    x0s : array-like
        x-coordinate of the starting points of the particles.
        Note that the y coordinate is assumed to be at the land surface
    alpha : float
        slope of the surface (m/m)
    beta : float
        slope of the base of the wedge (m/m)
    L : float
        Length of the wedge (m)
    vc : float
        Compression velocity (m/yr)
    vd : float
        Horizontal component of transport velocity along the basal detachment (m/yr)
    vxa : float
        Horizontal transport velocity due to accretion (m/yr)
    vya : float
        Vertical transport velocity due to accretion (m/yr)

    Returns
    -------
    xp : array-like
        X coordinates of the particle trajectories
    yp : array-like
        Y coordinates of the particle trajectories
    dp : array-like
        Particle depths

    """

    # analytical solution for particle trajectories
    xyp = np.array([wedgeqs.analytical_solution(t, x0, alpha, beta, L, vc, vd, vxa, vya)
                    for x0 in x0s])

    # get x and y coordinates particles
    xp, yp = xyp[:, 0], xyp[:, 1]

    # calculate depth of the particles
    yp0 = xp * alpha
    dp = yp0 - yp

    return xp, yp, dp


_triangulation_cache = {}


def get_triangulation(points):
    """
    Return the Delaunay triangulation of a set of points, reusing the triangulation if it was calculated before for the same points.

    The triangulation of the nodes of the numerical model is the most time consuming part of the interpolation of temperatures. The nodes do not change between model runs with the same mesh, so the triangulation is stored and reused. Only the triangulation of the most recent set of points is kept.
    """

    key = (points.shape, hashlib.sha1(np.ascontiguousarray(points).tobytes()).hexdigest())
    if key not in _triangulation_cache:
        _triangulation_cache.clear()
        _triangulation_cache[key] = scipy.spatial.Delaunay(points)

    return _triangulation_cache[key]


def interpolate_thermal_history(x_samples, y_samples, Tx, Ty, T, remove_T_jumps=True, max_T_change=5.0 * u.deg_C):
    """
    get the thermal history for rock samples from a model temperature field and sample trajectories over time
    """

    T_history_samples = np.zeros(x_samples.shape) * u.deg_C

    Txy = np.vstack([np.asarray(getattr(Tx, 'value', Tx)), np.asarray(getattr(Ty, 'value', Ty))]).T

    # set up interpolator, reusing the triangulation of the model nodes because the mesh does not change between
    # model runs during a calibration
    T_int = scipy.interpolate.LinearNDInterpolator(get_triangulation(Txy), np.asarray(getattr(T, 'value', T)))
    # xy_samples = np.vstack([x_samples, y_samples])

    # interpolate to get T values for samples from modelled T mesh
    for i, xsi, ysi in zip(itertools.count(), x_samples, y_samples):
        xysi = np.vstack([xsi, ysi]).T

        ind_ok = np.any(np.isnan(xysi) == False, axis=1)

        T_history_samples[i][ind_ok] = T_int(xysi[ind_ok]) * u.deg_C
        T_history_samples[i][ind_ok == False] = np.nan

    # remove values with high difference in T
    if remove_T_jumps:
        for i, Th in enumerate(T_history_samples):
            d = np.abs(np.diff(Th))
            ind_nok = d > max_T_change
            T_history_samples[i][1:][ind_nok] = np.nan

    return T_history_samples


# minimum number of time steps of a temperature history for the Dodson closure age.
# calculate_closure_age uses every fifth time step and leaves out the first and last
# five, and needs at least two of the remaining time steps. Shorter temperature
# histories get no closure age.
MIN_DODSON_POINTS = 16


def convergence_to_velocities(
    conv: u.Quantity, conv_part: float, deform_part: float
) -> tuple:
    """Split the total convergence rate into the velocities of the wedge model.

    Args:
        conv: Total convergence rate between the downgoing plate and the wedge.
        conv_part: Fraction of the convergence that is taken up by movement of the
            downgoing plate, between 0 and 1.
        deform_part: Fraction of the convergence of the wedge that is taken up by
            transport along the basal detachment, between 0 and 1. The rest is taken
            up by internal compression of the wedge.

    Returns:
        Compression velocity vc, detachment transport velocity vd and velocity of
        the downgoing plate. vc and vd are negative, i.e. directed towards the tip
        of the wedge.
    """
    v_downgoing = conv * conv_part
    v_wedge = -(1.0 - conv_part) * conv
    vd = deform_part * v_wedge
    vc = (1.0 - deform_part) * v_wedge
    return vc, vd, v_downgoing


def calculate_temperature_field(
    L: u.Quantity,
    Ly: u.Quantity,
    alpha: float,
    beta: float,
    Lxmin: u.Quantity,
    cellsize_wedge_top: u.Quantity,
    cellsize_wedge_bottom: u.Quantity,
    cellsize_footwall: u.Quantity,
    vd: u.Quantity,
    vc: u.Quantity,
    vxa: u.Quantity,
    vya: u.Quantity,
    v_downgoing: u.Quantity,
    surface_temperature_sea_lvl: u.Quantity,
    lapse_rate: u.Quantity,
    lab_temp: u.Quantity,
    K: u.Quantity,
    rho: u.Quantity,
    c: u.Quantity,
    H0: u.Quantity,
    e_folding_depth: float,
) -> tuple:
    """Model the steady-state temperature field of the wedge with FiPy.

    This is a wrapper around wedgex/heat_flow_model.py that converts the astropy
    quantities to SI values. FiPy and Gmsh are only imported when this function is
    called.

    Args:
        L: Length of the wedge.
        Ly: Thickness of the downgoing plate below the basal detachment.
        alpha: Slope of the land surface (m/m).
        beta: Slope of the basal detachment (m/m).
        Lxmin: Length of the downgoing plate in front of the wedge.
        cellsize_wedge_top: Cell size of the mesh near the surface of the wedge.
        cellsize_wedge_bottom: Cell size of the mesh at the base of the wedge.
        cellsize_footwall: Cell size of the mesh in the downgoing plate.
        vd: Transport velocity along the basal detachment.
        vc: Compression velocity.
        vxa: Horizontal accretion velocity.
        vya: Vertical accretion velocity.
        v_downgoing: Horizontal velocity of the downgoing plate.
        surface_temperature_sea_lvl: Surface temperature at sea level (deg C).
        lapse_rate: Change of surface temperature with elevation (deg C / m).
        lab_temp: Temperature at the base of the model domain (deg C).
        K: Thermal conductivity.
        rho: Density.
        c: Heat capacity.
        H0: Heat production at the surface.
        e_folding_depth: E-folding depth of heat production (m).

    Returns:
        x and y coordinates of the cell centers, temperature of each cell, the FiPy
        heat flux variable and the FiPy mesh.
    """
    import wedgex.heat_flow_model as hf

    velocity_unit = u.m / u.s
    Tx_, Ty_, T_, q, mesh = hf.model_heat_transport(
        L.to(u.m).value,
        Ly.to(u.m).value,
        alpha,
        beta,
        Lxmin.to(u.m).value,
        cellsize_wedge_top.to(u.m).value,
        cellsize_wedge_bottom.to(u.m).value,
        cellsize_footwall.to(u.m).value,
        vd.to(velocity_unit).value,
        vc.to(velocity_unit).value,
        vxa.to(velocity_unit).value,
        vya.to(velocity_unit).value,
        v_downgoing.to(velocity_unit).value,
        surface_temperature_sea_lvl.value,
        lapse_rate.value,
        lab_temp.value,
        K.value,
        rho.value,
        c.value,
        H0.value,
        e_folding_depth,
    )
    return Tx_ * u.m, Ty_ * u.m, T_ * u.deg_C, q, mesh


def fixed_gradient_thermal_history(
    x: u.Quantity,
    d: u.Quantity,
    alpha: float,
    surface_temperature_sea_lvl: u.Quantity,
    lapse_rate: u.Quantity,
    geothermal_gradient: u.Quantity,
) -> u.Quantity:
    """Calculate temperature histories using a constant geothermal gradient.

    Args:
        x: Horizontal position of the particles over time, one row per particle.
        d: Depth of the particles below the land surface over time.
        alpha: Slope of the land surface (m/m).
        surface_temperature_sea_lvl: Surface temperature at sea level (deg C).
        lapse_rate: Change of surface temperature with elevation (deg C / m).
        geothermal_gradient: Geothermal gradient (deg C / m).

    Returns:
        Temperature of each particle over time (deg C). Particles that are never
        inside the wedge keep a temperature of zero, as in the original code.
    """
    T_history = np.zeros(x.shape) * u.deg_C
    for j, (xs, ds) in enumerate(zip(x, d)):
        # surface temperature above the particle, using the elevation of the surface
        surface_temperatures = surface_temperature_sea_lvl + xs * alpha * lapse_rate
        if np.any(~np.isnan(ds)):
            T_history[j] = surface_temperatures + ds * geothermal_gradient
    return T_history


def calculate_thermal_history(
    thermal_history_model: str,
    x: u.Quantity,
    y: u.Quantity,
    d: u.Quantity,
    alpha: float,
    beta: float,
    L: u.Quantity,
    vc: u.Quantity,
    vd: u.Quantity,
    vxa: u.Quantity,
    vya: u.Quantity,
    surface_temperature_sea_lvl: u.Quantity,
    lapse_rate: u.Quantity,
    geothermal_gradient: u.Quantity,
    lab_temp: u.Quantity,
    Ly: u.Quantity,
    K: u.Quantity,
    rho: u.Quantity,
    c: u.Quantity,
    H0: u.Quantity,
    e_folding_depth: float,
    temperature_field: tuple | None = None,
) -> u.Quantity:
    """Calculate the temperature history of particles that move through the wedge.

    Args:
        thermal_history_model: 'numerical' to interpolate temperatures from the
            numerical heat flow model, '1d_advection' for a one-dimensional
            steady-state geotherm with vertical advection in each column, or
            'fixed_gradient' for a constant geothermal gradient.
        x: Horizontal position of the particles over time, one row per particle.
        y: Vertical position of the particles over time.
        d: Depth of the particles below the land surface over time.
        alpha: Slope of the land surface (m/m).
        beta: Slope of the basal detachment (m/m).
        L: Length of the wedge.
        vc: Compression velocity.
        vd: Transport velocity along the basal detachment.
        vxa: Horizontal accretion velocity.
        vya: Vertical accretion velocity.
        surface_temperature_sea_lvl: Surface temperature at sea level (deg C).
        lapse_rate: Change of surface temperature with elevation (deg C / m).
        geothermal_gradient: Geothermal gradient, only used for 'fixed_gradient'.
        lab_temp: Temperature at the base of the model domain (deg C).
        Ly: Thickness of the downgoing plate below the basal detachment.
        K: Thermal conductivity.
        rho: Density.
        c: Heat capacity.
        H0: Heat production at the surface.
        e_folding_depth: E-folding depth of heat production (m).
        temperature_field: Tuple with the x and y coordinates and temperatures of
            the numerical model, as returned by calculate_temperature_field. Only
            used for 'numerical'.

    Returns:
        Temperature of each particle over time (deg C).

    Raises:
        ValueError: If the thermal history model is not known, or if no
            temperature field is given for the numerical model.
    """
    if thermal_history_model == "numerical":
        if temperature_field is None:
            raise ValueError("the numerical thermal model needs a temperature_field")
        Tx, Ty, T = temperature_field[:3]
        return interpolate_thermal_history(x, y, Tx, Ty, T)

    if thermal_history_model == "1d_advection":
        import wedgex.geotherm_1d as geotherm_1d

        velocity_unit = u.m / u.s
        T_ = geotherm_1d.wedge_temperature(
            x.to(u.m).value,
            y.to(u.m).value,
            alpha,
            beta,
            L.to(u.m).value,
            vc.to(velocity_unit).value,
            vd.to(velocity_unit).value,
            vxa.to(velocity_unit).value,
            vya.to(velocity_unit).value,
            surface_temperature_sea_lvl.value,
            lapse_rate.value,
            lab_temp.value,
            Ly.to(u.m).value,
            K.value,
            rho.value,
            c.value,
            H0.value,
            e_folding_depth,
        )
        return T_ * u.deg_C

    if thermal_history_model == "fixed_gradient":
        return fixed_gradient_thermal_history(
            x, d, alpha, surface_temperature_sea_lvl, lapse_rate, geothermal_gradient
        )

    message = (
        f"unknown thermal_history_model '{thermal_history_model}', "
        "choose 'numerical', '1d_advection' or 'fixed_gradient'"
    )
    raise ValueError(message)


def closure_age_range(
    time: u.Quantity, temperature: u.Quantity, thermochron_system: str
) -> tuple:
    """Calculate a closure age with the range given by the uncertain kinetics.

    The range uses the min and max kinetic parameters of AFT and MAr, and a closure
    temperature that is 25 K lower or higher for ZHe. For other thermochronometers
    the range has zero width.

    Args:
        time: Time before present, positive values.
        temperature: Temperature history (K).
        thermochron_system: Name of the thermochronometer, for instance 'AFT'.

    Returns:
        Three tuples (age, closure temperature): the best estimate, the lower and
        the upper limit of the range.
    """
    best = thermochron_functions.calculate_closure_age(
        time, temperature, thermochron_system=thermochron_system
    )
    if thermochron_system in ("AFT", "MAr"):
        low = thermochron_functions.calculate_closure_age(
            time, temperature, thermochron_system=thermochron_system + "_min"
        )
        high = thermochron_functions.calculate_closure_age(
            time, temperature, thermochron_system=thermochron_system + "_max"
        )
    elif thermochron_system == "ZHe":
        low = thermochron_functions.calculate_closure_age(
            time,
            temperature,
            thermochron_system="ZHe",
            closure_temperature_error=-25.0 * u.K,
        )
        high = thermochron_functions.calculate_closure_age(
            time,
            temperature,
            thermochron_system="ZHe",
            closure_temperature_error=25.0 * u.K,
        )
    else:
        low, high = best, best
    return best, low, high


def calculate_age_profiles(
    t: u.Quantity,
    T_history: u.Quantity,
    thermochron_systems: list,
    thermochron_model: str,
    resetting_temperatures: list,
    uncertainty_range: bool = True,
) -> tuple:
    """Calculate modelled ages for particles that end at the land surface.

    The temperature history of each particle is used up to the first missing
    value, i.e. up to the moment the particle leaves the model domain back in time.

    Args:
        t: Time steps, negative values back in time from the present.
        T_history: Temperature of each particle over time (deg C).
        thermochron_systems: Names of the thermochronometers.
        thermochron_model: 'Dodson' or 'simple' (fixed closure temperature).
        resetting_temperatures: Closure temperature of each thermochronometer, only
            used for the 'simple' model.
        uncertainty_range: Calculate the range of ages that follows from the
            uncertain kinetic parameters. This takes three times longer.

    Returns:
        Arrays with the modelled ages and the lower and upper limits of the age
        range, with one row per particle and one column per thermochronometer. For
        the 'simple' model, or without the uncertainty range, the limits are equal
        to the modelled ages.
    """
    n_points = len(T_history)
    shape = (n_points, len(thermochron_systems))
    ages = np.zeros(shape) * u.year
    ages_min = np.zeros(shape) * u.year
    ages_max = np.zeros(shape) * u.year

    for i, thermochron_system in enumerate(thermochron_systems):
        for j in range(n_points):
            Tpi = T_history[j].to(u.K, equivalencies=u.temperature())
            missing = np.where(np.isnan(Tpi))[0]
            n_ok = missing[0] if len(missing) > 0 else len(Tpi)
            time = -t[:n_ok]
            temperature = Tpi[:n_ok]

            if len(time) <= 1:
                continue
            if thermochron_model != "simple" and len(time) < MIN_DODSON_POINTS:
                continue
            if thermochron_model == "simple":
                ages[j, i] = calculate_closure_age_simple(
                    time, temperature, resetting_temperatures[i]
                )
                # the simple model has no uncertainty range
                ages_min[j, i], ages_max[j, i] = ages[j, i], ages[j, i]
            elif uncertainty_range:
                best, low, high = closure_age_range(
                    time, temperature, thermochron_system
                )
                ages[j, i], ages_min[j, i], ages_max[j, i] = best[0], low[0], high[0]
            else:
                age, closure_temperature = thermochron_functions.calculate_closure_age(
                    time, temperature, thermochron_system=thermochron_system
                )
                ages[j, i], ages_min[j, i], ages_max[j, i] = age, age, age

    return ages, ages_min, ages_max


def calculate_sample_ages(
    t: u.Quantity,
    T_history_samples: u.Quantity,
    thermochron_system_samples: np.ndarray,
    thermochron_systems: list,
    thermochron_model: str,
    resetting_temperatures: list,
) -> u.Quantity:
    """Calculate the modelled thermochronometer age of each sample.

    Args:
        t: Time steps, negative values back in time from the present.
        T_history_samples: Temperature of each sample over time (deg C).
        thermochron_system_samples: Thermochronometer of each sample.
        thermochron_systems: Names of the thermochronometers that are modelled.
        thermochron_model: 'Dodson' or 'simple' (fixed closure temperature).
        resetting_temperatures: Closure temperature of each thermochronometer, only
            used for the 'simple' model.

    Returns:
        Modelled age of each sample. Samples that are not reset in the model, or
        that are measured with a thermochronometer that is not modelled, have an
        age of NaN or zero.
    """
    n_samples = len(T_history_samples)
    modelled_ages = np.zeros(n_samples) * u.year

    for i, thermochron_system in enumerate(thermochron_systems):
        for j in np.where(thermochron_system_samples == thermochron_system)[0]:
            Tpi = T_history_samples[j].to(u.K, equivalencies=u.temperature())
            ind_ok = ~np.isnan(Tpi)
            if np.sum(ind_ok) <= 1:
                continue
            if thermochron_model != "simple" and np.sum(ind_ok) < MIN_DODSON_POINTS:
                continue
            time = -t[ind_ok]
            if thermochron_model == "simple":
                modelled_ages[j] = calculate_closure_age_simple(
                    time, Tpi[ind_ok], resetting_temperatures[i]
                )
            else:
                modelled_ages[j], closure_temperature = (
                    thermochron_functions.calculate_closure_age(
                        time, Tpi[ind_ok], thermochron_system=thermochron_system
                    )
                )

    return modelled_ages


def calculate_model_fit(
    measured_ages: u.Quantity,
    age_uncertainty: u.Quantity,
    modelled_ages: u.Quantity,
    max_age: u.Quantity,
) -> dict:
    """Compare modelled and measured ages.

    Samples that are not reset in the model get the maximum modelled time as their
    age, which is a lower limit of their age. Without this, these samples would be
    left out of the model error, and a calibration could improve the model fit by
    producing temperatures that are too low to reset the samples.

    Args:
        measured_ages: Measured ages.
        age_uncertainty: One sigma uncertainty of the measured ages.
        modelled_ages: Modelled ages, NaN for samples that are not reset.
        max_age: Age given to samples that are not reset in the model.

    Returns:
        Dictionary with the measured and modelled ages that are compared (data,
        prediction, uncertainty, as quantities), the mask of the samples used
        (used), the number of samples that are not reset (n_not_reset), and the
        statistics in years: mean error (ME), mean absolute error (MAE), root mean
        squared error (RMSE), coefficient of determination (R2), the misfit
        function of PECUBE (misfit) and chi squared (chisq).
    """
    prediction = modelled_ages.copy()
    not_reset = np.isnan(prediction) & (~np.isnan(measured_ages))
    prediction[not_reset] = max_age

    used = (~np.isnan(measured_ages)) & (~np.isnan(prediction))
    data = measured_ages[used]
    prediction = prediction[used]
    uncertainty = age_uncertainty[used]

    data_ = data.to(u.year).value
    prediction_ = prediction.to(u.year).value
    uncertainty_ = uncertainty.to(u.year).value

    return {
        "data": data,
        "prediction": prediction,
        "uncertainty": uncertainty,
        "used": used,
        "n_not_reset": int(np.sum(not_reset)),
        "ME": np.mean(data_ - prediction_),
        "MAE": sklearn.metrics.mean_absolute_error(data_, prediction_),
        "RMSE": np.sqrt(sklearn.metrics.mean_squared_error(data_, prediction_)),
        "R2": sklearn.metrics.r2_score(data_, prediction_),
        "misfit": misfit_function(data_, uncertainty_, prediction_),
        "chisq": np.sum(((prediction_ - data_) / uncertainty_) ** 2),
    }


def calculate_cooling_ages_simple(t, x_samples, d_samples, resetting_temperatures_samples, T_history_samples,
                                  surface_temperature_sea_lvl, lapse_rate, geothermal_gradient,
                                  default_exhumation_rate, L,
                                  calculate_non_reset_age=True, buffer=0.99,
                                  verbose=False, debug=True):
    """
    Calculate cooling ages using a simple fixed closure temperature
    """

    n_samples = len(d_samples)
    calculate_non_reset_age = True
    buffer = 0.99

    modelled_age_samples = np.zeros(n_samples) * u.year

    for j, resetting_temperature_sample, xs, ds, T_history_sample in zip(list(range(n_samples)),
                                                                         resetting_temperatures_samples,
                                                                         x_samples, d_samples, T_history_samples):

        # find indices of steps when particle is inside the model domain
        ind = (np.isnan(ds) == False) & (np.isnan(T_history_sample) == False)

        # if the particle is in the model domain at least part of the time
        if np.any(ind):

            # T_history_sample = surface_Ts + ds * geothermal_gradient

            # get age of sample for section in the model domain
            # if max temp < resetting temp
            if T_history_sample[ind].max() > resetting_temperature_sample:
                age_int = np.interp(resetting_temperature_sample, T_history_sample[ind], t[ind])

                # otherwise assume that the sample was at the same temp as the last
            elif calculate_non_reset_age is True:

                # ind2 = np.isnan(xs) == False
                # if np.any(ind2):
                #    print(xs[ind2].max())

                # todo: figure out if sample comes from foreland or hinterland
                # buffer = 0.99
                if np.any(xs >= (L * buffer)):
                    # from_foreland = False
                    age_int = np.nan
                else:

                    age_int = - (resetting_temperature_sample - surface_temperature_sea_lvl) \
                              / (default_exhumation_rate * geothermal_gradient)
            else:
                age_int = np.nan

        elif calculate_non_reset_age is True:

            ind2 = np.isnan(xs) == False
            if np.any(ind2):
                print(xs[ind2].max())

            # todo: figure out if sample comes from foreland or hinterland
            if np.any(ind2) and np.max(xs[ind2]) >= L:
                # from_foreland == False
                age_int = np.nan

            else:

                age_int = - (resetting_temperature_sample - surface_temperature_sea_lvl) \
                          / (default_exhumation_rate * geothermal_gradient)
        else:
            age_int = np.nan

        if np.isnan(age_int) == False:
            try:
                modelled_age_samples[j] = -age_int / 1e6
            except:
                print(modelled_age_samples[j], age_int, default_exhumation_rate, geothermal_gradient)
        else:
            modelled_age_samples[j] = np.nan

    return modelled_age_samples


def calculate_cooling_ages_old(t, x_samples, d_samples, alpha, resetting_temperatures_samples,
                               surface_temperature_sea_lvl, lapse_rate, geothermal_gradient,
                               default_exhumation_rate, L,
                               calculate_non_reset_age=True, buffer=0.99):
    """
    Calculate cooling ages for samples


    Parameters
    ----------
    t : array-like
        Time (yr)
    x_samples  : array-like
        x-coordinates of particle trajectories of samples
    d_samples : array-like
        depth of particle trajectories for samples
    alpha : float
        slope of the land surface
    resetting_temperatures_samples : array-like
        resetting temperature of each sample
    surface_temperature_sea_lvl : float
        surface temperature at sea level (degr. C)
    lapse_rate : float
        atmospheric lapse rate (degr. C / m)
    geothermal_gradient : float
        geothermal gradient (degr. C / m)
    calculate_non_reset_age : boolean
        Estimate an age for samples that have not reached their resetting temperature inside
        the wedge. Default=True
    default_exhumation_rate: float
        Default exhumation rate to calculate the non-reset age
    buffer: float
        buffer for checking if samples originate in the hinterland or not.
        all samples with the first point at x >= L * buffer are considered to have originated in the hinterland,
        all others in the foreland. This is a bit hackish, will be replaced by something more elegant at some stage.
    verbose : boolean
        extra output
    debug : boolean
        Flag for debugging the code

    Returns
    -------
    modelled_age_samples : array-like
        Modelled thermochronometer ages (Ma)
    """

    # calculate surface temperature
    # surface_temp_samples = surface_temperature_sea_lvl + lapse_rate * xp
    # resetting_depths = (resetting_temperatures - surface_temp_samples) / geothermal_gradient

    # target_depths_samples = resetting_depths

    n_samples = len(x_samples)

    modelled_age_samples = np.zeros((n_samples))

    y0_samples = x_samples * alpha

    for j, resetting_temperature_sample, y0s, xs, ds in zip(list(range(n_samples)),
                                                            resetting_temperatures_samples,
                                                            y0_samples, x_samples, d_samples):

        surface_Ts = surface_temperature_sea_lvl + y0s * lapse_rate

        ind = np.isnan(ds) == False

        if np.any(ind):

            T_history_sample = surface_Ts + ds * geothermal_gradient

            if T_history_sample[ind].max() > resetting_temperature_sample:
                age_int = np.interp(resetting_temperature_sample, T_history_sample[ind], t[ind])
            elif calculate_non_reset_age is True:

                # ind2 = np.isnan(xs) == False
                # if np.any(ind2):
                #    print(xs[ind2].max())

                # todo: figure out if sample comes from foreland or hinterland
                # buffer = 0.99
                if np.any(xs >= (L * buffer)):
                    # from_foreland = False
                    age_int = np.nan
                else:

                    age_int = - (resetting_temperature_sample - surface_temperature_sea_lvl) \
                              / (default_exhumation_rate * geothermal_gradient)
            else:
                age_int = np.nan

        elif calculate_non_reset_age is True:

            ind2 = np.isnan(xs) == False
            if np.any(ind2):
                print(xs[ind2].max())

            # todo: figure out if sample comes from foreland or hinterland
            if np.any(ind2) and np.max(xs[ind2]) >= L:
                # from_foreland == False
                age_int = np.nan

            else:

                age_int = - (resetting_temperature_sample - surface_temperature_sea_lvl) \
                          / (default_exhumation_rate * geothermal_gradient)
        else:
            age_int = np.nan

        if np.isnan(age_int) == False:
            modelled_age_samples[j] = -age_int / 1e6
        else:
            modelled_age_samples[j] = np.nan

    return modelled_age_samples


def compare_modelled_and_measured_ages(params, params_to_change, limit_params, t, x0_samples,
                                       alpha, beta, L, vc, vd, vxa, vya,
                                       surface_temperature_sea_lvl, lapse_rate, geothermal_gradient,
                                       measured_ages, age_uncertainty,
                                       default_exhumation_rate,
                                       metric_to_return,
                                       thermal_history_model,
                                       Ly, Lxmin, cellsize_wedge_top, cellsize_wedge_bottom, cellsize_footwall,
                                       lab_temp, K, rho, c, H0, e_folding_depth, v_downgoing,
                                       thermochron_model, thermochron_systems, thermochron_system_samples,
                                       resetting_temperatures,
                                       return_all=False,
                                       verbose=True,
                                       fixed_params=None,
                                       param_bounds=None):
    """
    Calculate particle trajectories and cooling ages and compare these to measured ages

    Parameters
    ----------
    params : list
        parameter values for this particular model run
    params_to_change : list
        List of names of parameters to change
    limit_params : boolean
        Option to limit parameters to within realistic ranges. vc<=0, vd<=0, vxa>=0, vya>=0
    t : array-like
        Time (yr)
    x0_samples  : array-like
        x-coordinates of starting points of samples (m)
    alpha : float
        slope of the surface (m/m)
    beta : float
        slope of the base of the wedge (m/m)
    L : float
        Length of the wedge (m)
    vc : float
        Compression velocity (m/yr)
    vd : float
        Horizontal component of transport velocity along the basal detachment (m/yr)
    vxa : float
        Horizontal transport velocity due to accretion (m/yr)
    vya : float
        Vertical transport velocity due to accretion (m/yr)
    surface_temperature_sea_lvl : float
        surface temperature at sea level (degr. C)
    lapse_rate : float
        atmospheric lapse rate (degr. C / m)
    geothermal_gradient : float
        geothermal gradient (degr. C / m)
    measured_ages : array-like
        Measured thermochronometer ages (Ma)
    age_uncertainty : array-like
        Uncertainty of measured thermochronometer ages (Ma)
    default_exhumation_rate : float
        default exhumation rate, used to calculate the age for samples that have not been reset inside
        the wedge
    metric_to_return : string
        option for the error metric to return. 'all' for ME, MAE, R2,
        or 'MAE' for the mean absolute error, 'R2' for the coefficient of determination, 'RMSE' for root mean squared error
    thermal_history_model : string
        model for the temperature of the samples. 'numerical' for the steady-state two-dimensional heat flow model, which requires FiPy and Gmsh, '1d_advection' for a one-dimensional steady-state geotherm with vertical advection by erosion in each column (wedgex/geotherm_1d.py), or 'fixed_gradient' for a constant geothermal gradient
    return_all : boolean
        full output, containing the following variables: (y0_samples, x_samples, y_samples,
        resetting_temperatures_samples, d_samples, data, prediction, ME, MAE, R2)
    verbose : boolean
        more extensive screen output
    fixed_params : dict, optional
        values for the total convergence rate (m/yr) and the partitioning factors conv_part and deform_part when these are not in params_to_change, for instance {'deform_part': 1.0} for a model experiment with transport along the basal detachment only. Note that deform_part is the share of the convergence of the wedge that is taken up by transport along the basal detachment.
    param_bounds : dict, optional
        lower and upper limits of calibrated parameters, for instance {'convergence': [0.0, 0.025]} in m/yr. Parameter values outside these limits return a very large model error that increases with the distance to the limit, so that the calibration stays within the limits. Only used when return_all is False.

    Returns
    -------
    MAE : float
        Mean absolute error modelled and measured ages (Ma)
    """

    year = 365.25 * 24 * 3600.

    # vc, vd, vxa, vya = params

    if fixed_params is None:
        fixed_params = {}

    # return a very large model error for parameter values outside the limits, without running the model
    if param_bounds is not None and return_all is False:
        penalty = 0.0
        for name, (lower, upper) in param_bounds.items():
            if name in params_to_change:
                value = params[params_to_change.index(name)]
                excess = max(lower - value, value - upper, 0.0)
                if excess > 0:
                    penalty += 1.0 + excess / (upper - lower)
        if penalty > 0:
            if verbose is True:
                print('parameter values outside the limits: ', params)
            return 1e12 * penalty

    if 'convergence' in params_to_change or 'convergence' in fixed_params:
        # the total convergence rate is either calibrated or fixed at a value given in fixed_params (m/yr), for instance the geodetic convergence rate
        if 'convergence' in params_to_change:
            conv = params[params_to_change.index('convergence')] * u.m / u.year
        else:
            conv = fixed_params['convergence'] * u.m / u.year

        # the partitioning factors are either calibrated or fixed at a value given in fixed_params, for model
        # experiments with transport along the detachment only (deform_part = 1) or compression only (deform_part = 0)
        if 'conv_part' in params_to_change:
            conv_part = params[params_to_change.index('conv_part')]
        else:
            conv_part = fixed_params['conv_part']
        if 'deform_part' in params_to_change:
            def_part = params[params_to_change.index('deform_part')]
        else:
            def_part = fixed_params['deform_part']

        vc, vd, v_downgoing = convergence_to_velocities(conv, conv_part, def_part)

    if 'alpha' in params_to_change:
        alpha = params[params_to_change.index('alpha')]
    if 'beta' in params_to_change:
        beta = params[params_to_change.index('beta')]
    if 'geothermal_gradient' in params_to_change:
        geothermal_gradient = params[params_to_change.index('geothermal_gradient')]
    if 'vc' in params_to_change:
        vc = params[params_to_change.index('vc')] * u.m / u.year
    if 'vd' in params_to_change:
        vd = params[params_to_change.index('vd')] * u.m / u.year
    if 'vxa' in params_to_change:
        vxa = params[params_to_change.index('vxa')] * u.m / u.year
    if 'vya' in params_to_change:
        vya = params[params_to_change.index('vya')] * u.m / u.year

    if limit_params is True:
        # make sure params have correct sign
        # negative for vc, vd and positive for vxa, vya
        if vc >= 0:
            vc = -1e-7 * u.m / u.year
        if vd >= 0:
            vd = -1e-7 * u.m / u.year
        if vxa < 0:
            vxa = 0 * u.m / u.year
        if vya < 0:
            vya = 0 * u.m / u.year

    if verbose is True:
        print('parameters that were changed: ', params_to_change)
        print('parameter values: ', params)

    x_samples_, y_samples_, d_samples_ = run_model_multiple_samples(t, x0_samples,
                                                                    alpha, beta, L, vc, vd, vxa, vya)

    x_samples, y_samples, d_samples = x_samples_ * u.m, y_samples_ * u.m, d_samples_ * u.m
    # print(t, x0_samples, alpha, beta, L, vc, vd, vxa, vya)
    # print(x_samples, y_samples)
    # print(bla)

    y0_samples = x_samples * alpha

    if thermal_history_model == 'numerical':
        temperature_field = calculate_temperature_field(
            L, Ly, alpha, beta, Lxmin, cellsize_wedge_top, cellsize_wedge_bottom, cellsize_footwall,
            vd, vc, vxa, vya, v_downgoing, surface_temperature_sea_lvl, lapse_rate, lab_temp,
            K, rho, c, H0, e_folding_depth)
        T_ = temperature_field[2].value
        print("modelled temps ", T_.mean(), T_.min(), T_.max())
    else:
        temperature_field = None

    sys.stdout.write('.')
    sys.stdout.flush()

    # temperature history of the samples
    T_history_samples = calculate_thermal_history(
        thermal_history_model, x_samples, y_samples, d_samples, alpha, beta, L, vc, vd, vxa, vya,
        surface_temperature_sea_lvl, lapse_rate, geothermal_gradient, lab_temp, Ly, K, rho, c, H0,
        e_folding_depth, temperature_field=temperature_field)

    modelled_ages = calculate_sample_ages(t, T_history_samples, thermochron_system_samples,
                                          thermochron_systems, thermochron_model, resetting_temperatures)

    # samples that are not reset in the model get the maximum modelled time as their age
    fit = calculate_model_fit(measured_ages, age_uncertainty, modelled_ages, np.max(np.abs(t)))
    ME, MAE, RMSE, R2 = fit['ME'], fit['MAE'], fit['RMSE'], fit['R2']
    data, prediction = fit['data'], fit['prediction']
    # the misfit of the calibration is the misfit function of PECUBE multiplied by the number of ages
    misfit = fit['misfit'] * len(data)
    chi_sq = fit['chisq']

    if verbose is True:
        ma = prediction[np.isnan(prediction) == False]
        print("modelled ages, min., mean, max.: ", ma.min(), ma.mean(), ma.max())
        print("samples that are not reset in the model: %i" % fit['n_not_reset'])
        print("\tME = ", ME / 1e6)
        print('\tMAE = ', MAE / 1e6)
        print('\tRMSE = ', RMSE / 1e6)
        print('\tR2 = ', R2)
        print('\tmisfit = ', misfit)
        print('\tchi squared = ', chi_sq)
        print('-----')

    if return_all is True:
        return (y0_samples, x_samples, y_samples, d_samples,
                data, prediction, ME, MAE, R2)
    if metric_to_return == 'all':
        return ME, MAE, R2
    elif metric_to_return == 'R2':
        return R2
    elif metric_to_return == 'MAE':
        return MAE
    elif metric_to_return == 'RMSE':
        return RMSE
    elif metric_to_return == 'misfit':
        return float(misfit)
    elif metric_to_return == 'chisq':
        return float(chi_sq)
    else:
        return MAE
