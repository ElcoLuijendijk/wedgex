"""
Steady-state one-dimensional geotherms with vertical advection, an approximation of the temperature field of the wedge that does not require the numerical heat flow model.

Each vertical column of the model domain is divided into two layers: the wedge, in which rocks move towards the land surface with the local erosion rate, and the downgoing plate below the basal detachment, in which heat is transported by conduction only. The downgoing plate moves mostly parallel to the detachment, and a vertical velocity in this layer would result in unrealistically high temperatures in a one-dimensional model. The temperature in each layer follows from the steady-state advection-conduction equation with exponentially decreasing radiogenic heat production, which has a closed-form solution. This extends the solution of Bredehoeft and Papadopulos (1965) for a single layer without heat production. The temperature is fixed at the land surface and at the base of the model domain, and temperature and conductive heat flow are continuous at the basal detachment. The boundary conditions are the same as in the numerical model in wedgex/heat_flow_model.py. Lateral conduction and horizontal advection of heat are not included. Because the horizontal advection of cold material into the wedge is ignored, the approximation overestimates temperatures in the interior of the wedge. A comparison with the numerical model showed differences of up to about 20 percent for an erosion rate of about 1.5 mm/yr (Kuru Chu cross-section), but up to a factor of two for erosion rates of 2 to 3 mm/yr (central Nepal cross-section).

All variables are in SI units, without astropy units.
"""

import numpy as np

import wedgex.wedgeqs as wedgeqs


def homogeneous_solution(s, u, kappa):
    """
    Homogeneous solution of the steady-state advection-conduction equation and its derivative.

    The function (kappa / u) * (1 - exp(-u s / kappa)) is used instead of exp(-u s / kappa), because it remains well defined for small or zero advection velocities, where it approaches s.

    Parameters
    ----------
    s : array-like
        Depth below the top of the layer (m)
    u : array-like
        Upward velocity of rocks in the layer (m/s)
    kappa : float
        Thermal diffusivity (m2/s)

    Returns
    -------
    g : array-like
        Value of the homogeneous solution
    dg : array-like
        Derivative of the homogeneous solution with respect to depth
    """

    a = u / kappa
    small = np.abs(a * s) < 1e-10
    a_safe = np.where(small, 1.0, a)
    g = np.where(small, s, -np.expm1(-a_safe * s) / a_safe)
    dg = np.exp(-a * s)

    return g, dg


def avoid_resonance(u, kappa, h):
    """
    Shift velocities that are very close to kappa / h, for which the particular solution for exponential heat production is undefined.

    The velocity is shifted by 0.1 percent of kappa / h, which has a negligible effect on temperature.
    """

    u = np.asarray(u, dtype=float)
    resonance = np.abs(kappa - u * h) < 1e-3 * kappa

    return np.where(resonance, kappa / h * (1.0 + 1e-3), u)


def particular_coefficient(u, kappa, A0, h):
    """
    Coefficient B of the particular solution B exp(-z / h) for exponentially decreasing heat production.
    """

    return -A0 * h ** 2 / (kappa - u * h)


def two_layer_geotherm(z, h_wedge, h_base, u_wedge, u_base, T_surface, T_base, K, rho, c, H0, e_folding_depth):
    """
    Temperature at depth z in a column with an advecting wedge on top of a downgoing plate.

    The steady-state temperature in each layer follows from kappa T'' + u T' + A0 exp(-z / h) = 0, with z the depth below the land surface, u the upward velocity of rocks, kappa = K / (rho c) the thermal diffusivity and A0 = H0 / (rho c).

    Parameters
    ----------
    z : array-like
        Depth below the land surface (m)
    h_wedge : array-like
        Thickness of the wedge (m)
    h_base : float
        Thickness of the layer below the basal detachment (m)
    u_wedge : array-like
        Upward velocity of rocks in the wedge, which equals the erosion rate (m/s)
    u_base : array-like
        Upward velocity of rocks below the basal detachment, negative for a downgoing plate (m/s)
    T_surface : array-like
        Temperature at the land surface (degr. C)
    T_base : float
        Temperature at the base of the column (degr. C)
    K : float
        Thermal conductivity (W m-1 K-1)
    rho : float
        Density (kg m-3)
    c : float
        Heat capacity (J kg-1 K-1)
    H0 : float
        Heat production at the land surface (W m-3)
    e_folding_depth : float
        Depth at which heat production has decreased by a factor e (m)

    Returns
    -------
    T : array-like
        Temperature (degr. C)
    """

    kappa = K / (rho * c)
    A0 = H0 / (rho * c)
    h = e_folding_depth

    u_wedge = avoid_resonance(u_wedge, kappa, h)
    u_base = avoid_resonance(u_base, kappa, h)

    # the homogeneous solution is evaluated in both layers for all depths, and overflow can occur in the layer that is not used
    old_settings = np.seterr(over='ignore')

    B1 = particular_coefficient(u_wedge, kappa, A0, h)
    B2 = particular_coefficient(u_base, kappa, A0, h)

    g1, dg1 = homogeneous_solution(h_wedge, u_wedge, kappa)
    g2, _ = homogeneous_solution(h_base, u_base, kappa)

    E = np.exp(-h_wedge / h)
    Eb = np.exp(-(h_wedge + h_base) / h)

    # coefficients that follow from the boundary conditions at the surface and the base and from continuity of temperature and heat flow at the detachment
    C11 = T_surface - B1
    C21 = ((T_base - C11 - (B1 - B2) * E - (B2 - B1) * E / h * g2 - B2 * Eb)
           / (g1 + dg1 * g2))
    C12 = C11 + C21 * g1 + (B1 - B2) * E
    C22 = C21 * dg1 + (B2 - B1) * E / h

    in_wedge = z <= h_wedge
    gz1, _ = homogeneous_solution(z, u_wedge, kappa)
    gz2, _ = homogeneous_solution(z - h_wedge, u_base, kappa)
    T_wedge = C11 + C21 * gz1 + B1 * np.exp(-z / h)
    T_lower = C12 + C22 * gz2 + B2 * np.exp(-z / h)

    np.seterr(**old_settings)

    return np.where(in_wedge, T_wedge, T_lower)


def wedge_temperature(x, y, alpha, beta, L, vc, vd, vxa, vya,
                      sea_lvl_temp, lapse_rate, lab_temp, Ly, K, rho, c, H0, e_folding_depth):
    """
    Temperature at points (x, y) in the wedge, using a one-dimensional advective geotherm for each vertical column.

    The upward velocity in the wedge is the erosion rate at the land surface above each point, which in steady state equals vy - alpha vx at the surface. Below the detachment heat is transported by conduction only. The geometry and boundary conditions follow wedgex/heat_flow_model.py: the base of the model domain is a distance Ly below the basal detachment, where the temperature equals lab_temp.

    Parameters
    ----------
    x, y : array-like
        Coordinates of the points (m)
    alpha, beta : float
        Slope of the land surface and of the basal detachment (m/m)
    L : float
        Length of the wedge (m)
    vc, vd, vxa, vya : float
        Compression, detachment and accretion velocities (m/s)
    sea_lvl_temp : float
        Surface temperature at sea level (degr. C)
    lapse_rate : float
        Change of surface temperature with elevation (degr. C / m)
    lab_temp : float
        Temperature at the base of the model domain (degr. C)
    Ly : float
        Distance between the basal detachment and the base of the model domain (m)
    K, rho, c, H0, e_folding_depth : float
        Thermal conductivity, density, heat capacity, surface heat production and e-folding depth of heat production

    Returns
    -------
    T : array-like
        Temperature (degr. C)
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    surface_elev = np.maximum(alpha * x, 0.0)
    h_wedge = np.maximum((alpha - beta) * x, 0.0)
    z = surface_elev - y

    vx_s, vy_s = wedgeqs.velocity_compression_and_transport(x, alpha * x, alpha, beta, L, vc, vd, vxa, vya)
    erosion_rate = np.where(x > 0, vy_s - alpha * vx_s, 0.0)
    u_base = np.zeros_like(erosion_rate)

    T_surface = sea_lvl_temp + surface_elev * lapse_rate

    return two_layer_geotherm(z, h_wedge, Ly, erosion_rate, u_base, T_surface, lab_temp,
                              K, rho, c, H0, e_folding_depth)
