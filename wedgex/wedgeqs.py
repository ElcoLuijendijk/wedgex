"""
Functions with analytical solutions for the exhumation of an orogenic wedge
A numerical solution is also included that is based on an analytical solution of velocity fields and numerical
particle tracking using these fields.

"""

import numpy as np


def geometry_coefficients(alpha, beta):
    """
    Coefficients epsilon and zeta of the vertical velocity due to compression of the wedge, vyc = vn * (epsilon * y + zeta * x)

    The vertical velocity follows from a linear interpolation between the velocity parallel to the base of the wedge and the velocity at the land surface. The velocity at the land surface follows from a volume balance in which the erosional outflux through the sloping land surface, including the flux carried by the horizontal velocity, equals the influx at the back of the wedge. This results in an incompressible velocity field, vyc = vn * (2 * beta * x - y), so that epsilon = -1 and zeta = 2 * beta.

    Earlier versions used epsilon = -2 - beta / (alpha - beta) and zeta = 2 * beta + alpha * beta / (alpha - beta). These omitted the flux carried by the horizontal velocity through the sloping land surface, which resulted in a velocity field that is not volume conserving for alpha > 0.

    Parameters
    ----------
    alpha : float
        The slope of the land surface (m/m). Not used for the current coefficients, but kept so that the function signature reflects the wedge geometry.
    beta : float
        The slope of the base of the wedge (m/m)

    Returns
    -------
    epsilon : float
        Coefficient for the vertical position in the expression for vertical velocity
    zeta : float
        Coefficient for the horizontal position in the expression for vertical velocity
    """

    epsilon = -1.0
    zeta = 2.0 * beta

    return epsilon, zeta


def analytical_solution(
    t, x0, alpha, beta, L, vc, vd, vxa, vya, remove_particles_outside_wedge=True
):
    """
    Analytical solution for rock particle trajectories in an orogenic wedge subject to compression, transport and
    accretion

    Parameters
    ----------
    t : array_like
        Time at which to evaluate the particle positions (s). Note that time should be negative to calculate historical
        particle trajectories
    x0 : float or array_like
        Initial horizontal position of the rock particle at t=0. Note that the particle is automatically placed at
        the land surface.
    alpha : float
        The slope of the land surface (m/m)
    beta : float
        The slope of the base of the wedge (m/m)
    L : float
        The length of the wedge (m)
    vc : float
        Horizontal compression velocity of the wedge (m/s)
    vd : float
        Horizontal transport velocity along a basal detachment (m/s)
    vxa : float
        Horizontal accretion velocity (m/s)
    vya : float
        Vertical accretion velocity (m/s)

    Returns
    -------
    x : array-like
        Horizontal positions of the particle over time
    y : array-like
        Vertical positions of the particle over time

    """

    # geometry coefficients
    epsilon, zeta = geometry_coefficients(alpha, beta)

    # calculate normalized compression velocity
    vn = vc / L

    # calculate transport velocity
    vxt = vd + vxa
    vyt = beta * vd + vya

    # solution for the horizontal position of rock particles over time
    x = (x0 + vxt / vn) * np.exp(vn * t) - vxt / vn

    # solution for the vertical position of rock particles over time
    y = (
        alpha * x0
        + beta * (x0 + vxt / vn) * (np.exp(vn * (1 - epsilon) * t) - 1)
        - ((vyt - zeta * vxt) / (vn * epsilon) * (np.exp(-vn * epsilon * t) - 1))
    ) * np.exp(vn * epsilon * t)

    # remove particles below bottom wedge
    b = beta * x
    below_domain = y <= b
    left_of_bnd = x <= 0
    right_of_bnd = x >= L

    if remove_particles_outside_wedge is True:
        y[below_domain] = np.nan
        x[below_domain] = np.nan

        x[left_of_bnd] = np.nan
        y[left_of_bnd] = np.nan

        x[right_of_bnd] = np.nan
        y[right_of_bnd] = np.nan

    else:
        # particles that move outside of wedge will keep their last position
        if np.any(below_domain):
            y[below_domain] = b[below_domain]
        if np.any(left_of_bnd):
            x[left_of_bnd] = 0.0
            if np.any(left_of_bnd == False):
                y[left_of_bnd] = y[left_of_bnd == False][-1]
            # else:
            #    y[left_of_bnd] = y[0]
        if np.any(right_of_bnd):
            x[right_of_bnd] = L
            if np.any(right_of_bnd == False):
                y[right_of_bnd] = y[right_of_bnd == False][-1]
            else:
                y[right_of_bnd] = y[0]

    return x, y


def analytical_solution_simplified(t, x0, alpha, beta, L, vc, vd, vxa, vya):
    """
    Simplified analytical solution for rock particle trajectories
    in an orogenic wedge subject to compression, transport and accretion

    Parameters
    ----------
    t : array_like
        Time at which to evaluate the particle positions (s). Note that time should be negative to calculate historical
        particle trajectories
    x0 : float or array_like
        Initial horizontal position of the rock particle at t=0. Note that the particle is automatically placed at
        the land surface.
    alpha : float
        The slope of the land surface (m/m)
    beta : float
        The slope of the base of the wedge (m/m)
    L : float
        The length of the wedge (m)
    vc : float
        Horizontal compression velocity of the wedge (m/s)
    vd : float
        Horizontal transport velocity along a basal detachment (m/s)
    vxa : float
        Horizontal accretion velocity (m/s)
    vya : float
        Vertical accretion velocity (m/s)

    Returns
    -------
    x : array-like
        Horizontal positions of the particle over time
    y : array-like
        Vertical positions of the particle over time

    """

    # geometry coefficient
    epsilon, _zeta = geometry_coefficients(alpha, beta)

    # calculate normalized compression velocity
    vn = vc / L

    # calculate transport velocity
    vxt = vd + vxa
    vyt = beta * vd + vya

    # solution for the horizontal position of rock particles over time
    x = (x0 + vxt / vn) * np.exp(vn * t) - vxt / vn

    # solution for the depth of rock particles over time
    d = -vyt * t + (alpha - beta) * x0 * (np.exp(vn * t) - np.exp(epsilon * vn * t))

    # calculate vertical position
    y = alpha * x0 - d

    # remove particles below bottom wedge
    b = beta * x
    outside_domain = y < b
    y[outside_domain] = np.nan

    return x, y


def velocity_compression_and_transport(
    xs, ys, alpha, beta, L, vc, vd, vxa, vya, return_all=False
):
    """
    Calculate the velocity of rock particles inside an orogenic wedge due to transport, compression and accretion

    Parameters
    ----------
    xs : array_like
        Horizontal positions where the rock particle velocity should be evaluated
    ys : float or array_like
        Vertical positions where the rock particle velocity should be evaluated
    alpha : float
        The slope of the land surface (m/m)
    beta : float
        The slope of the base of the wedge (m/m)
    L : float
        The length of the wedge (m)
    vc : float
        Horizontal compression velocity of the wedge (m/s)
    vd : float
        Horizontal transport velocity along a basal detachment (m/s)
    vxa : float
        Horizontal accretion velocity (m/s)
    vya : float
        Vertical accretion velocity (m/s)

    Returns
    -------
    vx : array-like
        Horizontal particle velocity
    vy : array-like
        Vertical particle velocity

    """

    epsilon, zeta = geometry_coefficients(alpha, beta)

    vn = vc / L

    vxc = np.ones_like(xs) * vn * xs

    vyc = np.ones_like(xs) * vn * (epsilon * ys + zeta * xs)

    vxt = np.ones_like(xs) * vd + vxa

    vyt = np.ones_like(xs) * beta * vd + vya

    vx = vxc + vxt

    vy = vyc + vyt

    if return_all is True:
        return vx, vy, vxc, vyc, vxt, vyt
    else:
        return vx, vy


def exhumation_rate(x, alpha, beta, L, vc, vd, vxa, vya, return_all=False):
    """Calculate the exhumation rate at the land surface of a steady-state wedge.

    The exhumation rate is the rate at which rocks at the land surface approach the
    surface, which equals the erosion rate of the steady-state land surface. It is
    the time derivative of the depth below the surface of the analytical solution
    at t = 0: E = 2 (beta - alpha) vc x / L + (beta - alpha) vd + vya - alpha vxa.
    The same equation is used by exhumationRate in web/wedgex_model.js.

    Args:
        x: Distance from the tip of the wedge (m).
        alpha: Slope of the land surface (m/m).
        beta: Slope of the base of the wedge (m/m).
        L: Length of the wedge (m).
        vc: Horizontal compression velocity of the wedge.
        vd: Horizontal transport velocity along the basal detachment.
        vxa: Horizontal accretion velocity.
        vya: Vertical accretion velocity.
        return_all: If True, also return the contributions of compression and of
            transport and accretion.

    Returns:
        Exhumation rate in the units of the velocities, positive for exhumation.
        With return_all, a tuple of the total exhumation rate, the contribution of
        compression and the contribution of transport and accretion.
    """
    x = np.asarray(x, dtype=float)
    compression = 2.0 * (beta - alpha) * vc * x / L
    transport = np.full_like(x, (beta - alpha) * vd + vya - alpha * vxa)
    total = compression + transport
    if return_all is True:
        return total, compression, transport
    return total


def numerical_particle_trajectory(t, x0, alpha, beta, L, vc, vd, vxa, vya):
    """
    Numerical particle tracking for rock particle trajectories inside an orogenic wedge

    Parameters
    ----------
    t : array_like
        Time at which to evaluate the particle positions (s). Note that time should be negative to calculate historical
        particle trajectories
    x0 : float or array_like
        Initial horizontal position of the rock particle at t=0. Note that the particle is automatically placed at
        the land surface.
    alpha : float
        The slope of the land surface (m/m)
    beta : float
        The slope of the base of the wedge (m/m)
    L : float
        The length of the wedge (m)
    vc : float
        Horizontal compression velocity of the wedge (m/s)
    vd : float
        Horizontal transport velocity along a basal detachment (m/s)
    vxa : float
        Horizontal accretion velocity (m/s)
    vya : float
        Vertical accretion velocity (m/s)

    Returns
    -------
    x : array-like
        Horizontal positions of the particle over time
    y : array-like
        Vertical positions of the particle over time

    """

    xp = [x0]
    yp = [x0 * alpha]

    vx, vy = velocity_compression_and_transport(
        xp[-1], yp[-1], alpha, beta, L, vc, vd, vxa, vya
    )

    dt = np.diff(t)

    for dti in dt:
        xp.append(xp[-1] + vx * dti)
        yp.append(yp[-1] + vy * dti)

        vx, vy = velocity_compression_and_transport(
            xp[-1], yp[-1], alpha, beta, L, vc, vd, vxa, vya
        )

    x = np.array(xp)
    y = np.array(yp)

    # remove particles below bottom wedge
    b = beta * x
    outside_domain = y < b
    y[outside_domain] = np.nan

    return x, y
