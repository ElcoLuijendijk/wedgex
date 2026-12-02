"""
Test the analytical solution for particle trajectories against numerical particle tracking, and test that the velocity field conserves volume.

This automates the validation in section 4 of Luijendijk et al. (Solid Earth Discussions, https://doi.org/10.5194/se-2021-22), which is also shown in model_validation/wedgex_validation.ipynb. The two parameter sets are taken from the table with model parameters in the manuscript. The manuscript reports a maximum difference of 0.12 percent between the analytical and numerical particle depths.
"""

import os
import sys

import numpy as np
import pytest

# add the main wedgex directory to the path, so that the lib directory can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import wedgex.wedgeqs as wedgeqs


# maximum allowed relative difference in particle depth (percent), the value in the manuscript plus a small margin
max_allowed_difference = 0.15

# wedge geometry, length (m) and slopes of the land surface and the base of the wedge (m/m)
L = 200e3
alpha = 0.05
beta = -0.15

# velocities vc, vd, vxa and vya (m/a) for parameter set 1 (compression and transport along a basal detachment)
# and parameter set 2 (compression and basal and frontal accretion)
parameter_sets = {
    'parameter_set_1': (-2e-3, -2e-3, 0.0, 0.0),
    'parameter_set_2': (-2e-3, 0.0, 1e-3, 1e-4),
}


@pytest.mark.parametrize('velocities', parameter_sets.values(), ids=parameter_sets.keys())
def test_analytical_solution_matches_numerical_particle_tracking(velocities):
    vc, vd, vxa, vya = velocities

    # starting points at the land surface every 5 km and timesteps over 300 million years
    x0s = np.arange(0, L + 5e3, 5e3)
    t = np.linspace(0, -3e8, 10001)

    xa, ya = np.array([wedgeqs.analytical_solution(t, x0, alpha, beta, L, vc, vd, vxa, vya)
                       for x0 in x0s]).transpose(1, 0, 2)
    xn, yn = np.array([wedgeqs.numerical_particle_trajectory(t, x0, alpha, beta, L, vc, vd, vxa, vya)
                       for x0 in x0s]).transpose(1, 0, 2)

    # ignore particle positions outside the wedge
    ya[xa > L] = np.nan
    yn[xn > L] = np.nan

    # relative difference in particle depth below the land surface, in percent
    depth_analytical = alpha * xa - ya
    depth_numerical = alpha * xn - yn
    with np.errstate(divide='ignore', invalid='ignore'):
        relative_difference = (depth_analytical - depth_numerical) / depth_analytical * 100.0

    # particles at the surface at t=0 have zero depth, which results in nan values that are excluded here
    valid = np.isfinite(relative_difference)

    # most particles leave the wedge well before 300 million years, but enough points should remain for a comparison
    assert valid.sum() > 10000
    assert np.max(np.abs(relative_difference[valid])) < max_allowed_difference


# wedge geometries (alpha, beta) of the example parameter sets and of the Kuru Chu cross-section in Bhutan
geometries = {
    'example_geometry': (0.05, -0.15),
    'kuru_chu_geometry': (0.034, -0.17),
}


@pytest.mark.parametrize('geometry', geometries.values(), ids=geometries.keys())
def test_velocity_field_conserves_volume(geometry):
    alpha_, beta_ = geometry
    vc, vd, vxa, vya = -3e-3, -3e-3, 1e-3, 1e-4

    # points inside the wedge, between 10 and 190 km from the tip and between 5 and 95 percent of the wedge height
    x = np.linspace(10e3, 190e3, 10)[:, np.newaxis]
    fraction = np.linspace(0.05, 0.95, 10)[np.newaxis, :]
    y = beta_ * x + fraction * (alpha_ - beta_) * x

    # divergence of the velocity field using central differences
    h = 1.0
    vx_right, _ = wedgeqs.velocity_compression_and_transport(x + h, y, alpha_, beta_, L, vc, vd, vxa, vya)
    vx_left, _ = wedgeqs.velocity_compression_and_transport(x - h, y, alpha_, beta_, L, vc, vd, vxa, vya)
    _, vy_up = wedgeqs.velocity_compression_and_transport(x, y + h, alpha_, beta_, L, vc, vd, vxa, vya)
    _, vy_down = wedgeqs.velocity_compression_and_transport(x, y - h, alpha_, beta_, L, vc, vd, vxa, vya)
    divergence = (vx_right - vx_left) / (2 * h) + (vy_up - vy_down) / (2 * h)

    # the divergence should be negligible compared to the horizontal strain rate vc / L
    assert np.max(np.abs(divergence)) < 1e-6 * abs(vc / L)
