/*
Analytical solution for rock particle trajectories in an orogenic wedge.

JavaScript version of analytical_solution and geometry_coefficients in
wedgex/wedgeqs.py, used by index.html. Keep both versions the same:
tests/test_web_model.py compares them. Any consistent units can be used; the
page uses m and years. Time is negative (back in time from the present), x is
the distance from the tip of the wedge, alpha the slope of the land surface and
beta the (negative) slope of the basal detachment. The velocities vc and vd are
negative (towards the tip), vxa and vya are zero or positive.
*/

function geometryCoefficients(alpha, beta) {
  return { epsilon: -1.0, zeta: 2.0 * beta };
}

function analyticalSolution(t, x0, alpha, beta, L, vc, vd, vxa, vya) {
  const { epsilon, zeta } = geometryCoefficients(alpha, beta);
  const vn = vc / L;
  const vxt = vd + vxa;
  const vyt = beta * vd + vya;
  const x = new Array(t.length);
  const y = new Array(t.length);
  for (let i = 0; i < t.length; i++) {
    const xi = (x0 + vxt / vn) * Math.exp(vn * t[i]) - vxt / vn;
    const yi =
      (alpha * x0 +
        beta * (x0 + vxt / vn) * (Math.exp(vn * (1 - epsilon) * t[i]) - 1) -
        ((vyt - zeta * vxt) / (vn * epsilon)) *
          (Math.exp(-vn * epsilon * t[i]) - 1)) *
      Math.exp(vn * epsilon * t[i]);
    // particles below the base of the wedge or outside the wedge are removed
    const outside = yi <= beta * xi || xi <= 0 || xi >= L;
    x[i] = outside ? NaN : xi;
    y[i] = outside ? NaN : yi;
  }
  return { x, y };
}

function exhumationRate(x, alpha, beta, L, vc, vd, vxa, vya) {
  // rate at which rocks at the land surface approach the surface at present,
  // the time derivative of the analytical solution at t = 0
  return (
    (2 * (beta - alpha) * vc * x) / L + (beta - alpha) * vd + vya - alpha * vxa
  );
}

function temperature(x, y, alpha, surfaceTemperature, lapseRate, gradient) {
  // constant geothermal gradient below the land surface, as the option
  // fixed_gradient of wedgex, with a surface temperature that decreases with
  // the elevation of the land surface
  const depth = alpha * x - y;
  return surfaceTemperature + lapseRate * alpha * x + gradient * depth;
}

const wedgexModel = {
  geometryCoefficients,
  analyticalSolution,
  exhumationRate,
  temperature,
};

if (typeof module !== "undefined") {
  module.exports = wedgexModel;
} else {
  window.wedgex = wedgexModel;
}
