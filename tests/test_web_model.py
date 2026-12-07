"""Test that the JavaScript model of the web page matches wedgex/wedgeqs.py.

The test runs web/wedgex_model.js with Node.js and is skipped when Node.js is not
installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from wedgex import wedgeqs

MODEL_FILE = Path(__file__).resolve().parents[1] / "web" / "wedgex_model.js"

# geometry (L, alpha, beta) and velocities (vc, vd, vxa, vya) in m and m/yr: the
# parameter sets 1 and 2 of the manuscript and a Kuru Chu setting
CASES = {
    "parameter_set_1": (200e3, 0.05, -0.15, -2e-3, -2e-3, 0.0, 0.0),
    "parameter_set_2": (200e3, 0.05, -0.15, -2e-3, 0.0, 1e-3, 1e-4),
    "kuru_chu": (200e3, 0.034, -0.17, -2.9e-3, -3.2e-3, 7e-6, 1.25e-5),
}

NODE_SCRIPT = """
const model = require(process.argv[1]);
const input = JSON.parse(require("fs").readFileSync(0, "utf8"));
const [L, alpha, beta, vc, vd, vxa, vya] = input.parameters;
const paths = input.x0s.map((x0) =>
  model.analyticalSolution(input.t, x0, alpha, beta, L, vc, vd, vxa, vya));
const rates = input.x0s.map((x0) =>
  model.exhumationRate(x0, alpha, beta, L, vc, vd, vxa, vya));
process.stdout.write(JSON.stringify({ paths, rates }));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
@pytest.mark.parametrize("parameters", CASES.values(), ids=CASES.keys())
def test_web_model_matches_python(parameters: tuple) -> None:
    """Compare particle paths and exhumation rates of both versions of the model."""
    L, alpha, beta, vc, vd, vxa, vya = parameters
    x0s = np.arange(5e3, L, 10e3)
    t = np.linspace(0, -3e7, 301)

    request = json.dumps(
        {"parameters": parameters, "x0s": x0s.tolist(), "t": t.tolist()}
    )
    completed = subprocess.run(
        ["node", "-e", NODE_SCRIPT, str(MODEL_FILE)],
        input=request,
        capture_output=True,
        text=True,
        check=True,
    )
    # JSON has no NaN, so particles outside the wedge arrive as null
    result = json.loads(completed.stdout)

    for x0, path in zip(x0s, result["paths"], strict=True):
        x, y = wedgeqs.analytical_solution(t, x0, alpha, beta, L, vc, vd, vxa, vya)
        x_web = np.array(path["x"], dtype=float)
        y_web = np.array(path["y"], dtype=float)
        np.testing.assert_allclose(x_web, x, rtol=1e-12, atol=1e-6)
        np.testing.assert_allclose(y_web, y, rtol=1e-12, atol=1e-6)

    # exhumation rate at the surface against a finite difference of the solution
    dt = -1.0
    for x0, rate in zip(x0s, result["rates"], strict=True):
        x, y = wedgeqs.analytical_solution(
            np.array([0.0, dt]), x0, alpha, beta, L, vc, vd, vxa, vya
        )
        depth = alpha * x - y
        assert rate == pytest.approx((depth[1] - depth[0]) / -dt, rel=1e-5)
        python_rate = wedgeqs.exhumation_rate(x0, alpha, beta, L, vc, vd, vxa, vya)
        assert rate == pytest.approx(float(python_rate), rel=1e-12)
