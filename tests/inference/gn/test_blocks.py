r"""
The kernel's Lie blocks, process noise and bias block against the Python's, on both sides of every switch, and its Lie
blocks against CasADi's: the Jacobians against its derivatives of its Exp and Log, as tests/lie/ holds the Python's; and
how far the series of B and Q^L stop from the exponential, the truncation of their cuts, recorded against e^(A^L dt)
summed in extended precision, as scipy's exponential holds a rounding above the first cut's truncation.
"""

from __future__ import annotations

import casadi as ca
import numpy as np
import pytest
from scipy.linalg import expm

from comparisons import larger
from legged_estimation.inference.gn import kernel_module
from legged_estimation.lie import sek3, so3
from legged_estimation.lie.symbolic import sek3 as csek3
from legged_estimation.lie.symbolic import so3 as cso3
from legged_estimation.models.hartley import process as hp
from legged_estimation.models.sensors import ImuNoise
from bounds import assert_cmp

pytestmark = pytest.mark.gn

# so3's 1e-4 and 1e-3 (the prototype's), th^2 = 1e-2, Gamma's 0.1, C's 2 rad
ANGLES = (1e-9, 0.99e-4, 1.01e-4, 0.99e-3, 1.01e-3, 0.0999, 0.1001, 0.3, 1.0, 1.999, 2.001, 2.9)
# B's cuts in the kernel and the plan's
RATES = (0.0049, 0.0051, 0.0199, 0.0201, 0.0499, 0.0501, 0.0999, 0.1001, 0.5, 0.999, 1.001, 2.0)
IMU = ImuNoise(np.array([1.1e-3, 2.0e-3, 1.5e-3]), 3.0e-5, 1.0e-4, 2.0e-6)
DENSITIES = (tuple(IMU.sigma2_a.tolist()), IMU.sigma2_w, IMU.sigma2_bw, IMU.sigma2_ba)


def _direction(rng) -> np.ndarray:
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


@pytest.fixture(scope="module")
def debug():
    return kernel_module().debug


@pytest.mark.parametrize("angle", ANGLES)
def test_the_rotation_maps_are_the_pythons(debug, angle, rng):
    worst = {name: 0.0 for name in ("exp", "log", "jr", "jl_inv")}
    for _ in range(50):
        phi = angle * _direction(rng)
        R = so3.exp(phi)
        ours = debug.so3_exp(phi)
        # its skew part relative to the angle: a small rotation's whole information, under the identity's rounding
        worst["exp"] = larger(worst["exp"], np.max(np.abs(ours - R)))
        worst["exp"] = larger(worst["exp"], np.max(np.abs((ours - ours.T) - (R - R.T))) / angle)
        ok, log = debug.so3_log(R)
        assert ok
        worst["log"] = larger(worst["log"], np.max(np.abs(log - so3.log(R))) / angle)
        worst["jr"] = larger(worst["jr"], np.max(np.abs(debug.so3_jr(phi) - so3.jr(phi))))
        worst["jl_inv"] = larger(worst["jl_inv"], np.max(np.abs(debug.so3_jl_inv(phi) - so3.jl_inv(phi))))
    for name, value in worst.items():
        assert_cmp(f"gn.blocks.{name}.{angle:g}", value, 1e-12, note="largest entry, relative to the angle for Log")


def test_log_says_no_within_its_margin_of_pi(debug, rng):
    axis = _direction(rng)
    for angle, expected in ((np.pi - 2e-6, True), (np.pi - 0.5e-6, False)):
        ok, _ = debug.so3_log(so3.exp(angle * axis))
        assert ok is expected
    assert debug.so3_log(np.full((3, 3), np.nan))[0] is False


@pytest.mark.parametrize("angle", (1e-6, 0.0499, 0.0501, 0.0999, 0.1001, 0.5, 2.0))
@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_the_gammas_are_the_pythons(debug, angle, n, rng):
    worst = 0.0
    for _ in range(30):
        dt = rng.uniform(1e-3, 0.05)
        w = angle / dt * _direction(rng)
        reference = so3.gamma(n, w, dt)
        worst = larger(worst, np.max(np.abs(debug.so3_gamma(n, w, dt) - reference)) / np.max(np.abs(reference)))
    # the closed forms lose about 1e-16 / th^n (lie/so3.py), and each side computes its own
    assert_cmp(f"gn.blocks.gamma{n}.{angle:g}", worst, 1e-12, note="relative to the block")


@pytest.mark.parametrize("angle", ANGLES)
def test_c_and_k_are_the_pythons(debug, angle, rng):
    worst_c, worst_k = 0.0, 0.0
    for _ in range(50):
        phi, rho = angle * _direction(rng), rng.normal(size=3)
        C = sek3.c_block(phi, rho)
        Ji = so3.jl_inv(phi)
        K = -Ji @ C @ Ji
        worst_c = larger(worst_c, np.max(np.abs(debug.c_block(phi, rho) - C)) / np.max(np.abs(C)))
        worst_k = larger(worst_k, np.max(np.abs(debug.k_block(phi, rho) - K)) / np.max(np.abs(K)))
    assert_cmp(f"gn.blocks.c.{angle:g}", worst_c, 1e-12, note="relative to the block")
    assert_cmp(f"gn.blocks.k.{angle:g}", worst_k, 1e-12, note="relative to the block")


@pytest.fixture(scope="module")
def casadi() -> dict:
    """
    CasADi's derivatives at a zero increment: Jr and Jl^-1 of SO(3), and SE(3)'s Jl and Jl^-1 (one column of
    SE_{2+m}(3)), whose blocks on the attitude are C and K; its Exp, Log and Gamma_0 to Gamma_2.
    """
    phi, eps = ca.SX.sym("phi", 3), ca.SX.sym("eps", 3)
    xi, eta = ca.SX.sym("xi", 6), ca.SX.sym("eta", 6)
    E = csek3.exp(xi)
    derivatives = {
        "jr": (phi, eps, cso3.log(ca.mtimes(cso3.exp(phi).T, cso3.exp(phi + eps)))),
        "jl_inv": (phi, eps, cso3.log(ca.mtimes(cso3.exp(eps), cso3.exp(phi)))),
        "c": (xi, eta, csek3.log(*csek3.compose(*csek3.exp(xi + eta), *csek3.inverse(*E)))),
        "k": (xi, eta, csek3.log(*csek3.compose(*csek3.exp(eta), *E))),
    }
    out = {name: ca.Function(name, [x, d], [ca.jacobian(v, d)]) for name, (x, d, v) in derivatives.items()}
    R, w, dt = ca.SX.sym("R", 3, 3), ca.SX.sym("w", 3), ca.SX.sym("dt")
    out["exp"], out["log"] = ca.Function("exp", [phi], [cso3.exp(phi)]), ca.Function("log", [R], [cso3.log(R)])
    out.update({f"gamma{n}": ca.Function(f"gamma{n}", [w, dt], [cso3.gamma(n, w, dt)]) for n in range(3)})
    return out


@pytest.mark.parametrize("angle", ANGLES)
def test_the_lie_blocks_are_casadis(debug, casadi, angle, rng):
    """
    The plan's M6, Tests: each block against CasADi on both sides of every switch, Jr, Jl^-1, C and K against its
    derivatives, Exp and Log against its own. The skew parts of Jr, Jl^-1 and Exp are read also relative to the angle:
    near the identity they hold a small angle's correction terms, which the largest entry, the identity's 1, would hide.
    """
    worst = dict.fromkeys(("jr", "jl_inv", "c", "k", "exp", "log"), 0.0)
    for _ in range(50):
        phi, rho = angle * _direction(rng), rng.normal(size=3)
        for name in ("jr", "jl_inv"):
            reference = np.array(casadi[name](phi, np.zeros(3)))
            ours = getattr(debug, f"so3_{name}")(phi)
            worst[name] = larger(worst[name], np.max(np.abs(ours - reference)) / np.max(np.abs(reference)))
            worst[name] = larger(worst[name], np.max(np.abs((ours - ours.T) - (reference - reference.T))) / angle)
        for name in ("c", "k"):
            reference = np.array(casadi[name](np.concatenate([phi, rho]), np.zeros(6)))[3:, :3]
            error = np.max(np.abs(getattr(debug, f"{name}_block")(phi, rho) - reference)) / np.max(np.abs(reference))
            worst[name] = larger(worst[name], error)
        R = np.array(casadi["exp"](phi))
        ours = debug.so3_exp(phi)
        worst["exp"] = larger(worst["exp"], np.max(np.abs(ours - R)))
        worst["exp"] = larger(worst["exp"], np.max(np.abs((ours - ours.T) - (R - R.T))) / angle)
        ok, log = debug.so3_log(R)
        assert ok
        worst["log"] = larger(worst["log"], np.max(np.abs(log - np.array(casadi["log"](R)).ravel())) / angle)
    for name, value in worst.items():
        assert_cmp(f"gn.blocks.casadi.{name}.{angle:g}", value, 1e-12,
                   note="relative to the block, and the skew parts of Jr, Jl^-1 and Exp relative to the angle; Exp's "
                        "largest entry, Log's relative to the angle")


@pytest.mark.parametrize("angle", (1e-6, 0.0499, 0.0501, 0.0999, 0.1001, 0.5, 2.0))
@pytest.mark.parametrize("n", [0, 1, 2])
def test_the_gammas_are_casadis(debug, casadi, angle, n, rng):
    """
    Gamma_0 to Gamma_2 against CasADi's; it has no Gamma_3 (lie/symbolic/so3.py), which the Python's holds.
    """
    worst = 0.0
    for _ in range(30):
        dt = rng.uniform(1e-3, 0.05)
        w = angle / dt * _direction(rng)
        reference = np.array(casadi[f"gamma{n}"](w, dt))
        worst = larger(worst, np.max(np.abs(debug.so3_gamma(n, w, dt) - reference)) / np.max(np.abs(reference)))
    assert_cmp(f"gn.blocks.casadi.gamma{n}.{angle:g}", worst, 1e-12, note="relative to the block")


@pytest.mark.parametrize("th2", (0.99e-2, 1.01e-2, 3.99, 4.01))
def test_the_coefficients_of_c_are_the_pythons(debug, th2):
    expected = sek3.c_coefficients(float(np.sqrt(th2)))
    assert np.max(np.abs(np.array(debug.c_coefficients(th2)) - expected) / np.abs(expected)) < 1e-13


@pytest.mark.parametrize("dt", (1e-5, 5e-3, 5e-2, 0.25))
def test_q_is_the_van_loan_of_the_python(debug, dt, rng):
    blockwise, scaled, terms = 0.0, 0.0, set()
    for _ in range(100):
        w, a = 2.0 * rng.normal(size=3), 10.0 * rng.normal(size=3)
        _, reference = hp.base_transition(w, a, dt, IMU)
        Q, used = debug.process_noise(w, a, dt, *DENSITIES)
        terms.add(used)
        s = np.sqrt(np.diag(reference))
        scaled = larger(scaled, np.max(np.abs(Q - reference) / np.outer(s, s)))
        for r in range(5):
            for c in range(5):
                block = reference[3 * r : 3 * r + 3, 3 * c : 3 * c + 3]
                if np.any(block):
                    error = np.max(np.abs(Q[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] - block)) / np.max(np.abs(block))
                    blockwise = larger(blockwise, error)
    assert_cmp(f"gn.q.blockwise.{dt:g}", blockwise, 1e-13, note=f"relative to each block; series terms {sorted(terms)}")
    assert_cmp(f"gn.q.correlation.{dt:g}", scaled, 1e-14, note="at the correlation scale")


def test_q_past_the_series_is_the_exponential_and_both_branches_are_taken(debug, rng):
    w, a = 2.0 * rng.normal(size=3), 10.0 * rng.normal(size=3)
    assert debug.process_noise(w, a, 5e-3, *DENSITIES)[1] > 0
    fast = 10.0 / np.linalg.norm(w) * w
    Q, terms = debug.process_noise(fast, a, 0.25, *DENSITIES)
    assert terms == 0
    assert np.array_equal(Q, debug.process_noise_exponential(fast, a, 0.25, *DENSITIES))
    _, reference = hp.base_transition(fast, a, 0.25, IMU)
    s = np.sqrt(np.diag(reference))
    assert np.max(np.abs(Q - reference) / np.outer(s, s)) < 1e-13


def test_the_terms_of_qs_series_follow_the_rate():
    """
    Its coordinates balance the blocks: at a rate each block's own rounding stops it, whatever the interval; six to
    eight terms at rest, 26 just below |w| dt = 1.
    """
    debug = kernel_module().debug
    axis, a = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 9.81])
    expected = {1e-5: [6, 10, 15, 21, 26], 5e-3: [8, 10, 15, 21, 26], 5e-2: [8, 11, 14, 21, 26],
                0.25: [8, 12, 15, 20, 26]}
    for dt, terms in expected.items():
        assert [debug.process_noise(r / dt * axis, a, dt, *DENSITIES)[1] for r in (0.0, 0.01, 0.1, 0.5, 0.99)] == terms


def test_a_large_specific_force_stays_on_the_series(debug):
    """
    [a]x only feeds R into v and v into p: its powers end after two levels, so it does not bound the series as |w| dt
    does. Against the exponential, whose accuracy is the lesser here.
    """
    w, a = np.zeros(3), np.array([0.0, 500.0, 0.0])
    Q, terms = debug.process_noise(w, a, 0.25, *DENSITIES)
    assert 0 < terms <= 40
    reference = debug.process_noise_exponential(w, a, 0.25, *DENSITIES)
    s = np.sqrt(np.diag(reference))
    assert np.max(np.abs(Q - reference) / np.outer(s, s)) < 1e-12


def test_a_series_that_does_not_settle_gives_way_to_the_exponential(debug):
    """
    Its cap: a specific force no log holds, where the stop rule's scale asks for more terms than it allows.
    """
    w, a = np.array([2.0, 0.0, 0.0]), np.array([0.0, 1e18, 0.0])
    Q, terms = debug.process_noise(w, a, 0.25, *DENSITIES)
    assert terms == 0
    assert np.array_equal(Q, debug.process_noise_exponential(w, a, 0.25, *DENSITIES))


# scipy's exponential reads its own rounding, about 5e-13, around the first cut; the plan's 1e-12 applies there and on
# the exponential's branch, and each other rate is held near what it reads, so that a shorter series shows
BIAS_BOUNDS = {0.0049: 1e-12, 0.0051: 1e-12, 0.0199: 1e-13, 0.0201: 1e-13, 0.0499: 1e-13, 0.0501: 1e-14, 0.0999: 1e-14,
               0.1001: 1e-13, 0.5: 1e-14, 0.999: 1e-14, 1.001: 1e-12, 2.0: 1e-12}
TRUNCATION_BOUND = 1e-13


@pytest.mark.parametrize("rate", RATES)
def test_the_bias_block_is_the_exponentials(debug, rate, rng):
    worst = 0.0
    for _ in range(50):
        dt = rng.uniform(1e-3, 0.05)
        w, a = rate / dt * _direction(rng), 10.0 * rng.normal(size=3)
        reference = expm(hp.base_A(w, a) * dt)[0:9, 9:15]
        B = debug.bias_block(w, a, dt)
        for r in range(3):
            for c in range(2):
                block = reference[3 * r : 3 * r + 3, 3 * c : 3 * c + 3]
                if np.any(block):
                    error = np.max(np.abs(B[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] - block)) / np.max(np.abs(block))
                    worst = larger(worst, error)
    assert_cmp(f"gn.bias.{rate:g}", worst, BIAS_BOUNDS[rate],
               note="relative to each block: the formula against scipy's exponential, with its rounding")


def _long_exponential(A: np.ndarray) -> np.ndarray:
    """
    Returns e^A by its power series in extended precision, independent of Psi's double sum (tests/lie_reference.py).
    """
    X = np.asarray(A, dtype=np.longdouble)
    term = np.eye(len(X), dtype=np.longdouble)
    total = term.copy()
    for n in range(1, 60):
        term = term @ X / n
        total = total + term
    return total


@pytest.mark.parametrize("rate", [0.0049, 0.0199, 0.0499, 0.0999, 0.999])
def test_the_truncation_of_bs_series_at_each_cut_is_recorded(debug, rate, rng):
    """
    Just below each cut, with w across a, where the truncated terms are largest (docs/solvers.md, The custom kernel).
    """
    worst = 0.0
    for _ in range(40):
        dt = rng.uniform(1e-3, 0.05)
        w = rate / dt * _direction(rng)
        along = rng.normal(size=3)
        a = 10.0 * np.cross(w, along) / np.linalg.norm(np.cross(w, along))
        reference = _long_exponential(hp.base_A(w, a) * dt)[0:9, 9:15]
        B = debug.bias_block(w, a, dt)
        for r in range(3):
            for c in range(2):
                block = reference[3 * r : 3 * r + 3, 3 * c : 3 * c + 3]
                if np.any(block):
                    error = np.max(np.abs(B[3 * r : 3 * r + 3, 3 * c : 3 * c + 3] - block)) / np.max(np.abs(block))
                    worst = larger(worst, float(error))
    assert_cmp(f"gn.bias.truncation.{rate:g}", worst, TRUNCATION_BOUND,
               note="relative to each block, against e^(A^L dt) in extended precision: at each cut's top, the plan's "
                    "record of the truncation")
