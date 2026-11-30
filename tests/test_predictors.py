"""Tests for the reference and stochastic predictors in
globpc.prediction."""

import json
from pathlib import Path

import control
import numpy as np
import pytest

from globpc import (
    future_sequence,
    pred_mats,
    ref_pred_mats,
    stoch_pred_mats,
    stoch_pred_update_mats,
)

DATA_DIR = Path(__file__).parent / "data"


def random_model(rng, n, ny, nu, rho=0.9):
    A = rng.normal(size=(n, n))
    A = rho * A / np.max(np.abs(np.linalg.eigvals(A)))
    B = rng.normal(size=(n, nu))
    C = rng.normal(size=(ny, n))
    D = rng.normal(size=(ny, nu))
    return A, B, C, D


def simulate(A, B, C, D, x0, U):
    """Simulate x(k+1) = A x(k) + B u(k), y(k) = C x(k) + D u(k) for
    the inputs U (one row per time step). Returns Y and X."""
    x = np.asarray(x0, dtype=float)
    Y, X = [], []
    for u in U:
        X.append(x)
        Y.append(C @ x + D @ u)
        x = A @ x + B @ u
    return np.array(Y), np.array(X)


# --- future_sequence -----------------------------------------------------


def test_future_sequence_held_constant():
    np.testing.assert_array_equal(future_sequence(2.0, 3), [2, 2, 2, 2])
    np.testing.assert_array_equal(
        future_sequence([1.0, 2.0], 2), [1, 2, 1, 2, 1, 2]
    )


def test_future_sequence_with_future_values():
    # Fewer future values than the horizon: hold the last one
    np.testing.assert_array_equal(
        future_sequence(0.0, 4, v_future=[1.0, 2.0]), [0, 1, 2, 2, 2]
    )
    # More future values than the horizon: ignore the extra ones
    np.testing.assert_array_equal(
        future_sequence(0.0, 2, v_future=[1.0, 2.0, 3.0]), [0, 1, 2]
    )
    # Vector signal
    np.testing.assert_array_equal(
        future_sequence([0.0, 10.0], 2, v_future=[[1.0, 11.0]]),
        [0, 10, 1, 11, 1, 11],
    )


# --- ref_pred_mats -------------------------------------------------------


@pytest.mark.parametrize("n, ny, nw, Hp", [(1, 1, 1, 5), (3, 2, 2, 6)])
def test_ref_pred_mats_simulation(n, ny, nw, Hp):
    """Predictions with lookahead agree with a simulation of the
    reference model driven by a known future input sequence."""
    rng = np.random.default_rng(n + Hp)
    A, B, C, D = random_model(rng, n, ny, nw)
    x0 = rng.normal(size=n)
    W = rng.normal(size=(Hp + 1, nw))
    R, _ = simulate(A, B, C, D, x0, W)

    M, N = ref_pred_mats(A, B, C, D, Hp)
    assert N.shape == (Hp * ny, (Hp + 1) * nw)
    R_pred = M @ x0 + N @ future_sequence(W[0], Hp, W[1:])
    np.testing.assert_allclose(R_pred.reshape(Hp, ny), R[1:], atol=1e-12)


def test_ref_pred_mats_no_lookahead():
    """Without lookahead, N W(k) with W(k) = w(k) equals the lookahead
    prediction with w held constant."""
    rng = np.random.default_rng(1)
    A, B, C, D = random_model(rng, 3, 2, 2)
    Hp = 5
    x0 = rng.normal(size=3)
    w = rng.normal(size=2)
    M1, N1 = ref_pred_mats(A, B, C, D, Hp)
    M2, N2 = ref_pred_mats(A, B, C, D, Hp, lookahead=False)
    assert N2.shape == (Hp * 2, 2)
    np.testing.assert_allclose(M1, M2)
    np.testing.assert_allclose(
        N1 @ future_sequence(w, Hp), N2 @ w, atol=1e-12
    )


def test_ref_pred_mats_first_order():
    """First-order reference model r(k+1) = a r(k) + (1 - a) w(k), a
    step in w from a steady state at r = 0."""
    a = 0.8
    Hp = 4
    M, N = ref_pred_mats(a, 1 - a, 1.0, 0.0, Hp, lookahead=False)
    R = M @ [0.0] + N @ [1.0]
    np.testing.assert_allclose(R, 1 - a ** np.arange(1, Hp + 1))


# --- stoch_pred_mats -----------------------------------------------------


def load_octave_cases():
    """Test cases generated with the course function calcgh.m in Octave,
    by tests/octave/gen_stoch_pred_cases.m."""
    with open(DATA_DIR / "stoch_pred_octave.json") as f:
        cases = json.load(f)
    out = []
    for c in cases:
        A = np.array(c["A"], dtype=float)
        n = int(round(np.sqrt(A.size)))
        A = A.reshape(n, n)
        C = np.array(c["C"], dtype=float).reshape(-1, n)
        ny = C.shape[0]
        B = np.array(c["B"], dtype=float).reshape(n, ny)
        D = np.array(c["D"], dtype=float).reshape(ny, ny)
        Hp = c["Hp"]
        K = np.array(c["K"], dtype=float).reshape(Hp * ny, n)
        L = np.array(c["L"], dtype=float).reshape(Hp * ny, ny)
        A_s = np.array(c["A_s"], dtype=float).reshape(n, n)
        B_s = np.array(c["B_s"], dtype=float).reshape(n, ny)
        out.append(
            pytest.param(A, B, C, D, Hp, K, L, A_s, B_s, id=c["name"])
        )
    return out


@pytest.mark.parametrize(
    "A, B, C, D, Hp, K_ref, L_ref, A_s_ref, B_s_ref", load_octave_cases()
)
def test_stoch_pred_mats_octave(
    A, B, C, D, Hp, K_ref, L_ref, A_s_ref, B_s_ref
):
    """Compare with calcgh.m and the state update in stopred.m from the
    course code."""
    K, L = stoch_pred_mats(A, B, C, D, Hp)
    np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(L, L_ref, rtol=1e-10, atol=1e-12)
    A_s, B_s = stoch_pred_update_mats(A, B, C, D)
    np.testing.assert_allclose(A_s, A_s_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(B_s, B_s_ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("n, ny, Hp", [(1, 1, 5), (3, 2, 6)])
def test_stoch_pred_mats_simulation(n, ny, Hp):
    """The predictions equal a simulation in which the noise xi(k) is
    deduced from r(k) and the future noise is zero."""
    rng = np.random.default_rng(10 * n + Hp)
    A, B, C, _ = random_model(rng, n, ny, ny)
    D = rng.normal(size=(ny, ny)) + 2 * np.eye(ny)
    x = rng.normal(size=n)
    r = rng.normal(size=ny)

    xi = np.linalg.solve(D, r - C @ x)
    Xi = np.vstack([xi, np.zeros((Hp, ny))])
    R, _ = simulate(A, B, C, D, x, Xi)
    np.testing.assert_allclose(R[0], r)

    K, L = stoch_pred_mats(A, B, C, D, Hp)
    R_pred = K @ x + L @ r
    np.testing.assert_allclose(R_pred.reshape(Hp, ny), R[1:], atol=1e-12)

    # State update of the predictor
    A_s, B_s = stoch_pred_update_mats(A, B, C, D)
    np.testing.assert_allclose(A_s @ x + B_s @ r, A @ x + B @ xi)


def test_stoch_pred_dmc():
    """DMC's disturbance model G_R = 1/(1 - q^-1) with G_RR = 1, i.e.
    -G_RR G_R with A = B = 1, C = D = -1: the prediction is flat at the
    current value (K = 0, L = 1)."""
    Hp = 5
    K, L = stoch_pred_mats(1.0, 1.0, -1.0, -1.0, Hp)
    np.testing.assert_allclose(K, np.zeros((Hp, 1)))
    np.testing.assert_allclose(L, np.ones((Hp, 1)))


def test_stoch_pred_exponential_filter():
    """G_R = (1 - c q^-1)/(1 - q^-1): the state update is an exponential
    filter of r_R with gain 1 - c, and the prediction is flat."""
    c = 0.7
    # (q - c)/(q - 1) = (1 - c q^-1)/(1 - q^-1)
    G_R = control.ss(control.tf([1, -c], [1, -1], dt=1))
    G = -1 * G_R  # -G_RR G_R with G_RR = 1
    A_s, B_s = stoch_pred_update_mats(G.A, G.B, G.C, G.D)
    np.testing.assert_allclose(A_s, [[c]])
    K, L = stoch_pred_mats(G.A, G.B, G.C, G.D, 4)
    # Prediction at every step equals C x(k+1) of the filter state
    x, r = np.array([0.3]), np.array([1.0])
    R = K @ x + L @ r
    np.testing.assert_allclose(R, np.full(4, R[0]))


def test_stoch_pred_mats_errors():
    with pytest.raises(ValueError, match="square"):
        stoch_pred_mats(
            np.eye(2), np.ones((2, 2)), np.ones((1, 2)), np.ones((1, 2)), 3
        )


def test_pred_mats_consistency():
    """L equals the first block column of F for the model with input
    matrix B D^-1."""
    rng = np.random.default_rng(3)
    A, B, C, _ = random_model(rng, 3, 2, 2)
    D = np.eye(2) * 2.0
    K, L = stoch_pred_mats(A, B, C, D, 3)
    E, F = pred_mats(A, B / 2.0, C, np.zeros((2, 2)), 3, 3)
    np.testing.assert_allclose(L, F[:, :2])
    np.testing.assert_allclose(K, E - L @ C)
