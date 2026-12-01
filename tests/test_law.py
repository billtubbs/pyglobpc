"""Tests for globpc.law."""

import numpy as np
import pytest

from globpc import delta_mats, pred_mats, unconstrained_gains, weight_matrix


def test_delta_mats():
    P, Q = delta_mats(2, 3)
    U = np.array([1.0, 10.0, 2.0, 20.0, 4.0, 40.0])  # u(k), u(k+1), u(k+2)
    u_prev = np.array([0.5, 5.0])
    np.testing.assert_allclose(
        P @ U - Q @ u_prev, [0.5, 5.0, 1.0, 10.0, 2.0, 20.0]
    )


def test_weight_matrix():
    np.testing.assert_allclose(weight_matrix(2.0, 2, 2), 2 * np.eye(4))
    np.testing.assert_allclose(
        weight_matrix([1.0, 3.0], 2, 2), np.diag([1.0, 3.0, 1.0, 3.0])
    )
    W = np.array([[2.0, 1.0], [1.0, 2.0]])
    np.testing.assert_allclose(
        weight_matrix(W, 2, 2), np.block([[W, 0 * W], [0 * W, W]])
    )
    with pytest.raises(ValueError):
        weight_matrix([1.0, 2.0, 3.0], 2, 2)


def course_solution(x, u_prev, R, E, F, psi, lam):
    """The course's closed-form solution (section 4.5), written
    independently of globpc.law, as in solve_mpc_MIMO.m."""
    nu, ny = len(lam), len(psi)
    Hc = F.shape[1] // nu
    Hp = E.shape[0] // ny
    H = R - E @ x
    P = np.eye(Hc * nu) - np.kron(np.eye(Hc, k=-1), np.eye(nu))
    Q = np.vstack([np.eye(nu), np.zeros(((Hc - 1) * nu, nu))])
    Psi = np.diag(np.tile(psi, Hp))
    Lam = np.diag(np.tile(lam, Hc))
    return np.linalg.solve(
        F.T @ Psi @ F + P.T @ Lam @ P, F.T @ Psi @ H + P.T @ Lam @ Q @ u_prev
    )


@pytest.mark.parametrize(
    "n, ny, nu, Hp, Hc", [(1, 1, 1, 5, 2), (4, 2, 3, 8, 3)]
)
def test_unconstrained_gains(n, ny, nu, Hp, Hc):
    rng = np.random.default_rng(n + Hp)
    A = rng.normal(size=(n, n))
    A = 0.9 * A / np.max(np.abs(np.linalg.eigvals(A)))
    B = rng.normal(size=(n, nu))
    C = rng.normal(size=(ny, n))
    D = np.zeros((ny, nu))
    psi = rng.uniform(0.5, 2, size=ny)
    lam = rng.uniform(0.1, 1, size=nu)
    x = rng.normal(size=n)
    u_prev = rng.normal(size=nu)
    R = rng.normal(size=Hp * ny)

    E, F = pred_mats(A, B, C, D, Hp, Hc)
    P, Q = delta_mats(nu, Hc)
    K_H, K_u = unconstrained_gains(
        F, weight_matrix(psi, ny, Hp), weight_matrix(lam, nu, Hc), P, Q
    )
    U = K_H @ (R - E @ x) + K_u @ u_prev
    np.testing.assert_allclose(
        U, course_solution(x, u_prev, R, E, F, psi, lam), atol=1e-10
    )

    # The gradient of the cost is zero at U
    def J(U):
        e = R - E @ x - F @ U
        du = P @ U - Q @ u_prev
        return e @ (np.tile(psi, Hp) * e) + du @ (np.tile(lam, Hc) * du)

    h = 1e-6
    grad = [
        (J(U + h * ei) - J(U - h * ei)) / (2 * h) for ei in np.eye(U.size)
    ]
    np.testing.assert_allclose(grad, 0, atol=1e-6)


def test_weight_matrix_per_step():
    w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    np.testing.assert_allclose(weight_matrix(w, 2, 3), np.diag(w))
    with pytest.raises(ValueError):
        weight_matrix([1.0, 2.0, 3.0], 2, 3)
