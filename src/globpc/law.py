"""Unconstrained predictive control law.

Notation follows Desbiens et al. (2016), sections 4.4 and 4.5. Each
controller (tracking, feedforward or regulation) minimizes

    J = (R - Y)' Psi (R - Y) + (P U - Q u(k-1))' Lam (P U - Q u(k-1))

where R stacks the predicted reference trajectory, Y = E x(k) + F U the
predicted output of the controller's copy of G_T, and U the control
actions u(k), ..., u(k+Hc-1). P U - Q u(k-1) stacks the control
increments u(k) - u(k-1), ..., u(k+Hc-1) - u(k+Hc-2). With
H = R - E x(k), the minimum is at

    U = (F' Psi F + P' Lam P)^-1 (F' Psi H + P' Lam Q u(k-1))
      = K_H H + K_u u(k-1)

All functions here are pure functions of NumPy arrays.
"""

import numpy as np


def delta_mats(nu, Hc):
    """Matrices P and Q of the control increments.

    P U - Q u(k-1) = [u(k) - u(k-1), u(k+1) - u(k), ...,
    u(k+Hc-1) - u(k+Hc-2)], where U = [u(k), ..., u(k+Hc-1)].

    Args:
        nu (int): Number of inputs.
        Hc (int): Control horizon.

    Returns:
        P (np.ndarray): Shape (Hc * nu, Hc * nu), identity blocks on the
            diagonal and negative identity blocks below it.
        Q (np.ndarray): Shape (Hc * nu, nu), an identity block on top.
    """
    P = np.eye(Hc * nu) - np.eye(Hc * nu, k=-nu)
    Q = np.zeros((Hc * nu, nu))
    Q[:nu] = np.eye(nu)
    return P, Q


def weight_matrix(w, n, H):
    """Block-diagonal weighting matrix over a horizon.

    Args:
        w (array): Weights of the n variables: a scalar (the same weight
            for all), a vector of length n (the diagonal of each block), an
            n x n matrix (each block), or a vector of length H * n (the
            whole diagonal, time-major, i.e. different weights at each
            step of the horizon).
        n (int): Number of variables.
        H (int): Horizon (number of blocks).

    Returns:
        np.ndarray: Shape (H * n, H * n).
    """
    w = np.asarray(w, dtype=float)
    if w.ndim == 0:
        W = w * np.eye(n)
    elif w.ndim == 1:
        if w.shape == (H * n,) and H > 1:
            return np.diag(w)
        if w.shape != (n,):
            raise ValueError(
                f"expected {n} or {H * n} weights, got {w.shape[0]}"
            )
        W = np.diag(w)
    else:
        if w.shape != (n, n):
            raise ValueError(f"expected an {n}x{n} matrix, got {w.shape}")
        W = w
    return np.kron(np.eye(H), W)


def unconstrained_gains(F, Psi, Lam, P, Q, solve=np.linalg.solve):
    """Gains of the unconstrained control law U = K_H H + K_u u(k-1).

    Args:
        F (array): Prediction matrix, shape (Hp * ny, Hc * nu).
        Psi (array): Output weights, shape (Hp * ny, Hp * ny).
        Lam (array): Control increment weights, shape (Hc * nu, Hc * nu).
        P, Q (array): Control increment matrices from ``delta_mats``.
        solve (callable, optional): Linear solver with the signature of
            ``np.linalg.solve``.

    Returns:
        K_H (np.ndarray): Shape (Hc * nu, Hp * ny).
        K_u (np.ndarray): Shape (Hc * nu, nu).
    """
    FtPsi = F.T @ Psi
    PtLam = P.T @ Lam
    G = FtPsi @ F + PtLam @ P
    K_H = solve(G, FtPsi)
    K_u = solve(G, PtLam @ Q)
    return K_H, K_u
