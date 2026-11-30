"""Prediction matrices.

Notation follows Desbiens et al. (2016), section 4.3. The deterministic
predictions of a model output over the prediction horizon are

    Y(k+Hp) = E x(k) + F U(k)                         (section 4.3.2)

where

    Y(k+Hp) = [y(k+1)' y(k+2)' ... y(k+Hp)']'
       U(k) = [u(k)' u(k+1)' ... u(k+Hc-1)']'

and the inputs are held constant after the end of the control horizon,
u(k+i) = u(k+Hc-1) for i >= Hc. The same equations give the predictions
of the reference trajectories r_T and r_F (sections 4.3.3 and 4.3.4):

    R_T(k+Hp) = M_T x_RT(k) + N_T W_T(k)
    R_F(k+Hp) = M_F x_RF(k) + N_F D(k)

where W_T(k) and D(k) stack the setpoints w_T(k), ..., w_T(k+Hp) and the
measured disturbances d(k), ..., d(k+Hp). The stochastic predictions of
r_R (section 4.3.5) are

    R_R(k+Hp) = K_R x_RR(k) + L_R r_R(k)

All functions here are pure functions of NumPy arrays. Stacked vectors
are 1-D and time-major.
"""

import numpy as np


def pred_mats(A, B, C, D, Hp, Hc):
    """Prediction matrices E and F of a discrete-time state-space model.

    Translation of Bill Tubbs's MATLAB function ``pred_mats.m``.
    Y(k+Hp) = E x(k) + F U(k), where Y(k+Hp) stacks the outputs
    y(k+1), ..., y(k+Hp) and U(k) stacks the inputs u(k), ...,
    u(k+Hc-1), which are held constant after the control horizon.

    Because of the direct feedthrough D, y(k+j) depends on u(k+j), so
    y(k+Hp) depends on u(k+Hp). With Hc = Hp + 1 every input up to
    u(k+Hp) is a free move.

    Example, for Hp = 3 and Hc = 2:

        E = [C A;  C A^2;  C A^3]
        F = [C B      D;
             C A B    C B + D;
             C A^2 B  C A B + C B + D]

    Args:
        A, B, C, D (array): State-space matrices, with shapes (n, n),
            (n, nu), (ny, n) and (ny, nu).
        Hp (int): Prediction horizon, Hp >= 1.
        Hc (int): Control horizon, 1 <= Hc <= Hp + 1.

    Returns:
        E (np.ndarray): Shape (Hp * ny, n).
        F (np.ndarray): Shape (Hp * ny, Hc * nu).
    """
    A, B, C, D = (
        np.atleast_2d(np.asarray(M, dtype=float)) for M in (A, B, C, D)
    )
    n, nu, ny = A.shape[0], B.shape[1], C.shape[0]
    if Hp < 1:
        raise ValueError(f"Hp must be at least 1, got {Hp}")
    if not 1 <= Hc <= Hp + 1:
        raise ValueError(f"Hc must be between 1 and Hp + 1, got {Hc}")

    # Markov parameters C A^i B, for i = 0, ..., Hp - 1, and powers of A
    CAi = np.empty((Hp + 1, ny, n))  # C A^i, for i = 0, ..., Hp
    CAi[0] = C
    for i in range(1, Hp + 1):
        CAi[i] = CAi[i - 1] @ A
    E = CAi[1:].reshape(Hp * ny, n)

    # Full matrix for the inputs u(k), ..., u(k+Hp): block (j, m) is the
    # effect of u(k+m) on y(k+j+1)
    F_full = np.zeros((Hp, ny, Hp + 1, nu))
    for j in range(Hp):
        for m in range(j + 1):
            F_full[j, :, m, :] = CAi[j - m] @ B
        F_full[j, :, j + 1, :] = D

    # Inputs after the control horizon are equal to u(k+Hc-1), so add
    # their block columns to block column Hc - 1
    F = F_full[:, :, :Hc, :].copy()
    F[:, :, Hc - 1, :] += F_full[:, :, Hc:, :].sum(axis=2)
    return E, F.reshape(Hp * ny, Hc * nu)


def ref_pred_mats(A, B, C, D, Hp, lookahead=True):
    """Prediction matrices of a reference trajectory.

    For a reference model x(k+1) = A x(k) + B w(k), r(k) = C x(k) +
    D w(k), the predictions are R(k+Hp) = M x(k) + N W(k), where R(k+Hp)
    stacks r(k+1), ..., r(k+Hp) (course sections 4.3.3 and 4.3.4).

    Args:
        A, B, C, D (array): State-space matrices of the reference model
            (G_RT for r_T; G_RF, -1 and G_F in series for r_F).
        Hp (int): Prediction horizon.
        lookahead (bool, optional): If True (default), W(k) stacks the
            inputs w(k), ..., w(k+Hp) (see ``future_sequence``). If
            False, the input is held at w(k) and W(k) = w(k).

    Returns:
        M (np.ndarray): Shape (Hp * ny, n).
        N (np.ndarray): Shape (Hp * ny, (Hp + 1) * nw) with lookahead,
            or (Hp * ny, nw) without.
    """
    return pred_mats(A, B, C, D, Hp, Hp + 1 if lookahead else 1)


def future_sequence(v, Hp, v_future=None):
    """Stack the values of a signal from time k to k+Hp.

    Args:
        v (array): Current value v(k), shape (nv,) or scalar.
        Hp (int): Prediction horizon.
        v_future (array, optional): Known future values v(k+1),
            v(k+2), ..., one row per time step, shape (m, nv). Values
            beyond the last row are held at the last row's value; rows
            beyond k+Hp are ignored. If None, v is held at v(k).

    Returns:
        np.ndarray: [v(k), v(k+1), ..., v(k+Hp)], shape ((Hp + 1) * nv,).
    """
    v = np.atleast_1d(np.asarray(v, dtype=float))
    if v_future is None or len(v_future) == 0:
        rows = np.broadcast_to(v, (Hp + 1, v.size))
    else:
        v_future = np.asarray(v_future, dtype=float).reshape(-1, v.size)
        rows = np.vstack([v, v_future[:Hp]])
        if rows.shape[0] < Hp + 1:
            fill = np.broadcast_to(rows[-1], (Hp + 1 - rows.shape[0], v.size))
            rows = np.vstack([rows, fill])
    return rows.reshape(-1).copy()


def stoch_pred_mats(A, B, C, D, Hp, solve=np.linalg.solve):
    """Stochastic prediction matrices K and L of the regulation reference.

    For the model -G_RR G_R from the white noise xi to r_R,
    x(k+1) = A x(k) + B xi(k), r_R(k) = C x(k) + D xi(k), the noise is
    deduced from the measured r_R(k) as xi(k) = D^-1 (r_R(k) - C x(k))
    and its future values are predicted as zero. The predictions are
    R_R(k+Hp) = K x(k) + L r_R(k), where block i (i = 1, ..., Hp) is

        K_i = C A^i - C A^(i-1) B D^-1 C
        L_i = C A^(i-1) B D^-1

    (course section 4.3.5). D must be square and invertible, i.e. G_R
    and G_RR must be biproper.

    Args:
        A, B, C, D (array): State-space matrices of -G_RR G_R.
        Hp (int): Prediction horizon.
        solve (callable, optional): Linear solver with the signature of
            ``np.linalg.solve``, replaceable for other array libraries.

    Returns:
        K (np.ndarray): Shape (Hp * ny, n).
        L (np.ndarray): Shape (Hp * ny, ny).
    """
    A, B, C, D = (
        np.atleast_2d(np.asarray(M, dtype=float)) for M in (A, B, C, D)
    )
    ny = C.shape[0]
    if D.shape != (ny, ny):
        raise ValueError(f"D must be square, got shape {D.shape}")
    if Hp < 1:
        raise ValueError(f"Hp must be at least 1, got {Hp}")
    # B D^-1, from D' (B D^-1)' = B'
    BDinv = solve(D.T, B.T).T
    E, F = pred_mats(A, BDinv, C, np.zeros((ny, ny)), Hp, Hp)
    # Block column 0 of F (inputs at time k) holds C A^(i-1) B D^-1
    L = F[:, :ny]
    K = E - L @ C
    return K, L


def stoch_pred_update_mats(A, B, C, D, solve=np.linalg.solve):
    """State update of the stochastic predictor of r_R.

    With xi(k) = D^-1 (r_R(k) - C x(k)), the state of -G_RR G_R evolves
    as x(k+1) = A_s x(k) + B_s r_R(k), with A_s = A - B D^-1 C and
    B_s = B D^-1 (course section 4.3.5).

    Args:
        A, B, C, D (array): State-space matrices of -G_RR G_R.
        solve (callable, optional): Linear solver with the signature of
            ``np.linalg.solve``.

    Returns:
        A_s (np.ndarray): Shape (n, n).
        B_s (np.ndarray): Shape (n, ny).
    """
    A, B, C, D = (
        np.atleast_2d(np.asarray(M, dtype=float)) for M in (A, B, C, D)
    )
    B_s = solve(D.T, B.T).T
    return A - B_s @ C, B_s
