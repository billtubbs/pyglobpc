"""Prediction matrices.

Notation follows Desbiens et al. (2016), section 4.3.2: the predicted
outputs over the prediction horizon are

    Y(k+Hp) = E x(k) + F U(k)

where

    Y(k+Hp) = [y(k+1)' y(k+2)' ... y(k+Hp)']'
       U(k) = [u(k)' u(k+1)' ... u(k+Hc-1)']'

and the inputs are held constant after the end of the control horizon,
u(k+i) = u(k+Hc-1) for i >= Hc.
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
