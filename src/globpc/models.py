"""Model input handling.

All models used by GlobPC are discrete-time state-space models. They can
be given either as python-control ``StateSpace`` objects with a sample
time, or as a tuple of arrays ``(A, B, C, D)`` (optionally with the
sample time as a fifth element). Model construction and conversion
(transfer functions, ARX, continuous time, delays) are left to other
packages such as python-control.
"""

from typing import NamedTuple

import control
import numpy as np


class SSArrays(NamedTuple):
    """Arrays of a discrete-time state-space model.

    x(k+1) = A x(k) + B u(k)
      y(k) = C x(k) + D u(k)
    """

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    dt: float | None

    @property
    def n(self):
        """Number of states."""
        return self.A.shape[0]

    @property
    def nu(self):
        """Number of inputs."""
        return self.B.shape[1]

    @property
    def ny(self):
        """Number of outputs."""
        return self.C.shape[0]


def as_ss_arrays(model, dt=None):
    """Return the arrays of a discrete-time state-space model.

    Args:
        model (control.StateSpace or tuple): A discrete-time
            python-control ``StateSpace`` object, or a tuple
            ``(A, B, C, D)`` or ``(A, B, C, D, dt)``.
        dt (float, optional): Sample time, if not given with the model.
            If given with the model as well, the two must agree.

    Returns:
        SSArrays: The arrays A, B, C, D as 2-D float arrays, and the
        sample time (None if unspecified).

    Raises:
        ValueError: If the model is continuous-time, the dimensions are
            inconsistent, or the sample times disagree.
    """
    if isinstance(model, control.StateSpace):
        if model.dt == 0:
            raise ValueError(
                "model is continuous-time; convert it to discrete time "
                "first, e.g. with control.c2d"
            )
        A, B, C, D = model.A, model.B, model.C, model.D
        # python-control uses dt=True for an unspecified sample time
        model_dt = None if model.dt is True else float(model.dt)
    else:
        if len(model) == 4:
            A, B, C, D = model
            model_dt = None
        elif len(model) == 5:
            A, B, C, D, model_dt = model
        else:
            raise ValueError(
                "model must be a control.StateSpace object or a tuple "
                "(A, B, C, D) or (A, B, C, D, dt)"
            )

    A, B, C, D = (
        np.atleast_2d(np.asarray(M, dtype=float)) for M in (A, B, C, D)
    )
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError(f"A must be square, got shape {A.shape}")
    if B.shape[0] != n:
        raise ValueError(f"B must have {n} rows, got shape {B.shape}")
    if C.shape[1] != n:
        raise ValueError(f"C must have {n} columns, got shape {C.shape}")
    if D.shape != (C.shape[0], B.shape[1]):
        raise ValueError(
            f"D must have shape {(C.shape[0], B.shape[1])}, got {D.shape}"
        )

    if dt is not None and model_dt is not None and dt != model_dt:
        raise ValueError(f"sample times disagree: {dt} and {model_dt}")
    return SSArrays(A, B, C, D, model_dt if dt is None else float(dt))


def is_stable(A, tol=0.0):
    """True if all eigenvalues of A are strictly inside the unit circle.

    Args:
        A (array): State matrix of a discrete-time model.
        tol (float, optional): Margin: eigenvalue magnitudes must be
            below 1 - tol.
    """
    A = np.atleast_2d(A)
    if A.size == 0:
        return True
    return bool(np.all(np.abs(np.linalg.eigvals(A)) < 1.0 - tol))


def static_gain(K, dt=None):
    """State-space model of a static gain y(k) = K u(k), with no states.

    Args:
        K (array): Gain matrix, shape (ny, nu), or a scalar.
        dt (float, optional): Sample time.

    Returns:
        SSArrays: A model with n = 0.
    """
    K = np.atleast_2d(np.asarray(K, dtype=float))
    ny, nu = K.shape
    return SSArrays(
        np.zeros((0, 0)), np.zeros((0, nu)), np.zeros((ny, 0)), K, dt
    )


def integrators(ny, dt=None):
    """The disturbance model 1/(1 - q^-1) on each of ny channels.

    Each output disturbance is a random walk (integrated white noise),
    x(k+1) = x(k) + xi(k), y(k) = x(k) + xi(k). As G_R, this gives
    unfiltered bias correction, as in DMC: the current model error is
    taken as the disturbance estimate (an estimator with gain 1, i.e. no
    measurement noise assumed) and held constant over the horizon.

    Args:
        ny (int): Number of channels.
        dt (float, optional): Sample time.

    Returns:
        SSArrays: A = B = C = D = I, shape (ny, ny).
    """
    eye = np.eye(ny)
    return SSArrays(eye, eye.copy(), eye.copy(), eye.copy(), dt)


def ss_series(G1, G2):
    """Series connection: the output of G1 is the input of G2.

    Args:
        G1, G2 (SSArrays): Models, with G1.ny == G2.nu.

    Returns:
        SSArrays: The model of G2 G1, with states [x1, x2].
    """
    if G1.ny != G2.nu:
        raise ValueError(
            f"G1 has {G1.ny} outputs but G2 has {G2.nu} inputs"
        )
    n1, n2 = G1.n, G2.n
    A = np.block(
        [
            [G1.A, np.zeros((n1, n2))],
            [G2.B @ G1.C, G2.A],
        ]
    )
    B = np.vstack([G1.B, G2.B @ G1.D])
    C = np.hstack([G2.D @ G1.C, G2.C])
    D = G2.D @ G1.D
    return SSArrays(A, B, C, D, G1.dt if G1.dt is not None else G2.dt)


def ss_scale(G, k):
    """Multiply the output of a model by a scalar or matrix k."""
    k = np.asarray(k, dtype=float)
    if k.ndim == 0:
        return SSArrays(G.A, G.B, k * G.C, k * G.D, G.dt)
    return SSArrays(G.A, G.B, k @ G.C, k @ G.D, G.dt)
