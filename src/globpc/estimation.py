"""State estimators for the regulation controller C_R.

In GlobPC the process model G_T runs open loop on the applied u, and
y_R(k) = y(k) - y_T(k) - y_F(k) is the effect of everything the models
don't explain: the unmeasured disturbances. The regulation controller
needs predictions of y_R over the horizon. The course does this with a
stochastic predictor built from a disturbance model G_R (see
``prediction.stoch_pred_mats``). Here, the same job is done by a state
estimator on a disturbance model with its own states, such as the
process model augmented with integrated disturbances at its inputs
(input disturbances) or outputs (output bias), or G_R itself
(``stochastic_estimator``). Its state estimate gives the predictions

    y_R(k+i|k) = C A^i x(k|k),   i = 1, ..., Hp

and, when the model contains a copy of G_T's states, the correction to
the open-loop plant state estimate, so the plant states are estimated
too: x(k) = x_T(k) + the first n_T states of x(k|k), a full-state
estimator (see ``StepInfo.x_R``).

The two descriptions are interchangeable: a steady-state linear
estimator is equivalent to the disturbance model
G_R = C (qI - A)^-1 A K + I in innovations form (``innovations_model``),
and the stochastic predictor of a biproper G_R is a linear estimator
(``stochastic_estimator``). GlobPC uses the estimator form for both, so
the predictions of y_R are always available, before they are filtered
by the reference model G_RR.
The estimator route is easier to design (disturbance locations and
noise variances instead of a transfer function) and gives the state
estimates for monitoring.

Only steady-state (fixed-gain) linear estimators are implemented, as the
NamedTuple ``LinearEstimator``. Its gain can come from a Kalman filter
(``kalman_filter``) or any other design, e.g. pole placement.
"""

import warnings
from typing import NamedTuple

import numpy as np
from scipy.linalg import solve_discrete_are

from .models import SSArrays, as_ss_arrays


class LinearEstimator(NamedTuple):
    """A steady-state linear state estimator in filter form.

    With x(k|k-1) the prediction of the state at time k from the
    measurements up to k-1:

        x(k|k) = x(k|k-1) + K (y(k) - C x(k|k-1))   (correction)
        x(k+1|k) = A x(k|k)                          (prediction)

    The model has no inputs: in GlobPC the estimator sees only y_R, the
    part of the output that the deterministic models don't explain.

    Attributes:
        A (np.ndarray): State matrix, shape (n, n).
        C (np.ndarray): Output matrix, shape (ny, n).
        K (np.ndarray): Filter gain (filtering form), shape (n, ny).
            The gain of the prediction form is A K.
        dt (float or None): Sample time.
    """

    A: np.ndarray
    C: np.ndarray
    K: np.ndarray
    dt: float | None = None

    @property
    def n(self):
        return self.A.shape[0]

    @property
    def ny(self):
        return self.C.shape[0]


def disturbance_model(G, inputs=None, outputs=None):
    """A model augmented with integrated (random-walk) disturbances.

    The states are x = [x_G, p_in, p_out]: the states of G, one
    disturbance at each of the chosen inputs of G, and one at each of
    the chosen outputs (output bias). Each disturbance is a random walk,
    p(k+1) = p(k) + v(k), driven by its own white noise v.

        x_G(k+1) = A x_G(k) + B_in p_in(k)
        y(k) = C x_G(k) + D_in p_in(k) + E_out p_out(k)

    where B_in and D_in are the columns of B and D for the chosen
    inputs, and E_out selects the chosen outputs.

    Args:
        G (model): Discrete-time model, e.g. the process model G_T, as a
            ``control.StateSpace`` object or (A, B, C, D) arrays.
        inputs (sequence of int, optional): Indices of the inputs of G
            where disturbances enter.
        outputs (sequence of int, optional): Indices of the outputs of
            G where disturbances enter.

    Returns:
        SSArrays: The augmented model. Its input matrix B maps the
        noises v (one per disturbance, inputs first) to the states, and
        D = 0.

    Offset-free control needs at least as many disturbances as measured
    outputs (Muske and Badgwell, 2002): with fewer, a disturbance that
    enters elsewhere than assumed, or a model error, can leave the
    estimated outputs, and so the controlled outputs, with an offset. A
    warning is given in that case. With more disturbances than outputs
    the model is not detectable (see ``kalman_filter``). Which ones to
    choose decides how the estimator explains a change it can't
    otherwise explain, e.g. an input disturbance plus an output bias on
    each output the input disturbance doesn't cover.
    """
    G = as_ss_arrays(G)
    inputs = [] if inputs is None else list(inputs)
    outputs = [] if outputs is None else list(outputs)
    if not inputs and not outputs:
        raise ValueError("give at least one input or output disturbance")
    n, ny = G.n, G.ny
    n_in, n_out = len(inputs), len(outputs)
    nw = n_in + n_out
    if nw < ny:
        warnings.warn(
            f"{nw} disturbance(s) for {ny} outputs: control may not be "
            "offset-free; add disturbances (e.g. output biases) so there "
            "is one per measured output",
            stacklevel=2,
        )
    A = np.zeros((n + nw, n + nw))
    A[:n, :n] = G.A
    A[:n, n : n + n_in] = G.B[:, inputs]
    A[n:, n:] = np.eye(nw)
    B = np.zeros((n + nw, nw))
    B[n:] = np.eye(nw)
    E_out = np.zeros((ny, n_out))
    E_out[outputs, np.arange(n_out)] = 1.0
    C = np.hstack([G.C, G.D[:, inputs], E_out])
    return SSArrays(A, B, C, np.zeros((ny, nw)), G.dt)


def _cov(V, n, name):
    """Covariance matrix from a scalar, a vector of variances or a
    matrix."""
    V = np.asarray(V, dtype=float)
    if V.ndim == 0:
        return V * np.eye(n)
    if V.ndim == 1:
        if V.shape != (n,):
            raise ValueError(f"{name} must have {n} variances")
        return np.diag(V)
    if V.shape != (n, n):
        raise ValueError(f"{name} must be {n}x{n}")
    return V


def kalman_filter(model, Q, R):
    """Steady-state Kalman filter of a model driven by white noise.

    The model is x(k+1) = A x(k) + B v(k), y(k) = C x(k) + e(k), with
    process noise v of covariance Q and measurement noise e of
    covariance R (e.g. from ``disturbance_model``, where B maps one
    noise to each disturbance).

    Args:
        model (model): The model, as SSArrays, a ``control.StateSpace``
            object or (A, B, C, D) arrays. D is ignored.
        Q (array): Process noise covariance: a scalar, a vector of
            variances, or a matrix, size nv.
        R (array): Measurement noise covariance: a scalar, a vector of
            variances, or a matrix, size ny. Must be positive definite.

    Returns:
        LinearEstimator: The filter, with gain K = P C' (C P C' + R)^-1,
        where P is the steady-state covariance of the prediction error
        x(k) - x(k|k-1), the solution of the discrete algebraic Riccati
        equation (DARE).
    """
    G = as_ss_arrays(model)
    A, B, C = G.A, G.B, G.C
    Q = _cov(Q, B.shape[1], "Q")
    R = _cov(R, C.shape[0], "R")
    try:
        P = solve_discrete_are(A.T, C.T, B @ Q @ B.T, R)
    except (np.linalg.LinAlgError, ValueError) as err:
        raise ValueError(
            "no steady-state Kalman filter: check that the model is "
            "detectable from the outputs (each disturbance must be "
            "distinguishable in y) and that R is positive definite"
        ) from err
    K = P @ C.T @ np.linalg.inv(C @ P @ C.T + R)
    # The prediction error x(k) - x(k|k-1) evolves with A - A K C. The
    # DARE can return a solution even when an integrating disturbance is
    # not detectable, so check that the error dynamics are stable.
    if np.max(np.abs(np.linalg.eigvals(A - A @ K @ C)), initial=0.0) >= 1.0:
        raise ValueError(
            "the Kalman filter is not stable: check that the model is "
            "detectable from the outputs (e.g. no more integrating "
            "disturbances than outputs, each distinguishable in y)"
        )
    return LinearEstimator(A, C, K, G.dt)


def innovations_model(est):
    """The disturbance model G_R equivalent to a steady-state linear
    estimator, in innovations form.

    x(k+1|k) = A x(k|k-1) + A K e(k), y(k) = C x(k|k-1) + e(k), where
    e(k) = y(k) - C x(k|k-1) is the innovation. Given to GlobPC as G_R,
    its stochastic predictor gives the same predictions as the estimator.

    Returns:
        SSArrays: G_R = C (qI - A)^-1 A K + I.
    """
    ny = est.ny
    return SSArrays(est.A, est.A @ est.K, est.C, np.eye(ny), est.dt)


def stochastic_estimator(G_R):
    """The linear estimator equivalent to the stochastic predictor of a
    disturbance model G_R (course section 4.3.5).

    G_R is x(k+1) = A x(k) + B xi(k), y(k) = C x(k) + D xi(k), driven by
    white noise xi, with D square and invertible (biproper). The
    predictor deduces xi(k) = D^-1 (y(k) - C x(k)) and predicts its
    future values as zero. As an estimator, its state is [x; xi], with

        A_e = [[A, B], [0, 0]],  C_e = [C, D],  K_e = [[0], [D^-1]]

    so that x(k|k) = [x(k); xi(k)], with xi(k) deduced as above, and
    y(k+i|k) = C_e A_e^i x(k|k) = C A^(i-1) (A x(k) + B xi(k)), the
    predictions of ``prediction.stoch_pred_mats`` for G_R.

    Args:
        G_R (model): Disturbance model, as SSArrays, a
            ``control.StateSpace`` object or (A, B, C, D) arrays.

    Returns:
        LinearEstimator: With n + ny states.
    """
    G = as_ss_arrays(G_R)
    n, ny = G.n, G.ny
    if G.D.shape != (ny, ny) or np.linalg.matrix_rank(G.D) < ny:
        raise ValueError(
            "G_R must be biproper: square, with an invertible D"
        )
    A = np.block([[G.A, G.B], [np.zeros((ny, n)), np.zeros((ny, ny))]])
    C = np.hstack([G.C, G.D])
    K = np.vstack([np.zeros((n, ny)), np.linalg.inv(G.D)])
    return LinearEstimator(A, C, K, G.dt)


def output_pred_mat(est, Hp):
    """Matrix Phi of the predictions y(k+i|k) = C A^i x(k|k), i = 1,
    ..., Hp, stacked: Y = Phi x(k|k), shape (Hp * ny, n)."""
    blocks = []
    CA = est.C
    for _ in range(Hp):
        CA = CA @ est.A
        blocks.append(CA)
    return np.vstack(blocks)
