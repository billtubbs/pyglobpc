"""Global Predictive Control (GlobPC).

Structure and notation follow Desbiens et al. (2016), sections 3 and 4
(figure 4.3). The controller has three parts, each optional:

- C_T (tracking): makes y_T-T, the predicted effect of u_T on the
  output (through its copy of G_T), follow r_T = G_RT w_T.
- C_F (feedforward): y_F = G_F d is the predicted effect of the measured
  disturbance d. u_F is designed to cancel it: C_F makes y_T-F, the
  predicted effect of u_F, follow r_F = -G_RF y_F.
- C_R (regulation): y_R = y - y_T - y_F is the estimated effect of the
  unmeasured disturbances. u_R is designed to cancel it: C_R makes
  y_T-R, the predicted effect of u_R, follow r_R = -G_RR y_R.

The reference models G_RF and G_RR set how quickly each disturbance
effect is cancelled (1 = immediately).

The control action is u = u_T + u_F + u_R. Without constraints, each
controller has a closed-form control law. With limits on u and its
increments (``Constraints``), the three are solved together as one QP
(see ``constraints``). The calculations are pure
functions (``globpc_compute``, ``globpc_update``) of the parameters
and state, which are NamedTuples of arrays. The ``GlobPC`` class holds
them and provides the methods ``compute``, ``update`` and ``step``.

All signals inside the pure functions are scaled deviations from the
operating points: for example y_s = (y - y_op) / y_scale, and likewise
for u, d and the setpoints. The weights Psi and Lam apply to the scaled
variables. The models are converted to scaled units once, when the
parameters are built.
"""

import warnings
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from .constraints import (
    Constraints,
    constrained_moves,
    qp_params,
    within_limits,
)
from .estimation import (
    LinearEstimator,
    output_pred_mat,
    stochastic_estimator,
)
from .law import delta_mats, unconstrained_gains, weight_matrix
from .models import (
    SSArrays,
    as_ss_arrays,
    integrators,
    is_stable,
    ss_scale,
    ss_series,
    static_gain,
)
from .prediction import future_sequence, pred_mats, ref_pred_mats


@dataclass(frozen=True, eq=False)
class SubController:
    """Tuning of one GlobPC controller (C_T, C_F or C_R).

    Each controller minimizes (course section 4.5)

        J = sum_i ||r(k+i) - y(k+i)||^2_Psi
            + sum_i ||u(k+i-1) - u(k+i-2)||^2_Lam

    over i = 1, ..., Hp for the first term and i = 1, ..., Hc for the
    second, with the control action held constant after the control
    horizon.

    Attributes:
        Hp (int): Prediction horizon.
        Hc (int): Control horizon, 1 <= Hc <= Hp.
        psi (array): Output weights: a scalar, a vector of length ny, an
            ny x ny matrix, or a vector of length Hp * ny with a weight
            for each output at each step. Default 1.
        lam (array): Control increment weights: a scalar, a vector of
            length nu, an nu x nu matrix, or a vector of length Hc * nu
            with a weight for each move (e.g. DMC's move suppression
            weights). Default 0.
        G_ref (model, optional): Reference model (G_RT, G_RF or G_RR),
            ny inputs and ny outputs, as a ``control.StateSpace`` object
            or (A, B, C, D) arrays. Default: identity (r = w).
        priority (float): Weight of this controller's criterion in the
            joint QP of a constrained controller. It matters only when a
            constraint is active: the controllers with higher priority
            give way less. Default 1.
    """

    Hp: int
    Hc: int
    psi: Any = 1.0
    lam: Any = 0.0
    G_ref: Any = None
    priority: float = 1.0

    def __post_init__(self):
        if self.Hp < 1:
            raise ValueError(f"Hp must be at least 1, got {self.Hp}")
        if not 1 <= self.Hc <= self.Hp:
            raise ValueError(
                f"Hc must be between 1 and Hp, got Hc={self.Hc}, "
                f"Hp={self.Hp}"
            )
        if not self.priority > 0:
            raise ValueError(
                f"priority must be positive, got {self.priority}"
            )


class SubParams(NamedTuple):
    """Precomputed matrices of one controller."""

    Hp: int
    Hc: int
    E: np.ndarray  # Free response of the copy of G_T
    K_H: np.ndarray  # Control law gains, U = K_H H + K_u u(k-1)
    K_u: np.ndarray
    G: np.ndarray  # Hessian of the criterion, F' Psi F + P' Lam P
    priority: float
    M: np.ndarray  # Reference prediction: R = M x_ref + N W
    N: np.ndarray
    A_ref: np.ndarray  # State update of the reference predictor
    B_ref: np.ndarray


class GlobPCParams(NamedTuple):
    """Precomputed parameters of a GlobPC controller."""

    G_T: SSArrays
    G_F: SSArrays | None
    G_RR: SSArrays | None  # Filter giving r_R(k) from w_R(k) = -y_R(k|k)
    est: LinearEstimator | None  # State estimator of C_R (scaled units),
    # given, or from G_R (stochastic_estimator)
    Phi: np.ndarray | None  # Its output predictions, Y_R = Phi x(k|k)
    T: SubParams | None
    F: SubParams | None
    R: SubParams | None
    u_op: np.ndarray
    y_op: np.ndarray
    d_op: np.ndarray
    u_scale: np.ndarray
    y_scale: np.ndarray
    d_scale: np.ndarray
    dt: float | None
    qp: Any = None  # QPParams of a constrained controller, else None


class GlobPCState(NamedTuple):
    """Everything in a GlobPC controller that changes from step to step.

    States of the models (deviation variables):
        x_T: process model G_T, driven by the applied u.
        x_F: measured disturbance model G_F.
        x_TT, x_TF, x_TR: copies of G_T inside C_T, C_F and C_R.
        x_RT: reference model G_RT.
        x_RF: G_F, -1 and G_RF in series.
        x_GRR: reference model G_RR (gives r_R from w_R = -y_R(k|k),
            the filtered estimate of y_R).
        x_RR: state estimator of C_R (given, or from G_R), its
            prediction x(k|k-1).
        u_T, u_F, u_R: previous control actions of C_T, C_F and C_R.
    """

    x_T: np.ndarray
    x_F: np.ndarray
    x_TT: np.ndarray
    x_TF: np.ndarray
    x_TR: np.ndarray
    x_RT: np.ndarray
    x_RF: np.ndarray
    x_GRR: np.ndarray
    x_RR: np.ndarray
    u_T: np.ndarray
    u_F: np.ndarray
    u_R: np.ndarray


class StepInfo(NamedTuple):
    """Signals calculated by ``globpc_compute`` at time k (scaled
    deviation variables), needed by ``globpc_update`` and useful for
    monitoring."""

    u: np.ndarray
    u_T: np.ndarray
    u_F: np.ndarray
    u_R: np.ndarray
    y_T: np.ndarray
    y_F: np.ndarray
    y_R: np.ndarray
    w_T: np.ndarray
    d: np.ndarray
    w_R: np.ndarray
    r_R: np.ndarray
    x_R: np.ndarray  # Estimator state x(k|k) (empty without C_R)
    # Predicted effect of the unmeasured disturbances, y_R(k+i|k) =
    # C A^i x(k|k) for i = 1, ..., Hp of C_R, shape (Hp, ny) (empty
    # without C_R)
    y_R_pred: np.ndarray
    # Constraints: "none" (unconstrained controller), "inactive", "qp"
    # or "clipped" (see constraints.constrained_moves)
    qp_status: str = "none"


def _sub_params(sub, G_T, ref):
    """Precompute the matrices of one controller.

    Args:
        sub (SubController): Tuning.
        G_T (SSArrays): Process model.
        ref (SSArrays): Model predicting the reference trajectory: G_RT
            (input w_T), G_F, -1 and G_RF in series (input d), or G_RR
            (input w_R = -y_R, with its predictions as lookahead).
    """
    nu, ny = G_T.nu, G_T.ny
    E, F = pred_mats(G_T.A, G_T.B, G_T.C, G_T.D, sub.Hp, sub.Hc)
    Psi = weight_matrix(sub.psi, ny, sub.Hp)
    Lam = weight_matrix(sub.lam, nu, sub.Hc)
    P, Q = delta_mats(nu, sub.Hc)
    K_H, K_u = unconstrained_gains(F, Psi, Lam, P, Q)
    G = F.T @ Psi @ F + P.T @ Lam @ P
    M, N = ref_pred_mats(ref.A, ref.B, ref.C, ref.D, sub.Hp)
    A_ref, B_ref = ref.A, ref.B
    return SubParams(
        sub.Hp, sub.Hc, E, K_H, K_u, G, sub.priority, M, N, A_ref, B_ref
    )


def _check_dt(models):
    dts = {m.dt for m in models if m is not None and m.dt is not None}
    if len(dts) > 1:
        raise ValueError(f"models have different sample times: {dts}")
    return dts.pop() if dts else None


def _ref_model(G_ref, ny, dt, y_scale):
    if G_ref is None:
        return static_gain(np.eye(ny), dt)
    G = as_ss_arrays(G_ref)
    if (G.nu, G.ny) != (ny, ny):
        raise ValueError(
            f"reference models must have {ny} inputs and outputs, got "
            f"{G.nu} inputs and {G.ny} outputs"
        )
    return _scale_model(G, y_scale, y_scale)


def _vector(v, n, default, name):
    """A vector of length n from None (default), a scalar or a
    sequence."""
    if v is None:
        return np.full(n, float(default))
    v = np.asarray(v, dtype=float)
    if v.ndim > 1 or v.size not in (1, n):
        raise ValueError(f"{name} must be a scalar or have length {n}")
    return np.broadcast_to(v.reshape(-1), (n,)).copy()


def _scale_model(G, in_scale, out_scale):
    """The model G in scaled units: input v = in_scale * v_s and output
    y_s = y / out_scale."""
    S_in = np.diag(in_scale)
    S_out_inv = np.diag(1.0 / out_scale)
    return SSArrays(
        G.A, G.B @ S_in, S_out_inv @ G.C, S_out_inv @ G.D @ S_in, G.dt
    )


def _scaled(v, shape, op, scale):
    """Scaled deviation (v - op) / scale of a signal, or of a sequence of
    values with one row per time step."""
    return (np.asarray(v, dtype=float).reshape(shape) - op) / scale


def globpc_params(
    G_T,
    C_T=None,
    G_F=None,
    C_F=None,
    G_R=None,
    C_R=None,
    u_op=None,
    y_op=None,
    d_op=None,
    u_scale=None,
    y_scale=None,
    d_scale=None,
    estimator=None,
    constraints=None,
):
    """Precompute the parameters of a GlobPC controller.

    See ``GlobPC`` for the arguments.

    Returns:
        GlobPCParams
    """
    G_T = as_ss_arrays(G_T)
    nu, ny = G_T.nu, G_T.ny
    if np.any(G_T.D != 0):
        raise ValueError(
            "G_T must be strictly proper (D = 0), since y_T(k) is needed "
            "before u(k) is calculated"
        )
    if not is_stable(G_T.A):
        warnings.warn(
            "G_T is not stable; GlobPC is restricted to stable processes",
            stacklevel=3,
        )
    G_F = None if G_F is None else as_ss_arrays(G_F)
    if G_F is not None and G_F.ny != ny:
        raise ValueError(f"G_F must have {ny} outputs, got {G_F.ny}")
    if estimator is not None:
        if G_R is not None:
            raise ValueError("give either G_R or an estimator, not both")
        if C_R is None:
            raise ValueError("an estimator needs a regulation controller C_R")
        if not isinstance(estimator, LinearEstimator):
            raise TypeError("estimator must be a LinearEstimator")
        if estimator.ny != ny:
            raise ValueError(f"the estimator must have {ny} outputs")
    elif C_R is not None and G_R is None:
        G_R = integrators(ny, G_T.dt)
    G_R = None if G_R is None else as_ss_arrays(G_R)
    if G_R is not None and (G_R.nu, G_R.ny) != (ny, ny):
        raise ValueError(f"G_R must have {ny} inputs and outputs")
    dt = _check_dt([G_T, G_F, G_R, estimator])
    if C_F is not None and G_F is None:
        raise ValueError("C_F needs a measured disturbance model G_F")
    nd = 0 if G_F is None else G_F.nu

    # Operating points and scale factors
    u_op = _vector(u_op, nu, 0.0, "u_op")
    y_op = _vector(y_op, ny, 0.0, "y_op")
    d_op = _vector(d_op, nd, 0.0, "d_op")
    u_scale = _vector(u_scale, nu, 1.0, "u_scale")
    y_scale = _vector(y_scale, ny, 1.0, "y_scale")
    d_scale = _vector(d_scale, nd, 1.0, "d_scale")
    for name, v in (("u", u_scale), ("y", y_scale), ("d", d_scale)):
        if np.any(v <= 0):
            raise ValueError(f"{name}_scale must be positive")

    # Models in scaled units. G_R and the reference models keep their
    # dynamics: S_y^-1 G S_y
    G_T = _scale_model(G_T, u_scale, y_scale)
    if G_F is not None:
        G_F = _scale_model(G_F, d_scale, y_scale)
    if G_R is not None:
        G_R = _scale_model(G_R, y_scale, y_scale)
    est = None
    if G_R is not None:
        # The stochastic predictor of G_R, as a state estimator
        est = stochastic_estimator(G_R)
    elif estimator is not None:
        # Same states, scaled outputs: C_s = S_y^-1 C, L_s = L S_y
        est = LinearEstimator(
            estimator.A,
            estimator.C / y_scale[:, None],
            estimator.L * y_scale[None, :],
            estimator.dt,
        )

    T = F = R = None
    G_RR = Phi = None
    if C_T is not None:
        G_RT = _ref_model(C_T.G_ref, ny, dt, y_scale)
        T = _sub_params(C_T, G_T, G_RT)
    if C_F is not None:
        G_RF = _ref_model(C_F.G_ref, ny, dt, y_scale)
        F = _sub_params(C_F, G_T, ss_series(ss_scale(G_F, -1.0), G_RF))
    if C_R is not None:
        G_RR = _ref_model(C_R.G_ref, ny, dt, y_scale)
        R = _sub_params(C_R, G_T, G_RR)
        Phi = output_pred_mat(est, C_R.Hp)

    qp = None
    if constraints is not None:
        if not isinstance(constraints, Constraints):
            raise TypeError("constraints must be a Constraints object")
        qp = qp_params((T, F, R), nu, constraints, u_op, u_scale)

    return GlobPCParams(
        G_T,
        G_F,
        G_RR,
        est,
        Phi,
        T,
        F,
        R,
        u_op,
        y_op,
        d_op,
        u_scale,
        y_scale,
        d_scale,
        dt,
        qp,
    )


def globpc_initial_state(params):
    """State of a controller at rest at its operating point."""

    def z(n):
        return np.zeros(n)

    G_T, nu = params.G_T, params.G_T.nu
    n_T = G_T.n
    return GlobPCState(
        x_T=z(n_T),
        x_F=z(0 if params.G_F is None else params.G_F.n),
        x_TT=z(n_T if params.T is not None else 0),
        x_TF=z(n_T if params.F is not None else 0),
        x_TR=z(n_T if params.R is not None else 0),
        x_RT=z(0 if params.T is None else params.T.A_ref.shape[0]),
        x_RF=z(0 if params.F is None else params.F.A_ref.shape[0]),
        x_GRR=z(0 if params.G_RR is None else params.G_RR.n),
        x_RR=z(0 if params.R is None else params.est.n),
        u_T=z(nu),
        u_F=z(nu),
        u_R=z(nu),
    )


def _solve(sub, R, x_copy, u_prev):
    """Unconstrained control actions of one controller,
    U = K_H (R - E x) + K_u u(k-1), all Hc moves."""
    H = R - sub.E @ x_copy
    return sub.K_H @ H + sub.K_u @ u_prev


def globpc_compute(
    params, state, y, d=None, w=None, w_future=None, d_future=None
):
    """Calculate the control action u(k).

    Args:
        params (GlobPCParams): Precomputed parameters.
        state (GlobPCState): Current state.
        y (array): Measured output y(k), shape (ny,).
        d (array, optional): Measured disturbance d(k), shape (nd,).
            Required if there is a G_F.
        w (array, optional): Tracking setpoint w_T(k), shape (ny,).
            Default: y_op.
        w_future (array, optional): Known future setpoints w_T(k+1),
            w_T(k+2), ..., one row per step. Default: held at w_T(k).
        d_future (array, optional): Known future measured disturbances
            d(k+1), d(k+2), ..., one row per step. Default: held at d(k).

    Returns:
        u (np.ndarray): Control action u(k), shape (nu,).
        info (StepInfo): Signals at time k (scaled deviation variables).
    """
    p = params
    G_T, G_F = p.G_T, p.G_F
    nu, ny = G_T.nu, G_T.ny
    y = _scaled(y, ny, p.y_op, p.y_scale)
    w = np.zeros(ny) if w is None else _scaled(w, ny, p.y_op, p.y_scale)
    if G_F is not None:
        if d is None:
            raise ValueError("d is required when there is a model G_F")
        d = _scaled(d, G_F.nu, p.d_op, p.d_scale)
    else:
        d = np.zeros(0)
    zero_u = np.zeros(nu)
    # Unconstrained moves of each controller, all Hc of them
    U_T = U_F = U_R = None

    # Internal model: estimated effect of the unmeasured disturbances
    y_T = G_T.C @ state.x_T
    if G_F is not None and params.F is not None:
        y_F = G_F.C @ state.x_F + G_F.D @ d
    else:
        # No feedforward controller: the effect of d is left in y_R
        y_F = np.zeros(ny)
    y_R = y - y_T - y_F

    # Tracking
    if params.T is not None:
        T = params.T
        wf = None if w_future is None else (
            _scaled(w_future, (-1, ny), p.y_op, p.y_scale)
        )
        R_T = T.M @ state.x_RT + T.N @ future_sequence(w, T.Hp, wf)
        U_T = _solve(T, R_T, state.x_TT, state.u_T)

    # Feedforward
    if params.F is not None:
        F = params.F
        df = None if d_future is None else (
            _scaled(d_future, (-1, G_F.nu), p.d_op, p.d_scale)
        )
        R_F = F.M @ state.x_RF + F.N @ future_sequence(d, F.Hp, df)
        U_F = _solve(F, R_F, state.x_TF, state.u_F)

    # Regulation
    w_R = -y_R
    r_R = np.zeros(ny)
    x_R = np.zeros(0)
    Y_R = np.zeros(0)
    if params.R is not None:
        R = params.R
        G_RR = params.G_RR
        # State estimator: correct with y_R(k), predict y_R(k+i), and
        # pass -y_R(k|k), -y_R(k+1|k), ..., -y_R(k+Hp|k) through G_RR.
        # The current value is the filtered estimate C x(k|k), not the
        # measured y_R(k), so measurement noise the estimator removes
        # doesn't reach G_RR. (For a G_R, the two are equal.)
        est = params.est
        x_R = state.x_RR + est.L @ (y_R - est.C @ state.x_RR)
        Y_R = params.Phi @ x_R
        w_R = -(est.C @ x_R)
        r_R = G_RR.C @ state.x_GRR + G_RR.D @ w_R
        W_R = np.concatenate([w_R, -Y_R])
        R_R = R.M @ state.x_GRR + R.N @ W_R
        U_R = _solve(R, R_R, state.x_TR, state.u_R)

    Us = [U_T, U_F, U_R]
    qp_status = "none"
    if p.qp is not None:
        z_star = np.concatenate([U for U in Us if U is not None])
        u_prev = state.u_T + state.u_F + state.u_R
        if not within_limits(p.qp, u_prev):
            raise RuntimeError(
                f"u(k-1) = {p.u_op + p.u_scale * u_prev} is outside the "
                "limits on u; the controller can't continue in automatic"
            )
        z, qp_status = constrained_moves(p.qp, z_star, u_prev)
        Us = [None if sl is None else z[sl] for sl in p.qp.slices]
    u_T, u_F, u_R = (zero_u if U is None else U[:nu] for U in Us)
    if qp_status == "clipped":
        # Solver failure: clip u, and assign the change as for an applied u
        # different from the calculated one (see globpc_update)
        u = np.clip(u_T + u_F + u_R, p.qp.u_min, p.qp.u_max)
        diff = u - (u_T + u_F + u_R)
        if params.R is not None:
            u_R = u_R + diff
        elif params.T is not None:
            u_T = u_T + diff
        else:
            u_F = u_F + diff

    u = u_T + u_F + u_R
    info = StepInfo(
        u,
        u_T,
        u_F,
        u_R,
        y_T,
        y_F,
        y_R,
        w,
        d,
        w_R,
        r_R,
        x_R,
        Y_R.reshape(-1, ny),
        qp_status,
    )
    return p.u_op + p.u_scale * u, info


def globpc_update(params, state, info, u_applied=None):
    """Advance the controller's state to time k+1.

    Args:
        params (GlobPCParams): Precomputed parameters.
        state (GlobPCState): State at time k.
        info (StepInfo): Output of ``globpc_compute`` at time k.
        u_applied (array, optional): Control action actually applied to
            the process at time k. Default: the calculated u(k). Any
            difference from the calculated u(k) is assigned to the
            regulation controller (or, if there is none, to the tracking
            or feedforward controller), so that the copies of G_T still
            add up to the applied u. With constraints, an applied u
            outside the limits on u is rejected (ValueError), and the
            state is not changed.

    Returns:
        GlobPCState: State at time k+1.
    """
    G_T, G_F = params.G_T, params.G_F
    u = info.u
    if u_applied is not None:
        u = _scaled(u_applied, G_T.nu, params.u_op, params.u_scale)
        if params.qp is not None and not within_limits(params.qp, u):
            raise ValueError(
                f"applied u = {u_applied} is outside the limits on u; the "
                "controller can't continue in automatic"
            )
    u_T, u_F, u_R = info.u_T, info.u_F, info.u_R
    diff = u - (u_T + u_F + u_R)
    if params.R is not None:
        u_R = u_R + diff
    elif params.T is not None:
        u_T = u_T + diff
    elif params.F is not None:
        u_F = u_F + diff

    def model_update(A, B, x, v):
        return A @ x + B @ v

    s = state
    x_T = model_update(G_T.A, G_T.B, s.x_T, u)
    x_F = s.x_F
    if G_F is not None:
        x_F = model_update(G_F.A, G_F.B, s.x_F, info.d)
    x_TT, x_RT = s.x_TT, s.x_RT
    if params.T is not None:
        x_TT = model_update(G_T.A, G_T.B, s.x_TT, u_T)
        x_RT = model_update(params.T.A_ref, params.T.B_ref, s.x_RT, info.w_T)
    x_TF, x_RF = s.x_TF, s.x_RF
    if params.F is not None:
        x_TF = model_update(G_T.A, G_T.B, s.x_TF, u_F)
        x_RF = model_update(params.F.A_ref, params.F.B_ref, s.x_RF, info.d)
    x_TR, x_GRR, x_RR = s.x_TR, s.x_GRR, s.x_RR
    if params.R is not None:
        x_TR = model_update(G_T.A, G_T.B, s.x_TR, u_R)
        G_RR = params.G_RR
        x_GRR = model_update(G_RR.A, G_RR.B, s.x_GRR, info.w_R)
        x_RR = params.est.A @ info.x_R
    return GlobPCState(
        x_T, x_F, x_TT, x_TF, x_TR, x_RT, x_RF, x_GRR, x_RR, u_T, u_F, u_R
    )


class GlobPC:
    """Global Predictive Control (GlobPC).

    Args:
        G_T (model): Process model, u -> y. Discrete-time, strictly
            proper and stable; a ``control.StateSpace`` object or
            (A, B, C, D) arrays.
        C_T (SubController, optional): Tracking controller. Without it,
            setpoints are ignored.
        G_F (model, optional): Measured disturbance model, d -> y.
        C_F (SubController, optional): Feedforward controller. Requires
            G_F. Without it, the effect of d is treated as part of the
            unmeasured disturbances.
        G_R (model, optional): Unmeasured disturbance model, xi -> y,
            with ny inputs and outputs and an invertible D (biproper).
            Default when C_R is given: 1/(1 - q^-1) on each output, which
            gives unfiltered bias correction, as in DMC. Its stochastic
            predictor is implemented as a state estimator
            (``estimation.stochastic_estimator``).
        C_R (SubController, optional): Regulation controller. Without
            it, unmeasured disturbances are not rejected.
        estimator (LinearEstimator, optional): State estimator for the
            regulation controller, used instead of G_R, e.g. a Kalman
            filter on the process model augmented with input
            disturbances (see ``estimation.disturbance_model`` and
            ``estimation.kalman_filter``). It estimates the states of
            its model from y_R = y - y_T - y_F and predicts y_R over the
            horizon. Its model must have ny outputs, in the units of y.
        u_op, y_op, d_op (array, optional): Operating points. Default 0.
        u_scale, y_scale, d_scale (array, optional): Scale factors, e.g.
            the spans of the variables. The weights psi and lam apply to
            the scaled variables (v - v_op) / v_scale. Default 1.
        constraints (Constraints, optional): Limits on u and its
            increments. The three controllers are then solved together
            as one QP, with their priority weights. Default: none, the
            unconstrained control laws.

    Example:
        >>> ctrl = GlobPC(G_T, C_T=SubController(Hp=10, Hc=2, lam=0.1),
        ...               C_R=SubController(Hp=10, Hc=2, lam=0.1))
        >>> u = ctrl.step(y, w=setpoint)
    """

    def __init__(
        self,
        G_T,
        C_T=None,
        G_F=None,
        C_F=None,
        G_R=None,
        C_R=None,
        u_op=None,
        y_op=None,
        d_op=None,
        u_scale=None,
        y_scale=None,
        d_scale=None,
        estimator=None,
        constraints=None,
    ):
        self.C_T, self.C_F, self.C_R = C_T, C_F, C_R
        self.constraints = constraints
        self.params = globpc_params(
            G_T,
            C_T,
            G_F,
            C_F,
            G_R,
            C_R,
            u_op,
            y_op,
            d_op,
            u_scale,
            y_scale,
            d_scale,
            estimator,
            constraints,
        )
        self.reset()

    @property
    def nu(self):
        return self.params.G_T.nu

    @property
    def ny(self):
        return self.params.G_T.ny

    @property
    def nd(self):
        return 0 if self.params.G_F is None else self.params.G_F.nu

    @property
    def controllers(self):
        """The controllers present, e.g. ("C_T", "C_R")."""
        p = self.params
        return tuple(
            name
            for name, sub in (("C_T", p.T), ("C_F", p.F), ("C_R", p.R))
            if sub is not None
        )

    def reset(self, state=None):
        """Set the state (default: at rest at the operating point)."""
        self.state = (
            globpc_initial_state(self.params) if state is None else state
        )
        self.info = None  # StepInfo of the last call to compute
        self._pending = False

    def compute(self, y, d=None, w=None, w_future=None, d_future=None):
        """Calculate the control action u(k). See ``globpc_compute``.

        Call ``update`` after applying u(k) to the process.
        """
        u, self.info = globpc_compute(
            self.params, self.state, y, d, w, w_future, d_future
        )
        self._pending = True
        return u

    def update(self, u_applied=None):
        """Advance the internal models to time k+1, using the control
        action actually applied (default: the one calculated)."""
        if not self._pending:
            raise RuntimeError("call compute before update")
        self.state = globpc_update(
            self.params, self.state, self.info, u_applied
        )
        self._pending = False

    def step(self, y, d=None, w=None, w_future=None, d_future=None):
        """``compute`` then ``update`` with the calculated u(k)."""
        u = self.compute(y, d, w, w_future, d_future)
        self.update()
        return u
