"""Global Predictive Control (GlobPC), unconstrained.

Structure and notation follow Desbiens et al. (2016), sections 3 and 4
(figure 4.3). The controller has three parts, each optional:

- C_T (tracking): makes y_T-T, the effect of u_T through its copy of G_T,
  follow r_T = G_RT w_T.
- C_F (feedforward): makes y_T-F follow r_F = -G_RF y_F, cancelling the
  effect y_F = G_F d of the measured disturbance d.
- C_R (regulation): makes y_T-R follow r_R = -G_RR y_R, cancelling the
  estimated effect y_R = y - y_T - y_F of the unmeasured disturbances.

The control action is u = u_T + u_F + u_R. The calculations are pure
functions (``globpc_compute``, ``globpc_update``) of the parameters
and state, which are NamedTuples of arrays. The ``GlobPC`` class holds
them and provides the methods ``compute``, ``update`` and ``step``.

All signals inside the pure functions are deviations from the operating
points u_op, y_op and d_op.
"""

import warnings
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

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
from .prediction import (
    future_sequence,
    pred_mats,
    ref_pred_mats,
    stoch_pred_mats,
    stoch_pred_update_mats,
)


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
        psi (array): Output weights: a scalar, a vector of length ny or
            an ny x ny matrix. Default 1.
        lam (array): Control increment weights: a scalar, a vector of
            length nu or an nu x nu matrix. Default 0.
        G_ref (model, optional): Reference model (G_RT, G_RF or G_RR),
            ny inputs and ny outputs, as a ``control.StateSpace`` object
            or (A, B, C, D) arrays. Default: identity (r = w).
    """

    Hp: int
    Hc: int
    psi: Any = 1.0
    lam: Any = 0.0
    G_ref: Any = None

    def __post_init__(self):
        if self.Hp < 1:
            raise ValueError(f"Hp must be at least 1, got {self.Hp}")
        if not 1 <= self.Hc <= self.Hp:
            raise ValueError(
                f"Hc must be between 1 and Hp, got Hc={self.Hc}, "
                f"Hp={self.Hp}"
            )


class SubParams(NamedTuple):
    """Precomputed matrices of one controller."""

    Hp: int
    Hc: int
    E: np.ndarray  # Free response of the copy of G_T
    K_H: np.ndarray  # Control law gains, U = K_H H + K_u u(k-1)
    K_u: np.ndarray
    M: np.ndarray  # Reference prediction: R = M x_ref + N W (or K, L)
    N: np.ndarray
    A_ref: np.ndarray  # State update of the reference predictor
    B_ref: np.ndarray


class GlobPCParams(NamedTuple):
    """Precomputed parameters of a GlobPC controller."""

    G_T: SSArrays
    G_F: SSArrays | None
    G_RR: SSArrays | None  # Filter giving r_R(k) from w_R(k) = -y_R(k)
    T: SubParams | None
    F: SubParams | None
    R: SubParams | None
    u_op: np.ndarray
    y_op: np.ndarray
    d_op: np.ndarray
    dt: float | None


class GlobPCState(NamedTuple):
    """Everything in a GlobPC controller that changes from step to step.

    States of the models (deviation variables):
        x_T: process model G_T, driven by the applied u.
        x_F: measured disturbance model G_F.
        x_TT, x_TF, x_TR: copies of G_T inside C_T, C_F and C_R.
        x_RT: reference model G_RT.
        x_RF: G_F, -1 and G_RF in series.
        x_GRR: reference model G_RR (gives r_R from -y_R).
        x_RR: stochastic predictor of -G_RR G_R.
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
    """Signals calculated by ``globpc_compute`` at time k (deviations),
    needed by ``globpc_update`` and useful for monitoring."""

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


def _sub_params(sub, G_T, ref, stochastic=False):
    """Precompute the matrices of one controller.

    Args:
        sub (SubController): Tuning.
        G_T (SSArrays): Process model.
        ref (SSArrays): Model predicting the reference trajectory: G_RT
            (input w_T), G_F, -1 and G_RF in series (input d), or
            -G_RR G_R (input xi) for the stochastic predictor.
        stochastic (bool): True for the regulation controller.
    """
    nu, ny = G_T.nu, G_T.ny
    E, F = pred_mats(G_T.A, G_T.B, G_T.C, G_T.D, sub.Hp, sub.Hc)
    Psi = weight_matrix(sub.psi, ny, sub.Hp)
    Lam = weight_matrix(sub.lam, nu, sub.Hc)
    P, Q = delta_mats(nu, sub.Hc)
    K_H, K_u = unconstrained_gains(F, Psi, Lam, P, Q)
    if stochastic:
        M, N = stoch_pred_mats(ref.A, ref.B, ref.C, ref.D, sub.Hp)
        A_ref, B_ref = stoch_pred_update_mats(ref.A, ref.B, ref.C, ref.D)
    else:
        M, N = ref_pred_mats(ref.A, ref.B, ref.C, ref.D, sub.Hp)
        A_ref, B_ref = ref.A, ref.B
    return SubParams(sub.Hp, sub.Hc, E, K_H, K_u, M, N, A_ref, B_ref)


def _check_dt(models):
    dts = {m.dt for m in models if m is not None and m.dt is not None}
    if len(dts) > 1:
        raise ValueError(f"models have different sample times: {dts}")
    return dts.pop() if dts else None


def _ref_model(G_ref, ny, dt):
    if G_ref is None:
        return static_gain(np.eye(ny), dt)
    G = as_ss_arrays(G_ref)
    if (G.nu, G.ny) != (ny, ny):
        raise ValueError(
            f"reference models must have {ny} inputs and outputs, got "
            f"{G.nu} inputs and {G.ny} outputs"
        )
    return G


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
    if C_R is not None and G_R is None:
        G_R = integrators(ny, G_T.dt)
    G_R = None if G_R is None else as_ss_arrays(G_R)
    if G_R is not None and (G_R.nu, G_R.ny) != (ny, ny):
        raise ValueError(f"G_R must have {ny} inputs and outputs")
    dt = _check_dt([G_T, G_F, G_R])
    if C_F is not None and G_F is None:
        raise ValueError("C_F needs a measured disturbance model G_F")
    nd = 0 if G_F is None else G_F.nu

    T = F = R = None
    G_RR = None
    if C_T is not None:
        G_RT = _ref_model(C_T.G_ref, ny, dt)
        T = _sub_params(C_T, G_T, G_RT)
    if C_F is not None:
        G_RF = _ref_model(C_F.G_ref, ny, dt)
        F = _sub_params(C_F, G_T, ss_series(ss_scale(G_F, -1.0), G_RF))
    if C_R is not None:
        G_RR = _ref_model(C_R.G_ref, ny, dt)
        R = _sub_params(
            C_R, G_T, ss_series(ss_scale(G_R, -1.0), G_RR), stochastic=True
        )

    def op(v, n):
        return np.zeros(n) if v is None else np.broadcast_to(
            np.asarray(v, dtype=float), (n,)
        ).copy()

    return GlobPCParams(
        G_T,
        G_F,
        G_RR,
        T,
        F,
        R,
        op(u_op, nu),
        op(y_op, ny),
        op(d_op, nd),
        dt,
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
        x_RR=z(0 if params.R is None else params.R.A_ref.shape[0]),
        u_T=z(nu),
        u_F=z(nu),
        u_R=z(nu),
    )


def _solve(sub, R, x_copy, u_prev):
    """Unconstrained control action of one controller: the first move of
    U = K_H (R - E x) + K_u u(k-1)."""
    H = R - sub.E @ x_copy
    U = sub.K_H @ H + sub.K_u @ u_prev
    return U[: u_prev.shape[0]]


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
        info (StepInfo): Signals at time k (deviation variables).
    """
    G_T, G_F = params.G_T, params.G_F
    nu, ny = G_T.nu, G_T.ny
    y = np.asarray(y, dtype=float).reshape(ny) - params.y_op
    w = params.y_op if w is None else np.asarray(w, dtype=float)
    w = w.reshape(ny) - params.y_op
    if G_F is not None:
        if d is None:
            raise ValueError("d is required when there is a model G_F")
        d = np.asarray(d, dtype=float).reshape(G_F.nu) - params.d_op
    else:
        d = np.zeros(0)
    zero_u = np.zeros(nu)

    # Internal model: estimated effect of the unmeasured disturbances
    y_T = G_T.C @ state.x_T
    if G_F is not None and params.F is not None:
        y_F = G_F.C @ state.x_F + G_F.D @ d
    else:
        # No feedforward controller: the effect of d is left in y_R
        y_F = np.zeros(ny)
    y_R = y - y_T - y_F

    # Tracking
    u_T = zero_u
    if params.T is not None:
        T = params.T
        wf = None if w_future is None else (
            np.asarray(w_future, dtype=float).reshape(-1, ny) - params.y_op
        )
        R_T = T.M @ state.x_RT + T.N @ future_sequence(w, T.Hp, wf)
        u_T = _solve(T, R_T, state.x_TT, state.u_T)

    # Feedforward
    u_F = zero_u
    if params.F is not None:
        F = params.F
        df = None if d_future is None else (
            np.asarray(d_future, dtype=float).reshape(-1, G_F.nu)
            - params.d_op
        )
        R_F = F.M @ state.x_RF + F.N @ future_sequence(d, F.Hp, df)
        u_F = _solve(F, R_F, state.x_TF, state.u_F)

    # Regulation
    u_R = zero_u
    w_R = -y_R
    r_R = np.zeros(ny)
    if params.R is not None:
        R = params.R
        G_RR = params.G_RR
        r_R = G_RR.C @ state.x_GRR + G_RR.D @ w_R
        R_R = R.M @ state.x_RR + R.N @ r_R
        u_R = _solve(R, R_R, state.x_TR, state.u_R)

    u = u_T + u_F + u_R
    info = StepInfo(u, u_T, u_F, u_R, y_T, y_F, y_R, w, d, w_R, r_R)
    return u + params.u_op, info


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
            add up to the applied u.

    Returns:
        GlobPCState: State at time k+1.
    """
    G_T, G_F = params.G_T, params.G_F
    u = info.u
    if u_applied is not None:
        u = np.asarray(u_applied, dtype=float).reshape(G_T.nu) - params.u_op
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
        x_RR = model_update(params.R.A_ref, params.R.B_ref, s.x_RR, info.r_R)
    return GlobPCState(
        x_T, x_F, x_TT, x_TF, x_TR, x_RT, x_RF, x_GRR, x_RR, u_T, u_F, u_R
    )


class GlobPC:
    """Global Predictive Control (GlobPC), unconstrained.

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
            Default when C_R is given: 1/(1 - q^-1) on each output (DMC's
            disturbance model).
        C_R (SubController, optional): Regulation controller. Without
            it, unmeasured disturbances are not rejected.
        u_op, y_op, d_op (array, optional): Operating points. Default 0.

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
    ):
        self.C_T, self.C_F, self.C_R = C_T, C_F, C_R
        self.params = globpc_params(
            G_T, C_T, G_F, C_F, G_R, C_R, u_op, y_op, d_op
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
