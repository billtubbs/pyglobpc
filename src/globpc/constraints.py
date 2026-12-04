"""Constrained GlobPC: one joint QP for the tracking, feedforward and
regulation controllers.

Each controller i (C_T, C_F, C_R) minimizes its own criterion J_i over
its own control actions U_i (see ``law``). With Hessian
G_i = F' Psi F + P' Lam P and unconstrained minimum U_i*, it can be
written

    J_i = 1/2 (U_i - U_i*)' G_i (U_i - U_i*) + const

The joint problem minimizes sum_i rho_i J_i over z = [U_T; U_F; U_R],
where the rho_i are the priority weights, subject to limits on the total
control action u(k+j) = u_T(k+j) + u_F(k+j) + u_R(k+j) and on its
increments, for j = 0, ..., Hu-1 (Hu, the constraint horizon). Beyond its
control horizon Hc_i, each controller's u_i is held at its last value.

When no constraint is active, the solution is U_i* for each controller,
the unconstrained GlobPC, and the priority weights have no effect. When
a constraint is active, the controllers with the larger rho_i G_i give
way less.

The Hessian, H = blockdiag(rho_i G_i), and the constraint matrix are
fixed. Only the linear term, f = -H z*, and the bounds on the
increments, which depend on u(k-1), change from step to step.

Later extensions that keep the problem a QP fit the same form: limits on
predicted outputs or states (rows of the constraint matrix, linear in z,
with slack variables to keep them soft) and extra quadratic or linear
cost terms (added to H and f).
"""

import warnings
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from .law import delta_mats


@dataclass(frozen=True)
class Constraints:
    """Limits on the total control action of a GlobPC controller.

    Limits are in engineering units: u_min and u_max on u, du_min and
    du_max on the increments u(k) - u(k-1). Each is a scalar (the same for
    all inputs) or a vector of length nu; None means no limit. Use
    -np.inf or np.inf for an input without a limit.

    Attributes:
        u_min, u_max (array, optional): Limits on u.
        du_min, du_max (array, optional): Limits on u(k) - u(k-1).
        Hu (int, optional): Constraint horizon, the number of future
            moves u(k), ..., u(k+Hu-1) the limits apply to. Default: the
            longest control horizon of the controllers (u is constant
            after it, so a longer Hu adds nothing).
        solver (str): QP solver, any solver name accepted by
            ``qpsolvers.solve_qp``. Default "daqp".
    """

    u_min: Any = None
    u_max: Any = None
    du_min: Any = None
    du_max: Any = None
    Hu: int | None = None
    solver: str = "daqp"

    def __post_init__(self):
        if self.Hu is not None and self.Hu < 1:
            raise ValueError(f"Hu must be at least 1, got {self.Hu}")


class QPParams(NamedTuple):
    """Precomputed matrices of the joint QP (scaled deviation variables).

    The constraints are lb <= A z - Bu u(k-1) <= ub, with z the
    stacked U of the controllers present, in the order T, F, R.
    """

    H: np.ndarray  # Hessian, blockdiag(rho_i G_i)
    A: np.ndarray  # Constraint rows: total u, then its increments
    Bu: np.ndarray  # Effect of u(k-1) on the increment rows
    lb: np.ndarray
    ub: np.ndarray
    u_min: np.ndarray  # Limits on u (scaled), to check u(k-1)
    u_max: np.ndarray
    slices: tuple  # Slice of z for each controller (None if absent)
    solver: str


def _limit(v, nu, default, name):
    if v is None:
        return np.full(nu, default)
    v = np.asarray(v, dtype=float)
    if v.ndim == 0:
        return np.full(nu, float(v))
    if v.shape != (nu,):
        raise ValueError(f"{name} must be a scalar or have length {nu}")
    return v


def selection_mat(nu, Hc, Hu):
    """Matrix S with S U = [u(k); ...; u(k+Hu-1)], where U holds the Hc
    moves of a controller and u is held at its last value after Hc.

    Returns:
        np.ndarray: Shape (Hu * nu, Hc * nu).
    """
    S = np.zeros((Hu * nu, Hc * nu))
    eye = np.eye(nu)
    for j in range(Hu):
        i = min(j, Hc - 1)
        S[j * nu : (j + 1) * nu, i * nu : (i + 1) * nu] = eye
    return S


def qp_params(subs, nu, constraints, u_op, u_scale):
    """Precompute the joint QP.

    Args:
        subs (tuple): SubParams of C_T, C_F and C_R (None if absent).
        nu (int): Number of inputs.
        constraints (Constraints): Limits, in engineering units.
        u_op, u_scale (array): Operating point and scale factors of u.

    Returns:
        QPParams
    """
    c = constraints
    present = [s for s in subs if s is not None]
    if not present:
        raise ValueError("constraints need at least one controller")
    Hu = max(s.Hc for s in present) if c.Hu is None else c.Hu

    # Limits in scaled deviation variables
    u_min = (_limit(c.u_min, nu, -np.inf, "u_min") - u_op) / u_scale
    u_max = (_limit(c.u_max, nu, np.inf, "u_max") - u_op) / u_scale
    du_min = _limit(c.du_min, nu, -np.inf, "du_min") / u_scale
    du_max = _limit(c.du_max, nu, np.inf, "du_max") / u_scale
    if np.any(u_min > u_max):
        raise ValueError("u_min must not exceed u_max")
    if np.any(du_min > 0) or np.any(du_max < 0):
        # u(k) = u(k-1) must always be allowed
        raise ValueError("du_min must be <= 0 and du_max >= 0")
    if np.any(u_min > 0) or np.any(u_max < 0):
        # The controller starts at rest at u_op
        raise ValueError("u_op must be within the limits on u")

    # Hessian, and the total u over the constraint horizon, A_u z
    blocks, sels, slices = [], [], []
    start = 0
    for s in subs:
        if s is None:
            slices.append(None)
            continue
        n = s.Hc * nu
        blocks.append(s.priority * s.G)
        sels.append(selection_mat(nu, s.Hc, Hu))
        slices.append(slice(start, start + n))
        start += n
    nz = start
    H = np.zeros((nz, nz))
    for blk, sl in zip(blocks, (s for s in slices if s is not None)):
        H[sl, sl] = blk
    A_u = np.hstack(sels)

    # Increments: P A_u z - Q u(k-1)
    P, Q = delta_mats(nu, Hu)
    A_du = P @ A_u
    lb_u, ub_u = np.tile(u_min, Hu), np.tile(u_max, Hu)
    lb_du, ub_du = np.tile(du_min, Hu), np.tile(du_max, Hu)

    # Keep only the rows with a finite limit
    keep_u = np.isfinite(lb_u) | np.isfinite(ub_u)
    keep_du = np.isfinite(lb_du) | np.isfinite(ub_du)
    Bu_u = np.zeros((Hu * nu, nu))
    A = np.vstack([A_u[keep_u], A_du[keep_du]])
    Bu = np.vstack([Bu_u[keep_u], Q[keep_du]])
    lb = np.concatenate([lb_u[keep_u], lb_du[keep_du]])
    ub = np.concatenate([ub_u[keep_u], ub_du[keep_du]])
    return QPParams(
        H,
        A,
        Bu,
        lb,
        ub,
        u_min,
        u_max,
        tuple(slices),
        c.solver,
    )


def _solve_qp(H, z_star, A, b_lo, b_hi, solver):
    """Minimize 1/2 (z - z*)' H (z - z*) subject to b_lo <= A z <= b_hi.

    Returns the solution, or None if the solver fails.
    """
    from qpsolvers import solve_qp

    lo, hi = np.isfinite(b_lo), np.isfinite(b_hi)
    G = np.vstack([A[hi], -A[lo]])
    h = np.concatenate([b_hi[hi], -b_lo[lo]])
    return solve_qp(H, -H @ z_star, G, h, solver=solver)


def within_limits(qp, u, tol=1e-8):
    """True if u (scaled) is within the limits on u, to a tolerance."""
    return bool(np.all(u >= qp.u_min - tol) and np.all(u <= qp.u_max + tol))


def constrained_moves(qp, z_star, u_prev, tol=1e-9):
    """Solve the joint QP.

    With u(k-1) within the limits on u, and du_min <= 0 <= du_max
    (checked by ``qp_params``), the QP is always feasible: holding u at
    u(k-1) satisfies every limit. The caller must check u(k-1).

    Args:
        qp (QPParams): Precomputed QP.
        z_star (np.ndarray): Unconstrained solutions [U_T*; U_F*; U_R*].
        u_prev (np.ndarray): Total control action u(k-1) (scaled).
        tol (float): Tolerance of the feasibility check of z*.

    Returns:
        z (np.ndarray): Solution.
        status (str): "inactive" if z* already satisfies the limits (no
            QP is solved), "qp" if the QP was solved, "clipped" if the
            solver failed (numerically) and the caller must clip u.
    """
    if qp.A.shape[0] == 0:
        return z_star, "inactive"
    b_lo = qp.lb + qp.Bu @ u_prev
    b_hi = qp.ub + qp.Bu @ u_prev
    Az = qp.A @ z_star
    if np.all(Az >= b_lo - tol) and np.all(Az <= b_hi + tol):
        return z_star, "inactive"
    z = _solve_qp(qp.H, z_star, qp.A, b_lo, b_hi, qp.solver)
    if z is not None:
        return z, "qp"
    warnings.warn(
        f"constrained GlobPC: the QP solver ({qp.solver}) failed; u is "
        "clipped to its limits at this step",
        stacklevel=3,
    )
    return z_star, "clipped"
