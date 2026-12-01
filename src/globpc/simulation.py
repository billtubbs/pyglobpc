"""Closed-loop simulation of a GlobPC controller with a process model.

The process is a discrete-time state-space model with inputs [u, d, q]:
the manipulated variables u, the measured disturbances d and the
unmeasured input disturbances q (either of the last two may be absent).
Unmeasured output disturbances p and measurement noise v are added to
its output:

    x(k+1) = A x(k) + B [u(k); d(k); q(k)]
      y(k) = C x(k) + p(k)            (true output)
     ym(k) = y(k) + v(k)              (measured output)

The process may differ from the controller's models, to test the effect
of model errors. The process must be strictly proper (no direct
feedthrough), like G_T.
"""

from typing import NamedTuple

import numpy as np

from .models import as_ss_arrays


class SimResults(NamedTuple):
    """Results of a closed-loop simulation, one row per time step.

    Attributes:
        t (np.ndarray): Times, shape (nT,).
        w (np.ndarray): Setpoints, shape (nT, ny).
        y (np.ndarray): True process outputs, shape (nT, ny).
        y_m (np.ndarray): Measured outputs, shape (nT, ny).
        u (np.ndarray): Control actions applied, shape (nT, nu).
        d (np.ndarray): Measured disturbances, shape (nT, nd).
        q (np.ndarray): Unmeasured input disturbances, shape (nT, nq).
        p (np.ndarray): Unmeasured output disturbances, shape (nT, ny).
        u_T, u_F, u_R (np.ndarray): Contributions of C_T, C_F and C_R
            to u, as deviations from u_op (engineering units), shape
            (nT, nu). u = u_op + u_T + u_F + u_R, except where u_limits
            clipped u.
        y_R (np.ndarray): Estimated effect of the unmeasured
            disturbances (engineering units), shape (nT, ny).
        x (np.ndarray): Process states, shape (nT, n).
        controllers (tuple of str): The controllers present, from
            "C_T", "C_F" and "C_R".
    """

    t: np.ndarray
    w: np.ndarray
    y: np.ndarray
    y_m: np.ndarray
    u: np.ndarray
    d: np.ndarray
    q: np.ndarray
    p: np.ndarray
    u_T: np.ndarray
    u_F: np.ndarray
    u_R: np.ndarray
    y_R: np.ndarray
    x: np.ndarray
    controllers: tuple = ()


def _signal(v, nT, n, name, default):
    """A signal as an array of shape (nT, n), from:

    - None: the default (a scalar or a vector of length n),
    - a scalar, or a vector of length n: held constant,
    - a sequence of nT values (1-D, if n = 1) or an array (nT, n).
    """
    if v is None:
        v = default
    v = np.asarray(v, dtype=float)
    if v.ndim == 1 and n == 1 and v.shape[0] == nT:
        return v.reshape(nT, 1).copy()
    if v.ndim <= 1 and v.size in (1, n):
        return np.broadcast_to(v.reshape(-1), (nT, n)).copy()
    if v.shape != (nT, n):
        raise ValueError(
            f"{name} must have shape ({nT}, {n}), got {v.shape}"
        )
    return v.copy()


def simulate(
    ctrl,
    process,
    nT,
    w=None,
    d=None,
    q=None,
    p=None,
    v=None,
    x0=None,
    lookahead=False,
    u_limits=None,
):
    """Simulate the closed loop of a GlobPC controller and a process.

    Args:
        ctrl (GlobPC): The controller. Its state is advanced by the
            simulation (call ``ctrl.reset()`` to start again).
        process (model): The process, with inputs [u, d, q], as a
            ``control.StateSpace`` object or (A, B, C, D) arrays. D must
            be zero.
        nT (int): Number of time steps.
        w (array, optional): Setpoints, shape (nT, ny), or a constant.
            Default: the controller's y_op.
        d (array, optional): Measured disturbances, shape (nT, nd), or a
            constant. Default: the controller's d_op.
        q (array, optional): Unmeasured input disturbances, shape
            (nT, nq), or a constant. Default 0.
        p (array, optional): Unmeasured output disturbances, shape
            (nT, ny), or a constant. Default 0.
        v (array, optional): Measurement noise, shape (nT, ny). Default 0.
        x0 (array, optional): Initial process state. Default 0.
        lookahead (bool, optional): If True, the controller is given the
            future setpoints and measured disturbances.
        u_limits (tuple, optional): (umin, umax), applied to u before
            the process, with the applied value fed back to the
            controller.

    Returns:
        SimResults
    """
    G_p = as_ss_arrays(process)
    if np.any(G_p.D != 0):
        raise ValueError("the process must be strictly proper (D = 0)")
    prm = ctrl.params
    nu, ny, nd = ctrl.nu, ctrl.ny, ctrl.nd
    nq = G_p.nu - nu - nd
    if nq < 0:
        raise ValueError(
            f"the process must have at least nu + nd = {nu + nd} inputs"
        )
    if G_p.ny != ny:
        raise ValueError(f"the process must have {ny} outputs")

    w = _signal(w, nT, ny, "w", prm.y_op)
    d = _signal(d, nT, nd, "d", prm.d_op)
    q = _signal(q, nT, nq, "q", 0.0)
    p = _signal(p, nT, ny, "p", 0.0)
    v = _signal(v, nT, ny, "v", 0.0)
    x = np.zeros(G_p.n) if x0 is None else np.asarray(x0, dtype=float)

    out = {
        name: np.zeros((nT, n))
        for name, n in [
            ("y", ny), ("y_m", ny), ("u", nu), ("u_T", nu), ("u_F", nu),
            ("u_R", nu), ("y_R", ny), ("x", G_p.n),
        ]
    }
    for k in range(nT):
        y = G_p.C @ x + p[k]
        y_m = y + v[k]
        kwargs = {}
        if lookahead:
            kwargs["w_future"] = w[k + 1:]
            if nd > 0:
                kwargs["d_future"] = d[k + 1:]
        u = ctrl.compute(y_m, d=d[k] if nd > 0 else None, w=w[k], **kwargs)
        if u_limits is not None:
            u = np.clip(u, *u_limits)
        ctrl.update(u)
        info = ctrl.info
        for name, val in [
            ("y", y), ("y_m", y_m), ("u", u),
            ("u_T", prm.u_scale * info.u_T),
            ("u_F", prm.u_scale * info.u_F),
            ("u_R", prm.u_scale * info.u_R),
            ("y_R", prm.y_scale * info.y_R),
            ("x", x),
        ]:
            out[name][k] = val
        x = G_p.A @ x + G_p.B @ np.concatenate([u, d[k], q[k]])

    dt = 1.0 if prm.dt is None else prm.dt
    return SimResults(
        t=np.arange(nT) * dt, w=w, d=d, q=q, p=p, **out,
        controllers=ctrl.controllers,
    )


def _names(prefix, n):
    return [prefix] if n == 1 else [f"{prefix}_{i + 1}" for i in range(n)]


def to_dataframe(results):
    """Convert simulation results to a pandas DataFrame indexed by time.

    Columns are named after the signals, with a suffix _1, _2, ... for
    signals with more than one element, e.g. y, u_T or y_1, y_2. Empty
    signals (e.g. d when there is no measured disturbance) are left out.
    """
    import pandas as pd

    columns = {}
    for name, values in results._asdict().items():
        if name in ("t", "controllers") or values.shape[1] == 0:
            continue
        for col, series in zip(_names(name, values.shape[1]), values.T):
            columns[col] = series
    return pd.DataFrame(columns, index=pd.Index(results.t, name="t"))
