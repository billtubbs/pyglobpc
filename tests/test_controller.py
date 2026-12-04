"""Closed-loop tests of globpc.controller (unconstrained GlobPC)."""

import control
import numpy as np
import pytest

from globpc import GlobPC, SubController, integrators

# Example process from the course code: 0.1813 q^-1 / (1 - 0.8187 q^-1)
A_P, B_P, C_P = 0.8187, 1.0, 0.1813
G_T = (A_P, B_P, C_P, 0.0, 1.0)


def first_order(a, ny=1):
    """Reference model r(k+1) = a r(k) + (1 - a) w(k), unit gain."""
    eye = np.eye(ny)
    return (a * eye, (1 - a) * eye, eye, 0 * eye)


def simulate(ctrl, plant, nT, w=None, d=None, p=None, clip=None):
    """Closed-loop simulation.

    Args:
        ctrl (GlobPC): Controller.
        plant (tuple): (A, B, C) of the process, with inputs [u, d].
        nT (int): Number of steps.
        w, d, p (array, optional): Setpoints, measured disturbances and
            unmeasured output disturbances, one row per step.
        clip (tuple, optional): (umin, umax) applied to u before the
            process, to test applied-u feedback.

    Returns:
        dict of arrays Y, U.
    """
    A, B, C = (np.atleast_2d(M) for M in plant)
    x = np.zeros(A.shape[0])
    nu, nd = ctrl.nu, ctrl.nd
    Y, U = [], []
    for k in range(nT):
        dk = np.zeros(nd) if d is None else np.atleast_1d(d[k])
        y = C @ x + (0 if p is None else p[k])
        if nd > 0:
            u = ctrl.compute(y, d=dk, w=None if w is None else w[k])
        else:
            u = ctrl.compute(y, w=None if w is None else w[k])
        if clip is not None:
            u = np.clip(u, *clip)
        ctrl.update(u)
        Y.append(y)
        U.append(u)
        v = np.concatenate([u, dk]) if B.shape[1] > nu else u
        x = A @ x + B @ v
    return {"Y": np.array(Y), "U": np.array(U)}


def test_nominal_tracking_follows_reference_model():
    """With a perfect model, lam = 0 and Hc = Hp, the output follows the
    reference trajectory r_T = G_RT w_T exactly, one step later."""
    a = 0.8
    ctrl = GlobPC(G_T, C_T=SubController(Hp=5, Hc=5, G_ref=first_order(a)))
    nT = 30
    w = np.zeros(nT)
    w[5:] = 1.0
    res = simulate(ctrl, (A_P, B_P, C_P), nT, w=w)

    # r_T(k) from the reference model
    r = np.zeros(nT)
    for k in range(1, nT):
        r[k] = a * r[k - 1] + (1 - a) * w[k - 1]
    np.testing.assert_allclose(res["Y"][:, 0], r, atol=1e-10)


def test_dmc_disturbance_model_removes_offset():
    """An unmeasured step disturbance at the output is removed by C_R
    with G_R = 1/(1 - q^-1) (the default)."""
    sub = SubController(Hp=10, Hc=2, lam=0.1)
    ctrl = GlobPC(G_T, C_T=sub, C_R=sub)
    nT = 80
    w = np.ones(nT)
    p = np.zeros(nT)
    p[30:] = 0.5
    res = simulate(ctrl, (A_P, B_P, C_P), nT, w=w, p=p)
    Y = res["Y"][:, 0]
    assert abs(Y[29] - 1.0) < 1e-3  # settled before the disturbance
    assert abs(Y[30] - 1.5) < 1e-9  # the disturbance appears
    assert abs(Y[-1] - 1.0) < 1e-3  # and is removed


def test_strictly_proper_regulation_reference_model():
    """G_RR need not be biproper: with r_R(k+1) = a r_R(k) + (1 - a) w_R(k)
    the disturbance is still removed, more slowly than with G_RR = 1."""
    nT = 80
    p = np.zeros(nT)
    p[30:] = 0.5
    Y = {}
    for a in (0.0, 0.8):
        C_R = SubController(Hp=10, Hc=2, lam=0.1, G_ref=first_order(a))
        ctrl = GlobPC(G_T, C_R=C_R)
        Y[a] = simulate(ctrl, (A_P, B_P, C_P), nT, p=p)["Y"][:, 0]
    assert abs(Y[0.8][-1]) < 1e-3
    assert abs(Y[0.8][35]) > abs(Y[0.0][35])


def test_feedforward_cancels_measured_disturbance():
    """With G_F = G_T, G_RF = 1, lam = 0 and Hc = Hp, the feedforward
    cancels a measured disturbance exactly: u_F = -d."""
    ctrl = GlobPC(G_T, G_F=G_T, C_F=SubController(Hp=5, Hc=5))
    nT = 30
    d = np.zeros(nT)
    d[10:] = 2.0
    plant = (A_P, [[B_P, B_P]], C_P)
    res = simulate(ctrl, plant, nT, d=d)
    np.testing.assert_allclose(res["Y"], 0, atol=1e-10)
    np.testing.assert_allclose(res["U"][:, 0], -d, atol=1e-10)


def test_feedforward_slower_reference_leaves_planned_residual():
    """With a first-order G_RF, the output response to a measured
    disturbance step is (1 - G_RF) G_F d (nominal, exact control)."""
    a = 0.7
    ctrl = GlobPC(
        G_T, G_F=G_T, C_F=SubController(Hp=5, Hc=5, G_ref=first_order(a))
    )
    nT = 60
    d = np.zeros(nT)
    d[5:] = 1.0
    plant = (A_P, [[B_P, B_P]], C_P)
    res = simulate(ctrl, plant, nT, d=d)

    # Expected: y_F + r_F, with r_F = -G_RF y_F
    x, y_F = 0.0, np.zeros(nT)
    for k in range(nT):
        y_F[k] = C_P * x
        x = A_P * x + B_P * d[k]
    r_F = np.zeros(nT)
    for k in range(1, nT):
        r_F[k] = a * r_F[k - 1] - (1 - a) * y_F[k - 1]
    np.testing.assert_allclose(res["Y"][:, 0], y_F + r_F, atol=1e-10)
    assert abs(res["Y"][-1, 0]) < 1e-3  # rejected in steady state


def test_regulation_does_not_fight_planned_feedforward_residual():
    """With C_R added, the planned residual (1 - G_RF) y_F is not seen
    as an unmeasured disturbance: the response is unchanged."""
    a = 0.7
    C_F = SubController(Hp=5, Hc=5, G_ref=first_order(a))
    C_R = SubController(Hp=5, Hc=2, lam=0.1)
    nT = 40
    d = np.zeros(nT)
    d[5:] = 1.0
    plant = (A_P, [[B_P, B_P]], C_P)
    res1 = simulate(GlobPC(G_T, G_F=G_T, C_F=C_F), plant, nT, d=d)
    ctrl2 = GlobPC(G_T, G_F=G_T, C_F=C_F, C_R=C_R)
    res2 = simulate(ctrl2, plant, nT, d=d)
    np.testing.assert_allclose(res2["Y"], res1["Y"], atol=1e-10)
    np.testing.assert_allclose(ctrl2.info.y_R, 0, atol=1e-10)


def test_applied_u_feedback_keeps_models_consistent():
    """When u is clipped before the process, the copies of G_T still add
    up to the process model, and y_R stays zero for a perfect model."""
    sub = SubController(Hp=10, Hc=2, lam=0.01)
    ctrl = GlobPC(G_T, C_T=sub, C_R=sub)
    nT = 40
    w = np.full(nT, 3.0)
    simulate(ctrl, (A_P, B_P, C_P), nT, w=w, clip=(-1.0, 1.0))
    s = ctrl.state
    np.testing.assert_allclose(s.x_TT + s.x_TR, s.x_T, atol=1e-12)
    np.testing.assert_allclose(ctrl.info.y_R, 0, atol=1e-10)


def test_operating_points():
    """The same response in deviation variables, shifted by the
    operating points."""
    sub = SubController(Hp=10, Hc=2, lam=0.1)
    nT = 30
    w = np.zeros(nT)
    w[3:] = 1.0
    res0 = simulate(GlobPC(G_T, C_T=sub, C_R=sub), (A_P, B_P, C_P), nT, w=w)
    ctrl = GlobPC(G_T, C_T=sub, C_R=sub, u_op=5.0, y_op=50.0)
    # The process at its operating point: y = 50 + C x, u = 5 + du
    A, B, C = A_P, B_P, C_P
    x = 0.0
    Y, U = [], []
    for k in range(nT):
        y = 50.0 + C * x
        u = ctrl.step([y], w=[50.0 + w[k]])
        Y.append(y)
        U.append(u[0])
        x = A * x + B * (u[0] - 5.0)
    np.testing.assert_allclose(np.array(Y) - 50.0, res0["Y"][:, 0], atol=1e-10)
    np.testing.assert_allclose(np.array(U) - 5.0, res0["U"][:, 0], atol=1e-10)


def test_mimo_tracking_and_regulation():
    """2x2 process: setpoint changes and output disturbances, removed
    without offset."""
    rng = np.random.default_rng(0)
    n, nu, ny = 4, 2, 2
    A = rng.normal(size=(n, n))
    A = 0.8 * A / np.max(np.abs(np.linalg.eigvals(A)))
    B = rng.normal(size=(n, nu))
    C = rng.normal(size=(ny, n))
    sys = control.ss(A, B, C, np.zeros((ny, nu)), dt=1)
    sub = SubController(Hp=15, Hc=3, psi=[1.0, 2.0], lam=[0.1, 0.1])
    ctrl = GlobPC(sys, C_T=sub, C_R=sub, G_R=integrators(2, 1))
    nT = 120
    w = np.zeros((nT, ny))
    w[5:, 0] = 1.0
    w[40:, 1] = -1.0
    p = np.zeros((nT, ny))
    p[80:, 0] = 0.5
    res = simulate(ctrl, (A, B, C), nT, w=w, p=p)
    np.testing.assert_allclose(res["Y"][-1], w[-1], atol=1e-3)
    np.testing.assert_allclose(res["Y"][75], w[75], atol=1e-3)


def test_superposition_with_shared_tuning():
    """With the same horizons and weights, u_T + u_R equals the action of
    one controller tracking the summed reference r_T + r_R. Here: a
    setpoint step and an output step disturbance together give the sum
    of the separate responses (the closed loop is linear)."""
    sub = SubController(Hp=10, Hc=3, lam=0.2)
    nT = 50
    w = np.zeros(nT)
    w[5:] = 1.0
    p = np.zeros(nT)
    p[20:] = 0.3
    plant = (A_P, B_P, C_P)
    r_w = simulate(GlobPC(G_T, C_T=sub, C_R=sub), plant, nT, w=w)
    r_p = simulate(GlobPC(G_T, C_T=sub, C_R=sub), plant, nT, p=p)
    r_wp = simulate(GlobPC(G_T, C_T=sub, C_R=sub), plant, nT, w=w, p=p)
    np.testing.assert_allclose(r_wp["U"], r_w["U"] + r_p["U"], atol=1e-10)


def test_errors():
    with pytest.raises(ValueError, match="strictly proper"):
        GlobPC((A_P, B_P, C_P, 1.0), C_T=SubController(5, 2))
    with pytest.raises(ValueError, match="needs a measured"):
        GlobPC(G_T, C_F=SubController(5, 2))
    with pytest.raises(ValueError, match="Hc"):
        SubController(Hp=3, Hc=4)
    with pytest.warns(UserWarning, match="not stable"):
        GlobPC((1.0, 1.0, 1.0, 0.0), C_T=SubController(5, 2))
    with pytest.raises(ValueError, match="biproper"):
        GlobPC(G_T, G_R=(1.0, 1.0, 1.0, 0.0, 1.0), C_R=SubController(5, 2))
    ctrl = GlobPC(G_T, C_T=SubController(5, 2))
    with pytest.raises(RuntimeError):
        ctrl.update()


def test_predicted_disturbance_effect():
    """StepInfo.y_R_pred holds the predictions y_R(k+1|k), ...,
    y_R(k+Hp|k). With the default G_R = 1/(1 - q^-1) (DMC), the
    estimated effect of the unmeasured disturbances is held constant."""
    ctrl = GlobPC(G_T, C_R=SubController(Hp=6, Hc=2, lam=0.1))
    for y in (0.0, 0.3, 0.5):
        ctrl.step(np.array([y]))
    info = ctrl.info
    assert info.y_R_pred.shape == (6, 1)
    assert np.allclose(info.y_R_pred, info.y_R)
    assert abs(info.y_R[0]) > 0.1
