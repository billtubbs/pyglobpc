"""Tests of globpc.estimation and of GlobPC with a state estimator."""

import control
import numpy as np
import pytest

from globpc import (
    GlobPC,
    LinearEstimator,
    SubController,
    as_ss_arrays,
    disturbance_model,
    innovations_model,
    kalman_filter,
    output_pred_mat,
    ref_pred_mats,
    ss_scale,
    ss_series,
    stoch_pred_mats,
    stoch_pred_update_mats,
    stochastic_estimator,
)

# Two first-order lags in series, y1 the intermediate output, y2 the
# final output (as in Froisy, 2006, Fig. 3, without the delay), dt = 1
A2 = np.array([[0.9, 0.0], [0.2, 0.8]])
B2 = np.array([[0.1], [0.0]])
C2 = np.eye(2)
G_2 = (A2, B2, C2, np.zeros((2, 1)), 1.0)  # outputs y1, y2
G_y2 = (A2, B2, C2[1:], np.zeros((1, 1)), 1.0)  # output y2 only


def simulate(ctrl, nT, p=1.0, measured=(1,), w=None, noise=None):
    """Closed loop with the two-lag plant and a step disturbance p added
    to the input at k = 0. Returns the true outputs, the inputs and the
    controller's step information."""
    x = np.zeros(2)
    Y, U, infos = [], [], []
    for k in range(nT):
        y = C2 @ x
        y_m = y if noise is None else y + noise[k]
        wk = None if w is None else np.full(len(measured), w)
        u = ctrl.step(y_m[list(measured)], w=wk)
        Y.append(y)
        U.append(u)
        infos.append(ctrl.info)
        x = A2 @ x + B2[:, 0] * (u[0] + p)
    return np.array(Y), np.array(U), infos


def test_disturbance_model_structure():
    G = (A2, B2, C2, np.zeros((2, 1)), 1.0)
    M = disturbance_model(G, inputs=[0], outputs=[1])
    assert M.A.shape == (4, 4)
    assert np.allclose(M.A[:2, :2], A2)
    assert np.allclose(M.A[:2, 2], B2[:, 0])  # input disturbance
    assert np.allclose(M.A[2:, 2:], np.eye(2))  # random walks
    assert np.allclose(M.B, np.vstack([np.zeros((2, 2)), np.eye(2)]))
    assert np.allclose(M.C, [[1, 0, 0, 0], [0, 1, 0, 1]])  # bias on y2
    assert M.dt == 1.0
    with pytest.raises(ValueError):
        disturbance_model(G)
    with pytest.warns(UserWarning, match="offset-free"):
        disturbance_model(G, inputs=[0])


def test_kalman_filter_random_walk_gain():
    """Random walk plus noise: P = (Q + sqrt(Q^2 + 4 Q R)) / 2 and
    L = P / (P + R)."""
    Q, R = 0.3, 2.0
    est = kalman_filter((1.0, 1.0, 1.0, 0.0, 1.0), Q, R)
    P = (Q + np.sqrt(Q**2 + 4 * Q * R)) / 2
    assert np.isclose(est.L[0, 0], P / (P + R))


def test_kalman_filter_matches_control_dlqe():
    M = disturbance_model(G_2, inputs=[0], outputs=[1])
    Q, R = np.diag([0.01, 0.002]), np.diag([0.1, 0.2])
    est = kalman_filter(M, Q, R)
    # dlqe returns the gain of the predictor form, A L
    L_pred, _, _ = control.dlqe(M.A, M.B, M.C, Q, R)
    assert np.allclose(M.A @ est.L, L_pred)


def test_kalman_filter_not_detectable():
    """Input and output disturbances with one output can't be told apart
    at steady state."""
    M = disturbance_model(G_y2, inputs=[0], outputs=[0])
    with pytest.raises(ValueError, match="detectable"):
        kalman_filter(M, 1.0, 1.0)


def test_output_pred_mat():
    est = LinearEstimator(A2, C2, np.zeros((2, 2)))
    Phi = output_pred_mat(est, 3)
    assert np.allclose(Phi[2:4], A2 @ A2)
    assert np.allclose(Phi[4:6], A2 @ A2 @ A2)


def test_unit_gain_estimator_is_dmc_bias_correction():
    """An output random walk with gain L = 1 is unfiltered bias
    correction, the default G_R = 1 / (1 - q^-1)."""
    tun = SubController(Hp=20, Hc=5, lam=0.1)
    est = LinearEstimator(np.eye(1), np.eye(1), np.eye(1), 1.0)
    ctrl_est = GlobPC(G_y2, C_T=tun, C_R=tun, estimator=est)
    ctrl_dmc = GlobPC(G_y2, C_T=tun, C_R=tun)
    _, U1, _ = simulate(ctrl_est, 40)
    _, U2, _ = simulate(ctrl_dmc, 40)
    assert np.allclose(U1, U2)


@pytest.mark.parametrize("a_ref", [None, 0.6])
def test_estimator_equals_innovations_model(a_ref):
    """The estimator and its innovations-form G_R give the same
    predictions of y_R, also with scaling. With G_RR = 1 they give the
    same moves. With a dynamic G_RR they don't: G_RR is fed the filtered
    current value C x(k|k), which for the Kalman filter has part of the
    measurement noise removed, while the innovations model has no
    separate measurement noise and gives y_R(k) itself."""
    # G_RR = (1 - a) / (1 - a q^-1), biproper as the G_R route requires
    G_ref = (
        None
        if a_ref is None
        else (a_ref, 1.0, (1 - a_ref) * a_ref, 1 - a_ref, 1.0)
    )
    tun = SubController(Hp=25, Hc=4, lam=0.5, G_ref=G_ref)
    est = kalman_filter(disturbance_model(G_y2, inputs=[0]), 0.01, 0.001)
    kwargs = {"y_scale": 2.0, "u_scale": 0.5}
    ctrl_est = GlobPC(G_y2, C_T=tun, C_R=tun, estimator=est, **kwargs)
    ctrl_GR = GlobPC(G_y2, C_T=tun, C_R=tun, G_R=innovations_model(est),
                     **kwargs)
    noise = 0.01 * np.random.default_rng(0).normal(size=(50, 2))
    _, U1, infos1 = simulate(ctrl_est, 50, w=0.3, noise=noise)
    _, U2, infos2 = simulate(ctrl_GR, 50, w=0.3, noise=noise)
    # The model is exact, so y_R doesn't depend on the moves
    for i1, i2 in zip(infos1, infos2):
        assert np.allclose(i1.y_R, i2.y_R, atol=1e-12)
        assert np.allclose(i1.y_R_pred, i2.y_R_pred, atol=1e-9)
    if a_ref is None:
        assert np.allclose(U1, U2, atol=1e-9)
    else:
        assert not np.allclose(U1, U2, atol=1e-6)


def test_input_disturbance_model_rejects_faster_and_estimates_states():
    """With an exact model and no noise, an input disturbance model
    rejects an input step better than bias correction, without offset,
    and x_T + x_R gives the plant states."""
    tun = SubController(Hp=40, Hc=10, lam=0.1)
    est = kalman_filter(disturbance_model(G_y2, inputs=[0]), 1.0, 1e-6)
    Y_bias, _, _ = simulate(GlobPC(G_y2, C_T=tun, C_R=tun), 80)
    ctrl = GlobPC(G_y2, C_T=tun, C_R=tun, estimator=est)
    Y_in, U_in, infos = simulate(ctrl, 80)
    assert np.abs(Y_in[:, 1]).max() < 0.8 * np.abs(Y_bias[:, 1]).max()
    assert abs(Y_in[-1, 1]) < 1e-6
    assert np.isclose(U_in[-1, 0], -1.0)  # u cancels p = 1

    # Plant state estimate at the last step: x_T(k) + x_R(k|k)[:2]. The
    # controller's x_T was advanced past it by step, so recompute it.
    x_true = np.zeros(2)
    x_T = np.zeros(2)
    for k in range(80):
        if k == 79:
            break
        x_true = A2 @ x_true + B2[:, 0] * (U_in[k, 0] + 1.0)
        x_T = A2 @ x_T + B2[:, 0] * U_in[k, 0]
    x_hat = x_T + infos[-1].x_R[:2]
    assert np.allclose(x_hat, x_true, atol=1e-6)


def test_intermediate_measurement_improves_rejection():
    """Measuring y1 (with zero weight in the cost) as well as y2 detects
    the input disturbance earlier, as in Froisy (2006), Fig. 4."""
    est1 = kalman_filter(disturbance_model(G_y2, inputs=[0]), 1.0, 1e-6)
    # Input disturbance plus an output bias on y2: one per output
    est2 = kalman_filter(
        disturbance_model(G_2, inputs=[0], outputs=[1]),
        [1.0, 0.1],
        [1e-6, 1e-6],
    )
    tun1 = SubController(Hp=40, Hc=10, lam=0.1)
    tun2 = SubController(Hp=40, Hc=10, psi=[0.0, 1.0], lam=0.1)
    Y1, _, _ = simulate(GlobPC(G_y2, C_T=tun1, C_R=tun1, estimator=est1), 80)
    Y2, _, _ = simulate(
        GlobPC(G_2, C_T=tun2, C_R=tun2, estimator=est2), 80, measured=(0, 1)
    )
    assert np.abs(Y2[:, 1]).max() < 0.7 * np.abs(Y1[:, 1]).max()
    assert abs(Y2[-1, 1]) < 1e-6


def test_estimator_argument_checks():
    tun = SubController(Hp=10, Hc=2)
    est = kalman_filter(disturbance_model(G_y2, inputs=[0]), 1.0, 1.0)
    with pytest.raises(ValueError, match="not both"):
        GlobPC(G_y2, C_R=tun, G_R=innovations_model(est), estimator=est)
    with pytest.raises(ValueError, match="C_R"):
        GlobPC(G_y2, C_T=tun, estimator=est)
    with pytest.raises(ValueError, match="outputs"):
        GlobPC(G_2, C_R=tun, estimator=est)


def test_stochastic_estimator_matches_course_predictor():
    """The stochastic predictor of G_R, as a state estimator followed by
    the reference model G_RR, gives the same predicted regulation
    reference R_R as the course's predictor of -G_RR G_R
    (stoch_pred_mats, section 4.3.5), and its output predictions are
    those of the predictor of G_R alone."""
    rng = np.random.default_rng(0)
    ny, Hp, nT = 2, 6, 30
    G_R = as_ss_arrays(
        (
            np.array([[1.0, 0.0, 0.0], [0.0, 0.7, 0.2], [0.0, 0.0, 0.5]]),
            rng.normal(size=(3, ny)),
            rng.normal(size=(ny, 3)),
            np.array([[1.0, 0.3], [-0.2, 0.8]]),
            1.0,
        )
    )
    a = 0.6  # biproper G_RR, as the course's predictor requires
    G_RR = as_ss_arrays(
        (a * np.eye(ny), (1 - a) * np.eye(ny), np.eye(ny), 0.5 * np.eye(ny), 1)
    )
    est = stochastic_estimator(G_R)
    Phi = output_pred_mat(est, Hp)
    M, N = ref_pred_mats(G_RR.A, G_RR.B, G_RR.C, G_RR.D, Hp)

    S = ss_series(ss_scale(G_R, -1.0), G_RR)  # -G_RR G_R
    K, L = stoch_pred_mats(S.A, S.B, S.C, S.D, Hp)
    A_s, B_s = stoch_pred_update_mats(S.A, S.B, S.C, S.D)
    K_R, L_R = stoch_pred_mats(G_R.A, G_R.B, G_R.C, G_R.D, Hp)
    A_r, B_r = stoch_pred_update_mats(G_R.A, G_R.B, G_R.C, G_R.D)

    x_est, x_grr = np.zeros(est.n), np.zeros(G_RR.n)
    x_s, x_r = np.zeros(S.n), np.zeros(G_R.n)
    for _ in range(nT):
        y_R = rng.normal(size=ny)
        # Estimator route, as in globpc_compute
        x_post = x_est + est.L @ (y_R - est.C @ x_est)
        w_R = -y_R
        R_new = M @ x_grr + N @ np.concatenate([w_R, -(Phi @ x_post)])
        Y_new = Phi @ x_post
        # Course route
        r_R = G_RR.C @ x_grr + G_RR.D @ w_R
        R_old = K @ x_s + L @ r_R
        Y_old = K_R @ x_r + L_R @ y_R
        assert np.allclose(R_new, R_old)
        assert np.allclose(Y_new, Y_old)
        x_est = est.A @ x_post
        x_grr = G_RR.A @ x_grr + G_RR.B @ w_R
        x_s = A_s @ x_s + B_s @ r_R
        x_r = A_r @ x_r + B_r @ y_R
