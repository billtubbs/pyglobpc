"""Tests for globpc.simulation and for scaling in globpc.controller."""

import numpy as np
import pytest

from globpc import GlobPC, SubController, simulate, to_dataframe

# Example process from the course code: 0.1813 q^-1 / (1 - 0.8187 q^-1)
A_P, B_P, C_P = 0.8187, 1.0, 0.1813
G_T = (A_P, B_P, C_P, 0.0, 1.0)


def first_order(a):
    return (a, 1 - a, 1.0, 0.0)


def test_simulate_nominal_tracking():
    """Same result as test_controller: the output follows r_T exactly."""
    a = 0.8
    ctrl = GlobPC(G_T, C_T=SubController(Hp=5, Hc=5, G_ref=first_order(a)))
    nT = 30
    w = np.zeros(nT)
    w[5:] = 1.0
    res = simulate(ctrl, G_T, nT, w=w)
    r = np.zeros(nT)
    for k in range(1, nT):
        r[k] = a * r[k - 1] + (1 - a) * w[k - 1]
    np.testing.assert_allclose(res.y[:, 0], r, atol=1e-10)
    assert res.t[1] == 1.0
    np.testing.assert_array_equal(res.y, res.y_m)


def test_simulate_input_disturbance_and_noise():
    """An unmeasured step disturbance at the process input is removed
    by C_R with the DMC disturbance model; noise is added to y_m only."""
    sub = SubController(Hp=10, Hc=2, lam=0.1)
    ctrl = GlobPC(G_T, C_T=sub, C_R=sub)
    process = (A_P, [[B_P, B_P]], C_P, [[0.0, 0.0]], 1.0)  # inputs [u, q]
    nT = 150
    q = np.zeros(nT)
    q[20:] = 1.0
    res = simulate(ctrl, process, nT, w=1.0, q=q)
    assert abs(res.y[-1, 0] - 1.0) < 1e-3
    np.testing.assert_allclose(res.u[-1, 0], -1.0 + 1 / (C_P / (1 - A_P)),
                               atol=1e-3)

    ctrl.reset()
    rng = np.random.default_rng(0)
    v = 0.05 * rng.normal(size=nT)
    res = simulate(ctrl, process, nT, w=1.0, q=q, v=v)
    np.testing.assert_allclose(res.y_m[:, 0] - res.y[:, 0], v)


def test_simulate_lookahead():
    """With lookahead, the controller moves before the setpoint change."""
    sub = SubController(Hp=10, Hc=3, lam=0.1)
    nT = 30
    w = np.zeros(nT)
    w[15:] = 1.0
    res0 = simulate(GlobPC(G_T, C_T=sub), G_T, nT, w=w)
    res1 = simulate(GlobPC(G_T, C_T=sub), G_T, nT, w=w, lookahead=True)
    assert np.all(res0.u[:15] == 0)
    assert res1.u[10, 0] > 0
    # Tracking error is smaller overall
    e0 = np.sum((res0.y[:, 0] - w) ** 2)
    e1 = np.sum((res1.y[:, 0] - w) ** 2)
    assert e1 < e0


def test_simulate_u_limits():
    sub = SubController(Hp=10, Hc=2, lam=0.01)
    ctrl = GlobPC(G_T, C_T=sub, C_R=sub)
    res = simulate(ctrl, G_T, 40, w=3.0, u_limits=(-1.0, 1.0))
    assert res.u.max() <= 1.0
    # Perfect model: no unmeasured disturbance is estimated
    np.testing.assert_allclose(res.y_R, 0, atol=1e-10)


def test_to_dataframe():
    sub = SubController(Hp=10, Hc=2, lam=0.1)
    ctrl = GlobPC(G_T, G_F=G_T, C_T=sub, C_F=sub, C_R=sub)
    process = (A_P, [[B_P, B_P]], C_P, [[0.0, 0.0]], 1.0)  # inputs [u, d]
    res = simulate(ctrl, process, 10, w=1.0, d=0.5)
    df = to_dataframe(res)
    assert df.index.name == "t"
    for col in ["w", "y", "y_m", "u", "d", "p", "u_T", "u_F", "u_R", "y_R"]:
        assert col in df.columns
    assert "q" not in df.columns  # no unmeasured input disturbances
    assert df.shape[0] == 10


@pytest.mark.parametrize("u_scale, y_scale", [(2.0, 10.0), (0.5, 0.1)])
def test_scaling_invariance(u_scale, y_scale):
    """Scaling with weights psi * y_scale^2 and lam * u_scale^2 gives the
    same control actions as no scaling."""
    psi, lam = 1.0, 0.3
    G_ref = first_order(0.6)
    sub0 = SubController(Hp=10, Hc=3, psi=psi, lam=lam, G_ref=G_ref)
    sub1 = SubController(
        Hp=10, Hc=3, psi=psi * y_scale**2, lam=lam * u_scale**2,
        G_ref=G_ref,
    )
    G_F = (0.5, 1.0, 0.2, 0.0, 1.0)
    process = (  # inputs [u, d]
        np.diag([A_P, 0.5]), [[B_P, 0.0], [0.0, 1.0]], [[C_P, 0.2]],
        [[0.0, 0.0]], 1.0,
    )
    nT = 60
    k = np.arange(nT)
    w = np.where(k >= 5, 1.0, 0.0)
    d = np.where(k >= 30, 2.0, 0.0)
    p = np.where(k >= 45, 0.4, 0.0)
    # G_RR must be biproper, so C_R uses the default G_RR = 1
    reg0 = SubController(Hp=10, Hc=3, psi=psi, lam=lam)
    reg1 = SubController(
        Hp=10, Hc=3, psi=psi * y_scale**2, lam=lam * u_scale**2
    )
    ctrl0 = GlobPC(G_T, C_T=sub0, G_F=G_F, C_F=sub0, C_R=reg0)
    ctrl1 = GlobPC(
        G_T, C_T=sub1, G_F=G_F, C_F=sub1, C_R=reg1,
        u_scale=u_scale, y_scale=y_scale, d_scale=4.0,
    )
    res0 = simulate(ctrl0, process, nT, w=w, d=d, p=p)
    res1 = simulate(ctrl1, process, nT, w=w, d=d, p=p)
    np.testing.assert_allclose(res1.u, res0.u, atol=1e-9)
    np.testing.assert_allclose(res1.y, res0.y, atol=1e-9)


def test_make_io_plots():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from globpc import make_io_plots

    sub = SubController(Hp=10, Hc=2, lam=0.1)
    ctrl = GlobPC(G_T, G_F=G_T, C_T=sub, C_F=sub, C_R=sub)
    process = (A_P, [[B_P, B_P]], C_P, [[0.0, 0.0]], 1.0)
    nT = 20
    d = np.where(np.arange(nT) >= 10, 1.0, 0.0)
    v = 0.01 * np.random.default_rng(0).normal(size=nT)
    res = simulate(ctrl, process, nT, w=1.0, d=d, v=v)
    fig, axes = make_io_plots(res, show_parts=True, title="test")
    assert len(axes) == 4
    assert fig.get_size_inches()[1] == pytest.approx(1 + 1.5 * 4)
    plt.close(fig)


def test_contributions_add_up_to_u():
    """u = u_op + u_T + u_F + u_R in engineering units, with operating
    points and scale factors."""
    sub = SubController(Hp=10, Hc=2, lam=0.1)
    ctrl = GlobPC(
        G_T, G_F=G_T, C_T=sub, C_F=sub, C_R=sub,
        u_op=5.0, y_op=20.0, d_op=1.0, u_scale=2.0, y_scale=10.0,
        d_scale=3.0,
    )
    assert ctrl.controllers == ("C_T", "C_F", "C_R")
    process = (A_P, [[B_P, B_P]], C_P, [[0.0, 0.0]], 1.0)
    nT = 30
    k = np.arange(nT)
    res = simulate(
        ctrl, process, nT, w=20.0 + (k >= 5), d=1.0 + (k >= 15),
        p=0.2 * (k >= 20),
    )
    assert res.controllers == ("C_T", "C_F", "C_R")
    np.testing.assert_allclose(
        res.u, 5.0 + res.u_T + res.u_F + res.u_R, atol=1e-12
    )
