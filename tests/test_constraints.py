"""Tests of the constrained GlobPC (joint QP, globpc.constraints)."""

import numpy as np
import pytest

from globpc import Constraints, GlobPC, SubController
from globpc.constraints import selection_mat

# Example process from the course code: 0.1813 q^-1 / (1 - 0.8187 q^-1)
A_P, B_P, C_P = 0.8187, 1.0, 0.1813
G_T = (A_P, B_P, C_P, 0.0, 1.0)


def first_order(a):
    """Reference model r(k+1) = a r(k) + (1 - a) w(k), unit gain."""
    return (a, 1 - a, 1.0, 0.0, 1.0)


def make_ctrl(constraints=None, prio_T=1.0, prio_R=1.0, **kwargs):
    C_T = SubController(
        Hp=10, Hc=3, lam=0.1, G_ref=first_order(0.7), priority=prio_T
    )
    C_R = SubController(Hp=10, Hc=3, lam=0.1, priority=prio_R)
    return GlobPC(G_T, C_T=C_T, C_R=C_R, constraints=constraints, **kwargs)


def simulate(ctrl, nT=40, w=1.0, p=0.5, k_p=15):
    """Setpoint step w at k = 0 and output disturbance step p at k_p."""
    x = 0.0
    out = {"u": [], "u_T": [], "u_R": [], "y": [], "status": []}
    for k in range(nT):
        y = C_P * x + (p if k >= k_p else 0.0)
        u = ctrl.step(np.array([y]), w=np.array([w]))
        info = ctrl.info
        out["u"].append(u[0])
        out["u_T"].append(info.u_T[0])
        out["u_R"].append(info.u_R[0])
        out["y"].append(y)
        out["status"].append(info.qp_status)
        x = A_P * x + B_P * u[0]
    return {key: np.array(v) for key, v in out.items()}


def test_selection_mat():
    """u is held at the last of the Hc moves after the control horizon."""
    S = selection_mat(nu=2, Hc=2, Hu=3)
    U = np.array([1.0, 2.0, 3.0, 4.0])  # u(k) = [1, 2], u(k+1) = [3, 4]
    assert np.array_equal(S @ U, [1, 2, 3, 4, 3, 4])


def test_inactive_limits_give_unconstrained_solution():
    """With limits that are never reached, the constrained controller
    gives the same u as the unconstrained one, whatever the priority
    weights, and doesn't call the solver."""
    ref = simulate(make_ctrl())
    cons = Constraints(u_min=-100, u_max=100, du_min=-100, du_max=100)
    res = simulate(make_ctrl(cons, prio_T=0.1, prio_R=10.0))
    assert np.allclose(res["u"], ref["u"], atol=1e-12)
    assert set(res["status"]) == {"inactive"}
    assert set(ref["status"]) == {"none"}


def test_limits_on_u_and_increments_are_respected():
    ref = simulate(make_ctrl())
    u_max, du_max = 0.8 * ref["u"].max(), 0.5 * np.diff(ref["u"]).max()
    cons = Constraints(u_min=0.0, u_max=u_max, du_min=-du_max, du_max=du_max)
    res = simulate(make_ctrl(cons))
    tol = 1e-8
    assert np.all(res["u"] <= u_max + tol)
    assert np.all(res["u"] >= -tol)
    du = np.diff(np.r_[0.0, res["u"]])  # u(-1) = 0
    assert np.all(np.abs(du) <= du_max + tol)
    assert "qp" in res["status"]
    # The constraints are active, and the output still reaches the
    # setpoint, after the output disturbance too
    assert not np.allclose(res["u"], ref["u"])
    assert res["y"][-1] == pytest.approx(1.0, abs=1e-3)


def test_solvers_agree():
    """DAQP (dual active set) and quadprog (Goldfarb-Idnani) give the
    same solution."""
    kw = dict(u_min=-0.5, u_max=6.0, du_min=-1.0, du_max=1.0)
    res = {
        solver: simulate(make_ctrl(Constraints(**kw, solver=solver)))
        for solver in ("daqp", "quadprog")
    }
    assert "qp" in res["daqp"]["status"]
    assert np.allclose(res["daqp"]["u"], res["quadprog"]["u"], atol=1e-8)


def test_priority_decides_which_controller_gives_way():
    """With a setpoint step and a disturbance at the same time, and a
    limit on u, the controller with the higher priority gets closer to
    its unconstrained move."""
    # Both call for an increase in u: w = 1 and p = -0.5
    kw = dict(nT=1, p=-0.5, k_p=0)
    ref = simulate(make_ctrl(), **kw)
    assert ref["u_T"][0] > 0 and ref["u_R"][0] > 0
    cons = Constraints(u_max=0.5 * ref["u"][0])
    hi_T = simulate(make_ctrl(cons, prio_T=10.0), **kw)
    hi_R = simulate(make_ctrl(cons, prio_R=10.0), **kw)
    for res in (hi_T, hi_R):
        assert res["u"][0] == pytest.approx(cons.u_max)
    assert abs(hi_T["u_T"][0] - ref["u_T"][0]) < abs(
        hi_R["u_T"][0] - ref["u_T"][0]
    )
    assert abs(hi_R["u_R"][0] - ref["u_R"][0]) < abs(
        hi_T["u_R"][0] - ref["u_R"][0]
    )


def test_limits_in_engineering_units():
    """Limits are given in engineering units, not scaled deviations."""
    u_op, u_scale = 10.0, 5.0
    cons = Constraints(u_min=9.0, u_max=12.0, du_max=0.5)
    ctrl = make_ctrl(cons, u_op=u_op, u_scale=u_scale)
    u_prev = u_op
    for _ in range(20):
        u = ctrl.step(np.array([0.0]), w=np.array([1.0]))[0]
        assert 9.0 - 1e-8 <= u <= 12.0 + 1e-8
        assert u - u_prev <= 0.5 + 1e-8
        u_prev = u


def test_u_outside_limits_is_rejected():
    """u(k-1) outside the limits on u (e.g. after an operator override)
    can't be handled in automatic: compute raises an error. An applied u
    outside the limits is rejected by update, without changing the
    state."""
    cons = Constraints(u_min=-1.0, u_max=1.0, du_min=-0.1, du_max=0.1)
    ctrl = make_ctrl(cons)
    ctrl.compute(np.array([0.0]), w=np.array([0.0]))
    state = ctrl.state
    with pytest.raises(ValueError, match="outside the limits"):
        ctrl.update(u_applied=np.array([5.0]))
    assert ctrl.state is state
    ctrl.update(u_applied=np.array([0.5]))  # within the limits: fine

    ctrl.reset(ctrl.state._replace(u_R=np.array([5.0])))
    with pytest.raises(RuntimeError, match="outside the limits"):
        ctrl.compute(np.array([0.0]), w=np.array([0.0]))


def test_solver_failure_clips_u(monkeypatch):
    """If the solver fails, u is clipped to its limits, with a warning."""
    import globpc.constraints

    monkeypatch.setattr(globpc.constraints, "_solve_qp", lambda *a: None)
    ctrl = make_ctrl(Constraints(u_max=0.5))
    with pytest.warns(UserWarning, match="failed"):
        u = ctrl.step(np.array([0.0]), w=np.array([1.0]))
    assert ctrl.info.qp_status == "clipped"
    assert u[0] == pytest.approx(0.5)
    info = ctrl.info
    assert info.u_T[0] + info.u_R[0] == pytest.approx(0.5)


def test_errors():
    with pytest.raises(ValueError, match="priority"):
        SubController(Hp=5, Hc=2, priority=0.0)
    with pytest.raises(TypeError, match="Constraints"):
        make_ctrl(constraints={"u_max": 1.0})
    with pytest.raises(ValueError, match="u_min must not exceed"):
        make_ctrl(Constraints(u_min=1.0, u_max=0.5))
    with pytest.raises(ValueError, match="du_min"):
        make_ctrl(Constraints(du_min=0.1))
    with pytest.raises(ValueError, match="du_max"):
        make_ctrl(Constraints(du_min=-1.0, du_max=-0.1))
    with pytest.raises(ValueError, match="u_op"):
        make_ctrl(Constraints(u_min=1.0, u_max=2.0))  # u_op = 0
    with pytest.raises(ValueError, match="length"):
        make_ctrl(Constraints(u_max=[1.0, 2.0]))
