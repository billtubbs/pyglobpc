"""Tests for globpc.prediction."""

import json
from pathlib import Path

import control
import numpy as np
import pytest

from globpc import pred_mats

DATA_DIR = Path(__file__).parent / "data"


def load_octave_cases():
    """Test cases generated with pred_mats.m in Octave, by
    tests/octave/gen_pred_mats_cases.m."""
    with open(DATA_DIR / "pred_mats_octave.json") as f:
        cases = json.load(f)
    out = []
    for c in cases:
        A = np.array(c["A"], dtype=float)
        n = int(round(np.sqrt(A.size)))
        A = A.reshape(n, n)
        B = np.array(c["B"], dtype=float).reshape(n, -1)
        C = np.array(c["C"], dtype=float).reshape(-1, n)
        ny, nu = C.shape[0], B.shape[1]
        D = np.array(c["D"], dtype=float).reshape(ny, nu)
        Hp, Hc = c["Hp"], c["Hc"]
        E = np.array(c["E"], dtype=float).reshape(Hp * ny, n)
        F = np.array(c["F"], dtype=float).reshape(Hp * ny, Hc * nu)
        F_calcef = c["F_calcef"]
        if np.size(F_calcef) > 0:
            F_calcef = np.array(F_calcef, dtype=float).reshape(F.shape)
        else:
            F_calcef = None
        out.append(
            pytest.param(
                A, B, C, D, Hp, Hc, E, F, F_calcef, id=c["name"]
            )
        )
    return out


@pytest.mark.parametrize(
    "A, B, C, D, Hp, Hc, E_ref, F_ref, F_calcef", load_octave_cases()
)
def test_pred_mats_octave(A, B, C, D, Hp, Hc, E_ref, F_ref, F_calcef):
    """Compare with pred_mats.m and, where its inputs match the control
    horizon, with calcef.m by Plamondon, Kettani and Desbiens."""
    E, F = pred_mats(A, B, C, D, Hp, Hc)
    np.testing.assert_allclose(E, E_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(F, F_ref, rtol=1e-12, atol=1e-12)
    if F_calcef is not None:
        np.testing.assert_allclose(F, F_calcef, rtol=1e-12, atol=1e-12)


def test_pred_mats_examples():
    """The examples in the docstring of pred_mats.m."""
    rng = np.random.default_rng(0)
    n, nu, ny = 3, 2, 2
    A = 0.5 * rng.normal(size=(n, n))
    B = rng.normal(size=(n, nu))
    C = rng.normal(size=(ny, n))
    D = rng.normal(size=(ny, nu))

    # Hp = 2, Hc = 1
    E, F = pred_mats(A, B, C, D, 2, 1)
    np.testing.assert_allclose(E, np.vstack([C @ A, C @ A @ A]))
    np.testing.assert_allclose(
        F, np.vstack([C @ B + D, C @ A @ B + C @ B + D])
    )

    # Hp = 3, Hc = 2
    E, F = pred_mats(A, B, C, D, 3, 2)
    A2 = A @ A
    np.testing.assert_allclose(E, np.vstack([C @ A, C @ A2, C @ A2 @ A]))
    F_ref = np.block(
        [
            [C @ B, D],
            [C @ A @ B, C @ B + D],
            [C @ A2 @ B, C @ A @ B + C @ B + D],
        ]
    )
    np.testing.assert_allclose(F, F_ref)


def test_pred_mats_siso_feedthrough():
    """1-state model with D != 0. The 1-state branch of pred_mats.m
    dropped the D u(k+Hp) term here (F[2, 2] was 0.1, not 0.6) until it
    was corrected on 29 Nov 2026."""
    E, F = pred_mats(-0.9, 0.1, 1.0, 0.5, 3, 3)
    np.testing.assert_allclose(E, [[-0.9], [0.81], [-0.729]])
    np.testing.assert_allclose(
        F,
        [[0.1, 0.5, 0.0], [-0.09, 0.1, 0.5], [0.081, -0.09, 0.6]],
    )


@pytest.mark.parametrize(
    "n, ny, nu, Hp, Hc",
    [
        (1, 1, 1, 1, 1),
        (1, 1, 1, 2, 2),
        (1, 1, 1, 5, 3),
        (1, 1, 1, 10, 1),
        (5, 2, 3, 1, 1),
        (5, 2, 3, 2, 2),
        (5, 2, 3, 5, 3),
        (5, 2, 3, 10, 1),
        (4, 3, 2, 6, 7),
    ],
)
def test_pred_mats_simulation(n, ny, nu, Hp, Hc):
    """Predictions agree with a simulation of the model, as in the lsim
    tests in test_pred_funcs.m."""
    rng = np.random.default_rng(n + 10 * Hp + 100 * Hc)
    sys = control.drss(n, ny, nu)
    sys.D = rng.normal(size=(ny, nu))
    sys.dt = 1
    nT = Hp + 1
    U = rng.normal(size=(nT, nu))
    # Inputs held constant after the control horizon
    U[Hc:] = U[Hc - 1]
    x0 = 0.1 * np.ones(n)
    t = np.arange(nT)
    resp = control.forced_response(sys, T=t, U=U.T, X0=x0)
    Y = np.atleast_2d(resp.outputs).T.reshape(nT, ny)

    E, F = pred_mats(sys.A, sys.B, sys.C, sys.D, Hp, Hc)
    Y_pred = E @ x0 + F @ U[:Hc].reshape(-1)
    np.testing.assert_allclose(
        Y_pred.reshape(Hp, ny), Y[1 : Hp + 1], atol=1e-10
    )


@pytest.mark.parametrize("Hp, Hc", [(0, 1), (3, 0), (3, 5)])
def test_pred_mats_bad_horizons(Hp, Hc):
    with pytest.raises(ValueError):
        pred_mats(0.5, 1.0, 1.0, 0.0, Hp, Hc)
