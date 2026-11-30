"""Tests for globpc.models."""

import control
import numpy as np
import pytest

from globpc import as_ss_arrays, is_stable


def test_as_ss_arrays_statespace():
    sys = control.ss(
        [[0.5, 0.1], [0, 0.8]], [[1], [0]], [[1, 0]], 0, dt=2.0
    )
    m = as_ss_arrays(sys)
    assert (m.n, m.nu, m.ny) == (2, 1, 1)
    assert m.dt == 2.0
    np.testing.assert_array_equal(m.A, sys.A)


def test_as_ss_arrays_unspecified_dt():
    sys = control.ss(0.5, 1, 1, 0, dt=True)
    assert as_ss_arrays(sys).dt is None
    assert as_ss_arrays(sys, dt=1.0).dt == 1.0


def test_as_ss_arrays_from_tf():
    """A transfer function converted with python-control."""
    G = control.tf([0.1813], [1, -0.8187], dt=1)
    m = as_ss_arrays(control.ss(G))
    assert (m.n, m.nu, m.ny) == (1, 1, 1)
    assert m.dt == 1.0


def test_as_ss_arrays_tuple():
    m = as_ss_arrays((0.5, 1, 1, 0))
    assert m.A.shape == (1, 1)
    assert m.dt is None
    m = as_ss_arrays((0.5, 1, 1, 0, 1.0))
    assert m.dt == 1.0


def test_as_ss_arrays_errors():
    with pytest.raises(ValueError, match="continuous-time"):
        as_ss_arrays(control.ss(-1, 1, 1, 0))
    with pytest.raises(ValueError, match="D must have shape"):
        as_ss_arrays(
            (np.eye(2), np.ones((2, 1)), np.ones((1, 2)), np.ones((2, 2)))
        )
    with pytest.raises(ValueError, match="sample times disagree"):
        as_ss_arrays((0.5, 1, 1, 0, 1.0), dt=2.0)
    with pytest.raises(ValueError):
        as_ss_arrays((0.5, 1, 1))


def test_is_stable():
    assert is_stable(0.9)
    assert not is_stable(1.0)
    assert not is_stable([[0.5, 1], [0, 1]])
    assert is_stable(np.zeros((0, 0)))
