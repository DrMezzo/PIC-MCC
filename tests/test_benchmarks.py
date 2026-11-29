"""Benchmarks: vacuum diode vs relativistic SCL (the paper's benchmark vs Feng et al.,
Sec. II.C) and the FN -> SCL transition during the first nanoseconds (Fig. 7 inset)."""
import numpy as np
import pytest

from picmcc import physics as ph

pytestmark = pytest.mark.slow


def test_vacuum_diode_current_matches_relativistic_scl(vacuum):
    d = vacuum["diag"]
    t = d["t"]
    J = d["J_rs"]
    V = d["V"]
    cfg_d = 0.01
    # steady state: flat-top of the pulse (V = 600 kV after 19.5 ns of 25 ns)
    steady = t > 0.85 * t[-1]
    J_pic = float(np.mean(J[steady]))
    J_scl = ph.relativistic_scl(600e3, cfg_d)
    assert J_pic == pytest.approx(J_scl, rel=0.10)
    # relativistic correction factor vs non-relativistic Child-Langmuir (< 1 at 600 kV)
    ratio = J_pic / ph.child_langmuir(600e3, cfg_d)
    assert 0.8 < ratio < 1.0


def test_fn_to_scl_transition_within_first_ns(vacuum):
    # The diode current reaches the instantaneous SCL limit J_SCL(V(t), d)
    # during the ramp-up: paper Fig. 7 inset, transition within the first ~3 ns.
    d = vacuum["diag"]
    t, V, J = d["t"], d["V"], np.abs(d["J_rs"])
    J_scl_t = np.array([ph.relativistic_scl(V[i], 0.01) for i in range(len(t))])
    ratio = J / np.maximum(J_scl_t, 1e-30)
    idx = np.nonzero(ratio > 0.5)[0]
    assert len(idx) > 0
    assert t[idx[0]] < 4e-9


def test_anode_beam_current_close_to_scl(vacuum):
    d = vacuum["diag"]
    t = d["t"]
    steady = t > 0.85 * t[-1]
    J_beam = float(np.mean(d["J_anode"][steady]))
    J_scl = ph.relativistic_scl(600e3, 0.01)
    assert J_beam == pytest.approx(J_scl, rel=0.15)
