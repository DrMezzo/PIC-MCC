"""Unit tests of the PIC solver components (no long runs)."""
import numpy as np
import pytest

from picmcc import physics as ph
from picmcc.constants import E_CHARGE, EPS0, EV, M_E
from picmcc.solver import Config, PICMCC1D


def make_sim(**kw):
    cfg = Config(nx=100, dt=1e-13, t_end=1e-12, **kw)
    return PICMCC1D(cfg)


def test_poisson_vacuum_linear_potential():
    sim = make_sim()
    V = 600e3
    phi, E, rho = sim.solve_fields(V)
    x = sim.x_nodes
    assert np.allclose(phi, V * x / sim.cfg.d, rtol=1e-12)
    assert np.allclose(E, -V / sim.cfg.d, rtol=1e-12)


def test_poisson_uniform_charge_analytic():
    sim = make_sim()
    cfg = sim.cfg
    # one macro-ion at the center: rho = +e W delta; check against dense solve
    sim._append(sim.pi, np.array([0.5 * cfg.d]), np.array([0.0]), np.array([0.0]), np.array([0.0]))
    phi, E, rho = sim.solve_fields(0.0)
    # dense reference
    n = cfg.nx - 1
    A = np.diag(2.0 * np.ones(n)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)
    b = sim.dx ** 2 * rho[1:-1] / EPS0
    phi_ref = np.linalg.solve(A, b)
    assert np.allclose(phi[1:-1], phi_ref, rtol=1e-10, atol=1e-10)
    # total deposited charge conserved
    assert rho.sum() * sim.dx == pytest.approx(E_CHARGE * cfg.W, rel=1e-12)


def test_cic_deposition_weights():
    sim = make_sim()
    cfg = sim.cfg
    sim._append(sim.pi, np.array([0.25 * sim.dx]), np.array([0.0]), np.array([0.0]), np.array([0.0]))
    rho = sim._deposit(sim.pi, E_CHARGE)
    assert rho[0] == pytest.approx(0.75 * E_CHARGE * cfg.W / sim.dx)
    assert rho[1] == pytest.approx(0.25 * E_CHARGE * cfg.W / sim.dx)
    assert rho[2:].sum() == 0.0


def test_relativistic_push_single_electron():
    sim = make_sim()
    cfg = sim.cfg
    V = 1e3
    _, E, _ = sim.solve_fields(V)  # uniform field -V/d
    sim._append(sim.pe, np.array([0.5 * cfg.d]), np.array([0.0]), np.array([0.0]), np.array([0.0]))
    sim.push(E, -E_CHARGE / M_E, -E_CHARGE)
    E0 = -V / cfg.d
    u_expect = -E_CHARGE / M_E * E0 * cfg.dt  # u = u0 + qE dt/m (Eq. 1)
    assert sim.pe["ux"][0] == pytest.approx(u_expect, rel=1e-12)
    v = u_expect / np.sqrt(1 + (u_expect / 299792458.0) ** 2)
    assert sim.pe["x"][0] == pytest.approx(0.5 * cfg.d + v * cfg.dt, rel=1e-12)  # Eq. 2


def test_emission_flux_matches_fn():
    sim = make_sim(W=1e10)
    cfg = sim.cfg
    E_c, V = 3e9, 600e3
    J = ph.fowler_nordheim(E_c, cfg.beta, cfg.phi_w)
    J = min(J, 10.0 * ph.relativistic_scl(V, cfg.d))
    n_steps = 2000
    for _ in range(n_steps):
        sim.emit(E_c, V)
    expect = J * cfg.area * cfg.dt * n_steps / (E_CHARGE * cfg.W)
    assert sim.n_emit_total == pytest.approx(expect, rel=0.05)


def test_absorption_at_electrodes():
    sim = make_sim()
    cfg = sim.cfg
    sim._append(sim.pe, np.array([0.999 * cfg.d, 0.001 * cfg.d]),
                np.array([1e9, -1e9]), np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    _, E, _ = sim.solve_fields(0.0)
    nc, na = sim.push(E, -E_CHARGE / M_E, -E_CHARGE)
    assert na == 1 and nc == 1
    assert len(sim.pe["x"]) == 0
