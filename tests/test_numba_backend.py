"""Tests for the numba backend (picmcc/kernels.py, prange-parallel jitted kernels)."""
import time

import numpy as np
import pytest

from picmcc import kernels, physics as ph
from picmcc.solver import Config, PICMCC1D

numba = pytest.importorskip("numba")


def _particles(sim, k=50000, ki=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.05 * sim.cfg.d, 0.8 * sim.cfg.d, k)  # away from electrodes
    u = ph.u_from_energy_dir(rng.uniform(0.5, 50.0, k), sim._isotropic(k))
    sim._append(sim.pe, x, u[:, 0], u[:, 1], u[:, 2])
    sim._append(sim.pi, rng.uniform(0, 1e-4, ki), np.zeros(ki), np.zeros(ki), np.zeros(ki))


def test_push_kernel_matches_numpy():
    cfg = Config(nx=400, dt=5e-13, t_end=1e-12, backend="numpy")
    sim = PICMCC1D(cfg)
    _particles(sim)
    assert len(sim.pe["x"]) == 50000
    phi, E, _ = sim.solve_fields(600e3)
    qm = -1.602176634e-19 / 9.1093837015e-31
    ref = {k: sim.pe[k].copy() for k in ("x", "ux", "uy", "uz")}
    sim.push(E, qm, -1.602176634e-19)  # numpy path
    assert len(sim.pe["x"]) == 50000  # no absorption in one step
    got = {k: sim.pe[k].copy() for k in ("x", "ux", "uy", "uz")}
    sim2 = PICMCC1D(cfg)
    sim2._append(sim2.pe, ref["x"], ref["ux"], ref["uy"], ref["uz"])
    kernels.push_kernel(sim2.pe["x"], sim2.pe["ux"], sim2.pe["uy"], sim2.pe["uz"],
                        E, sim2.dx, cfg.nx, qm * cfg.dt, cfg.dt)
    for k in ("x", "ux", "uy", "uz"):
        assert np.allclose(got[k], sim2.pe[k], rtol=1e-12, atol=1e-12)


def _run_backend(backend, steps=60, seed=3):
    cfg = Config(nx=400, dt=5e-13, t_end=steps * 5e-13, W=3.3e12, n_nl=5e23,
                 mcc=True, coulomb=True, seed=seed, backend=backend, diag_every=10)
    sim = PICMCC1D(cfg)
    _particles(sim, k=60000, ki=20000)
    for _ in range(steps):
        sim.step()
    return sim


def test_numba_backend_is_deterministic():
    a = _run_backend("numba")
    b = _run_backend("numba")
    for k in ("x", "ux", "uy", "uz"):
        assert np.array_equal(a.pe[k], b.pe[k])
        assert np.array_equal(a.pi[k], b.pi[k])


def test_numba_backend_agrees_statistically_with_numpy():
    # same seed, both backends: Coulomb random streams differ in shape, so compare
    # macroscopic outcomes statistically
    sn = _run_backend("numpy")
    sb = _run_backend("numba")
    assert len(sb.pe["x"]) == pytest.approx(len(sn.pe["x"]), rel=0.2)
    assert len(sb.pi["x"]) == pytest.approx(len(sn.pi["x"]), rel=0.2)
    jn = np.mean(sn.diag["J_rs"][-5:])
    jb = np.mean(sb.diag["J_rs"][-5:])
    assert jb == pytest.approx(jn, rel=0.2)


def test_numba_coulomb_is_faster():
    cfg = Config(nx=400, dt=5e-13, t_end=1e-12, backend="numpy", coulomb=True, workers=1)
    sim = PICMCC1D(cfg)
    _particles(sim, k=200000, ki=50000)
    sim.coulomb()  # warm-up
    t0 = time.time()
    for _ in range(10):
        sim.coulomb()
    t_numpy = (time.time() - t0) / 10
    cfg_nb = Config(nx=400, dt=5e-13, t_end=1e-12, backend="numba", coulomb=True)
    sim_nb = PICMCC1D(cfg_nb)
    _particles(sim_nb, k=200000, ki=50000)
    sim_nb.coulomb()  # JIT
    t0 = time.time()
    for _ in range(10):
        sim_nb.coulomb()
    t_numba = (time.time() - t0) / 10
    print(f"\ncoulomb: numpy {t_numpy*1e3:.1f} ms vs numba {t_numba*1e3:.1f} ms "
          f"-> {t_numpy/t_numba:.1f}x")
    assert t_numba < t_numpy
