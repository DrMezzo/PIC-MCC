"""The particle loops are chunked over threads when Config.workers > 1; results must
be bit-identical to the single-threaded run (random draws stay in the main thread)."""
import numpy as np

from picmcc import physics as ph
from picmcc.solver import Config, PICMCC1D


def _run(workers, steps=60):
    cfg = Config(nx=400, dt=5e-13, t_end=steps * 5e-13, W=3.3e12, n_nl=5e23,
                 mcc=True, coulomb=True, seed=3, workers=workers)
    sim = PICMCC1D(cfg)
    rng = np.random.default_rng(0)
    k = 60000  # enough particles to engage chunking
    x = rng.uniform(0, cfg.d, k)
    u = ph.u_from_energy_dir(rng.uniform(0.5, 50.0, k), sim._isotropic(k))
    sim._append(sim.pe, x, u[:, 0], u[:, 1], u[:, 2])
    ki = 20000
    sim._append(sim.pi, rng.uniform(0, 1e-4, ki), np.zeros(ki), np.zeros(ki), np.zeros(ki))
    for _ in range(steps):
        sim.step()
    return sim


def test_workers_do_not_change_results():
    s1 = _run(1)
    s4 = _run(4)
    for k in ("x", "ux", "uy", "uz"):
        assert np.array_equal(s1.pe[k], s4.pe[k])
        assert np.array_equal(s1.pi[k], s4.pi[k])
    assert s1.diag["J_rs"] == s4.diag["J_rs"]
