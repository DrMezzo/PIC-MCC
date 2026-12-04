"""Named simulation configurations.

"paper"     : parameters of Table I (reference; ~2 weeks on 16 cores, not run here)
"vacuum"    : vacuum diode benchmark vs relativistic SCL (fast)
"reduced"   : full physics (FN + MCC + Coulomb) at reduced resolution for this sandbox
"reduced_nocoulomb" : same with Coulomb collisions off (Sec. III.E comparison)
"reduced_spikes"    : neutral density 2e23 m^-3 (Sec. IV, current bursts)
"""
from picmcc.solver import Config

CONFIGS = {
    # Table I exact : ~1e6 pas, a lancer en local multi-cœurs (backend numba prange)
    "paper_full": Config(nx=24000, dt=1.667e-13, t_end=167e-9, W=8.34e10, n_nl=5.0e23,
                         mcc=True, coulomb=True, diag_every=2000, snap_every=40000,
                         seed=1, workers=0, backend="numba"),
    "reduced_numba": Config(nx=3600, dt=5e-13, t_end=60e-9, W=3.3e12, n_nl=5.0e23,
                            mcc=True, coulomb=True, diag_every=200, snap_every=8000,
                            seed=1, backend="numba"),
    "vacuum": Config(nx=1000, dt=2e-13, t_end=25e-9, W=1e11, n_nl=0.0,
                     d_nl=0.0, mcc=False, coulomb=False, diag_every=250, snap_every=5000),
    "reduced": Config(nx=3600, dt=5e-13, t_end=60e-9, W=3.3e12, n_nl=5.0e23,
                      mcc=True, coulomb=True, diag_every=200, snap_every=8000, seed=1),
    "reduced_nocoulomb": Config(nx=3600, dt=5e-13, t_end=60e-9, W=3.3e12, n_nl=5.0e23,
                                mcc=True, coulomb=False, diag_every=200, snap_every=8000, seed=1),
    "reduced_spikes": Config(nx=3600, dt=5e-13, t_end=60e-9, W=3.3e12, n_nl=2.0e23,
                             mcc=True, coulomb=True, diag_every=200, snap_every=8000, seed=7),
}
