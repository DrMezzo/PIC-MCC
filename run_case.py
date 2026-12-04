"""Run one named configuration and cache the results to results/<name>.npz + .json.

Usage: python3 run_case.py <config_name>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from configs import CONFIGS
from picmcc.solver import run_config

RESULTS = Path(__file__).parent / "results"
RESULTS.mkdir(exist_ok=True)


def main(name, workers=None):
    cfg = CONFIGS[name]
    if workers:
        cfg.workers = workers
    t0 = time.time()
    res = run_config(cfg, verbose=True)
    npz_path = RESULTS / f"{name}.npz"
    np.savez(npz_path,
             **{f"diag_{k}": v for k, v in res["diag"].items()},
             **{f"snaps_{k}": v for k, v in res["snaps"].items()},
             summary_json=np.array(json.dumps(res["summary"])),
             cfg_json=np.array(json.dumps(res["cfg"])))
    (RESULTS / f"{name}.json").write_text(json.dumps(res["summary"], indent=2))
    print(f"[{name}] done in {time.time()-t0:.1f} s -> {npz_path}")
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    args = sys.argv[1:]
    name = next((a for a in args if not a.startswith("-")), "vacuum")
    workers = int(args[args.index("--workers") + 1]) if "--workers" in args else None
    cfg = CONFIGS[name]
    if workers:
        cfg.workers = workers
    if "--estimate" in args:
        # calibration run: extrapolate the total runtime without saving results
        import time

        from picmcc.solver import PICMCC1D

        n_total = int(round(cfg.t_end / cfg.dt))
        n_cal = min(500, n_total)
        sim = PICMCC1D(cfg)
        t0 = time.time()
        for _ in range(n_cal):
            sim.step()
        ms = (time.time() - t0) / n_cal * 1e3
        est = ms * 1e-3 * n_total
        print(f"cas '{name}': {n_total} pas (dt={cfg.dt*1e12:.4f} ps, nx={cfg.nx}, "
              f"backend={cfg.backend})")
        print(f"  calibration sur {n_cal} pas: {ms:.2f} ms/pas (debut de run, peu de particules)")
        print(f"  => estimation ~{est/60:.1f} min (~{est/3600:.2f} h) sur cette machine")
        print("  (borne basse: le cout/pas augmente quand le plasma se forme;")
        print("   l'ETA affiche en direct pendant le run est plus fiable)")
        sys.exit(0)
    main(name, workers)
