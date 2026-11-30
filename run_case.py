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
    main(name, workers)
