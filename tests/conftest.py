import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import CONFIGS  # noqa: E402
from picmcc.solver import run_config  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def cached_run(name):
    """Load cached simulation results, or run the configuration once and cache them."""
    npz = RESULTS / f"{name}.npz"
    if not npz.exists():
        res = run_config(CONFIGS[name], verbose=True)
        np.savez(npz,
                 **{f"diag_{k}": v for k, v in res["diag"].items()},
                 **{f"snaps_{k}": v for k, v in res["snaps"].items()},
                 summary_json=np.array(json.dumps(res["summary"])),
                 cfg_json=np.array(json.dumps(res["cfg"])))
    z = np.load(npz, allow_pickle=True)
    diag = {k[len("diag_"):]: z[k] for k in z.files if k.startswith("diag_")}
    snaps = {k[len("snaps_"):]: z[k] for k in z.files if k.startswith("snaps_")}
    summary = json.loads(str(z["summary_json"]))
    return {"diag": diag, "snaps": snaps, "summary": summary}


@pytest.fixture(scope="session")
def vacuum():
    return cached_run("vacuum")


@pytest.fixture(scope="session")
def reduced():
    return cached_run("reduced")


@pytest.fixture(scope="session")
def reduced_nocoulomb():
    return cached_run("reduced_nocoulomb")


@pytest.fixture(scope="session")
def reduced_spikes():
    return cached_run("reduced_spikes")
