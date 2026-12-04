"""C++/OpenMP port (cpp/pic_mcc.cpp): build if needed, run a short case, and check
the physics against the relativistic SCL theory (same benchmark as the Python backend).
Skipped if no g++ is available."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "cpp"
BIN = CPP / "pic_mcc"

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(shutil.which("g++") is None, reason="no g++")]


@pytest.fixture(scope="module")
def cpp_bin():
    if not BIN.exists() or BIN.stat().st_mtime < (CPP / "pic_mcc.cpp").stat().st_mtime:
        subprocess.run(["make", "-C", str(CPP)], check=True)
    return BIN


def test_cpp_build_and_short_run(cpp_bin, tmp_path):
    subprocess.run([str(cpp_bin), "cpp_test", str(tmp_path)], check=True,
                   capture_output=True, timeout=600)
    summary = json.loads((tmp_path / "cpp_test.json").read_text())
    assert summary["n_steps"] == 8000
    assert summary["n_emit_total"] > 0  # FN emission happened
    assert (tmp_path / "cpp_test.csv").exists()


def test_cpp_vacuum_matches_relativistic_scl(cpp_bin, tmp_path):
    from picmcc import physics as ph

    subprocess.run([str(cpp_bin), "vacuum_cpp", str(tmp_path)], check=True,
                   capture_output=True, timeout=900)
    import csv

    rows = list(csv.DictReader(open(tmp_path / "vacuum_cpp.csv")))
    t = np.array([float(r["t"]) for r in rows])
    J = np.array([float(r["J_rs"]) for r in rows])
    m = t > 0.85 * t[-1]
    J_scl = ph.relativistic_scl(600e3, 0.01)
    assert J[m].mean() == pytest.approx(J_scl, rel=0.10)


def test_cpp_estimate_mode(cpp_bin, tmp_path):
    out = subprocess.run([str(cpp_bin), "paper_full", str(tmp_path), "--estimate"],
                         check=True, capture_output=True, text=True, timeout=300)
    assert "estimate" in out.stdout and "1001800" in out.stdout
