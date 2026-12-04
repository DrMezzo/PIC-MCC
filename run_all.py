"""Run several simulation cases in parallel: one process per case (uses all CPU cores).

Usage:
    python3 run_all.py                          # default cases, in parallel
    python3 run_all.py paper_full               # a single (big) case
    python3 run_all.py reduced reduced_nocoulomb
"""
import multiprocessing as mp
import sys

from configs import CONFIGS
from run_case import main as run_one

DEFAULT_CASES = ["vacuum", "reduced", "reduced_nocoulomb", "reduced_spikes"]

if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a in CONFIGS] or DEFAULT_CASES
    nproc = min(len(names), mp.cpu_count())
    print(f"Running {len(names)} case(s) on {nproc} process(es): {names}", flush=True)
    with mp.Pool(nproc) as pool:
        pool.map(run_one, names)
    print("All done. Results in results/*.npz (+ .json summaries).")
