"""Plot the simulation results cached in results/ (equivalents of the paper's figures).

Outputs PNGs to figures/:
  fig1_voltage_pulse.png   V(t)                        (paper Fig. 2)
  fig2_plasma_front.png    x_front(t) + linear fits    (paper Fig. 6)
  fig3_current.png         J(t) vs SCL(d) and SCL(d_eff)  (paper Fig. 7)
  fig4_profiles.png        n_e, n_i, phi near cathode at several times (paper Fig. 4)
  fig5_temperatures.png    Te, Ti vs t, with/without Coulomb (paper Sec. III.E)
  fig6_spikes.png          J(t) for n_NL = 2e23 vs 5e23 (paper Fig. 9)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

from picmcc import physics as ph

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)


def load(name):
    z = np.load(RESULTS / f"{name}.npz", allow_pickle=True)
    diag = {k[len("diag_"):]: z[k] for k in z.files if k.startswith("diag_")}
    snaps = {k[len("snaps_"):]: z[k] for k in z.files if k.startswith("snaps_")}
    cfg = json.loads(str(z["cfg_json"]))
    summary = json.loads(str(z["summary_json"]))
    return diag, snaps, cfg, summary


def smooth(y, ns=2e-9, dt=None):
    n = max(1, int(ns / dt))
    return uniform_filter1d(y, size=n, mode="nearest")


# ---------------------------------------------------------------- Fig. 2: voltage pulse
d, s, cfg, summ = load("reduced")
t = d["t"]
plt.figure(figsize=(7, 4))
plt.plot(t * 1e9, d["V"] / 1e3, "k", lw=2, label="V(t) appliqué")
plt.axhline(600, color="gray", ls=":")
plt.xlabel("t (ns)")
plt.ylabel("V (kV)")
plt.title("Impulsion de tension (Fig. 2 de l'article)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(FIGS / "fig1_voltage_pulse.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- Fig. 6: plasma front
d2, _, _, s2 = load("reduced_nocoulomb")
plt.figure(figsize=(7, 4.5))
for (dd, ss, name, color) in ((d, summ, "avec Coulomb", "tab:blue"),
                              (d2, s2, "sans Coulomb", "tab:red")):
    tt = dd["t"] * 1e9
    fr = dd["front"] * 1e3  # mm
    plt.plot(tt, fr, ".", ms=3, color=color, alpha=0.6, label=f"front mesuré ({name})")
    m = (dd["t"] >= 20e-9) & (dd["front"] > 1e-4)
    if m.sum() > 5:
        p = np.polyfit(dd["t"][m], dd["front"][m], 1)
        plt.plot(dd["t"][m] * 1e9, np.polyval(p, dd["t"][m]) * 1e3, color=color, lw=2,
                 label=f"fit linéaire: {p[0]/1e4:.2f} cm/µs (article: "
                       f"{1.83 if 'Coulomb' in name else 0.96} cm/µs)")
plt.xlabel("t (ns)")
plt.ylabel("position du front x (mm)")
plt.title("Expansion du front de plasma (Fig. 6 de l'article, seuil n_i > 1e15 m$^{-3}$)")
plt.grid(alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIGS / "fig2_plasma_front.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- Fig. 7: current vs SCL
plt.figure(figsize=(7.5, 5))
dt_diag = t[1] - t[0]
J_s = smooth(d["J_rs"], 2e-9, dt_diag)
plt.plot(t * 1e9, J_s / 1e6, "k", lw=1.5, label="PIC-MCC (lissé 2 ns)")
d_eff = np.maximum(cfg["d"] - d["front"], 1e-4)
J_scl_deff = np.array([ph.relativistic_scl(d["V"][i], d_eff[i]) for i in range(len(t))])
J_scl_fix = np.array([ph.relativistic_scl(d["V"][i], cfg["d"]) for i in range(len(t))])
plt.plot(t * 1e9, J_scl_deff / 1e6, "b--", lw=1.5, label="SCL relativiste, d_eff = d − x_front")
plt.plot(t * 1e9, J_scl_fix / 1e6, "g:", lw=1.5, label="SCL relativiste, d = 1 cm fixe")
plt.xlabel("t (ns)")
plt.ylabel("J (MA/m²)")
plt.title("Courant extrait vs théorie SCL (Fig. 7 de l'article)")
plt.grid(alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIGS / "fig3_current.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- Fig. 4: profiles near cathode
dx = cfg["d"] / cfg["nx"]
xs = np.arange(len(s["phi"][0])) * 4 * dx * 1e6  # µm (snapshots stored every 4th node)
times_wanted = [25e-9, 50e-9]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
for ax, tw in zip(axes, times_wanted):
    i = int(np.argmin(np.abs(s["t"] - tw)))
    ne, ni, phi = s["n_e"][i], s["n_i"][i], s["phi"][i]
    ax2 = ax.twinx()
    ax.semilogy(xs, np.maximum(ni, 1e10), "b", label="n_i")
    ax.semilogy(xs, np.maximum(ne, 1e10), "r", label="n_e")
    ax2.plot(xs, phi, "k", label="φ (V)")
    ax.set_xlim(0, 1500)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("n (m$^{-3}$)")
    ax2.set_ylabel("φ (V)", color="k")
    ax.set_title(f"t = {s['t'][i]*1e9:.0f} ns")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
fig.suptitle("Profils près de la cathode (Fig. 4 de l'article)")
fig.tight_layout()
fig.savefig(FIGS / "fig4_profiles.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- Fig. III.E: temperatures
plt.figure(figsize=(7, 4.5))
for (dd, ss, name, color) in ((d, summ, "avec Coulomb", "tab:blue"),
                              (d2, s2, "sans Coulomb", "tab:red")):
    plt.plot(dd["t"] * 1e9, dd["Te_avg"], color=color, lw=1.5, label=f"Te ({name})")
    plt.plot(dd["t"] * 1e9, dd["Ti_avg"], color=color, lw=1.5, ls="--", label=f"Ti ({name})")
plt.axhline(3.53, color="tab:blue", ls=":", lw=1)
plt.axhline(2.12, color="tab:red", ls=":", lw=1)
plt.text(1, 3.6, "article: Te=3,53 eV (Coulomb)", fontsize=7, color="tab:blue")
plt.text(1, 2.2, "article: Te=2,12 eV (sans Coulomb)", fontsize=7, color="tab:red")
plt.xlabel("t (ns)")
plt.ylabel("T (eV)")
plt.title("Températures dans la couche quasi-neutre (Sec. III.E)")
plt.grid(alpha=0.3)
plt.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.savefig(FIGS / "fig5_temperatures.png", dpi=150)
plt.close()

# ---------------------------------------------------------------- Fig. 9: current spikes
d3, _, _, s3 = load("reduced_spikes")
plt.figure(figsize=(7.5, 5))
plt.plot(d["t"] * 1e9, smooth(d["J_rs"], 1e-9, dt_diag) / 1e6, "k", lw=1.2,
         label="n_NL = 5e23 m$^{-3}$ (baseline)")
plt.plot(d3["t"] * 1e9, smooth(d3["J_rs"], 1e-9, dt_diag) / 1e6, "r", lw=1.2,
         label="n_NL = 2e23 m$^{-3}$ (Sec. IV)")
plt.plot(t * 1e9, J_scl_fix / 1e6, "g:", lw=1.5, label="SCL relativiste, d = 1 cm")
plt.xlabel("t (ns)")
plt.ylabel("J (MA/m²)")
plt.title(f"Pics de courant (Fig. 9 de l'article) — pic/base = {s3['spike_ratio_flat']:.2f}×")
plt.grid(alpha=0.3)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIGS / "fig6_spikes.png", dpi=150)
plt.close()

print("Figures written to", FIGS)
for f in sorted(FIGS.glob("*.png")):
    print(" ", f.name, f.stat().st_size // 1024, "KB")
