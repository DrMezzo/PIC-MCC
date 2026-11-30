"""1D electrostatic relativistic PIC-MCC solver (1D in space, 3D in velocity).

Model of Sharma, Yamashita & Hara, J. Appl. Phys. 138, 053303 (2025):
  - leapfrog relativistic pusher, Eqs. (1)-(2)
  - 1D Poisson with Dirichlet BCs (phi=0 cathode, phi=V_d anode), CIC deposition
  - Fowler-Nordheim emission at the cathode, Eq. (3)
  - null-collision MCC for electron-neutral collisions in the neutral layer
  - grid-based Langevin method for e-e and e-i Coulomb collisions, Eqs. (13)-(15)
"""
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import uniform_filter1d

from .constants import C_LIGHT, E_CHARGE, EPS0, EV, K_B, M_E, M_P, PI
from . import physics as ph
from . import kernels


@dataclass
class Config:
    # geometry / numerics
    d: float = 0.01            # AK gap [m] (Table I: 1 cm)
    nx: int = 3600             # number of cells
    dt: float = 5e-13          # time step [s] (Table I: 0.1667 ps)
    t_end: float = 60e-9       # simulation end [s] (paper: 167 ns)
    W: float = 3.3e12          # macroparticle weight (Table I: 8.34e10)
    area: float = 1.0          # effective electrode area [m^2]
    # cathode emission (Table I)
    beta: float = 500.0        # field enhancement
    phi_w: float = 4.5         # work function [eV] (carbon velvet)
    t_emit_eV: float = 0.5     # injected electron energy [eV]
    # neutral layer (Table I)
    n_nl: float = 5.0e23       # H density [m^-3]
    d_nl: float = 1.0e-4       # thickness [m]
    # physics switches
    mcc: bool = True
    coulomb: bool = True
    # pulse (Fig. 2)
    v_max: float = 600e3
    t_ramp: float = 19.5e-9
    t_flat_end: float = 58.01e-9
    t_off: float = 96.85e-9
    # diagnostics
    diag_every: int = 200
    snap_every: int = 4000
    seed: int = 1
    workers: int = 0           # 0 = auto: min(8, cpu_count) threads for the particle loops
    backend: str = "numpy"     # "numpy" (reference) or "numba" (jitted prange kernels)


class PICMCC1D:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.dx = cfg.d / cfg.nx
        self.x_nodes = np.arange(cfg.nx + 1) * self.dx
        # tridiagonal Poisson matrix (constant): -phi_{j-1} + 2 phi_j - phi_{j+1} = dx^2 rho/eps0
        n = cfg.nx - 1
        self.ab = np.zeros((3, n))
        self.ab[0, 1:] = -1.0
        self.ab[1, :] = 2.0
        self.ab[2, :-1] = -1.0
        # particles: electrons (e) and ions (i)
        self.pe = self._empty_species()
        self.pi = self._empty_species()
        self.emit_acc = 0.0
        self._anode_flux = 0
        self.t = 0.0
        self.n_steps = 0
        self.n_emit_total = 0
        self.n_abs_anode_e = 0
        self.n_abs_cathode = 0
        # diagnostics
        self.diag = {k: [] for k in ("t", "V", "J_rs", "J_anode", "front", "n_max",
                                     "Te_avg", "Ti_avg", "n_emit", "n_e_tot", "n_i_tot")}
        self.snaps = {"t": [], "phi": [], "n_e": [], "n_i": []}

    @staticmethod
    def _empty_species():
        return {k: np.empty(0) for k in ("x", "ux", "uy", "uz")}

    # ------------------------------------------------------------ helpers
    def _cell_of(self, x):
        return np.clip(np.floor(x / self.dx).astype(int), 0, self.cfg.nx)

    def _deposit(self, p, q):
        """CIC charge deposition onto nodes; returns rho [C/m^3] (area = 1)."""
        if len(p["x"]) == 0:
            return np.zeros(self.cfg.nx + 1)
        g = p["x"] / self.dx
        j = np.clip(np.floor(g).astype(int), 0, self.cfg.nx - 1)
        f = g - j
        w = q * self.cfg.W / self.dx
        rho = np.bincount(j, weights=w * (1.0 - f), minlength=self.cfg.nx + 1)
        rho += np.bincount(j + 1, weights=w * f, minlength=self.cfg.nx + 1)
        return rho

    def solve_fields(self, V):
        rho = self._deposit(self.pe, -E_CHARGE) + self._deposit(self.pi, E_CHARGE)
        b = self.dx ** 2 * rho[1:-1] / EPS0
        b[-1] += V  # phi_Nx = V (phi_0 = 0)
        phi = np.empty(self.cfg.nx + 1)
        phi[0] = 0.0
        phi[-1] = V
        phi[1:-1] = solve_banded((1, 1), self.ab, b)
        E = np.empty(self.cfg.nx + 1)
        E[0] = -(phi[1] - phi[0]) / self.dx
        E[-1] = -(phi[-1] - phi[-2]) / self.dx
        E[1:-1] = -(phi[2:] - phi[:-2]) / (2.0 * self.dx)
        return phi, E, rho

    def _interp(self, F, x):
        g = x / self.dx
        j = np.clip(np.floor(g).astype(int), 0, self.cfg.nx - 1)
        f = g - j
        return F[j] * (1.0 - f) + F[j + 1] * f

    # ------------------------------------------------------------ emission (Eq. 3)
    def emit(self, E_c, V):
        """Fowler-Nordheim emission at the cathode.

        The emitted current density is capped at 10x the relativistic SCL value:
        in this regime J_FN >> J_SCL, so the diode is SCL-limited and the cap only
        prevents the explicit-emission numerical overshoot during the ramp-up.
        """
        cfg = self.cfg
        J = ph.fowler_nordheim(E_c, cfg.beta, cfg.phi_w)
        J_cap = 10.0 * ph.relativistic_scl(V, cfg.d)
        J = min(J, J_cap)
        n = J * cfg.area * cfg.dt / (E_CHARGE * cfg.W)
        n = min(n, 10000.0)
        self.emit_acc += n
        n_emit = int(self.emit_acc)
        if self.rng.random() < self.emit_acc - n_emit:
            n_emit += 1
        self.emit_acc -= n_emit
        if n_emit <= 0:
            return 0.0
        k = n_emit
        x = np.full(k, 0.5 * self.dx)
        eps = cfg.t_emit_eV
        dirs = np.zeros((k, 3))
        dirs[:, 0] = 1.0
        u = ph.u_from_energy_dir(np.full(k, eps), dirs)
        self._append(self.pe, x, u[:, 0], u[:, 1], u[:, 2])
        self.n_emit_total += k
        return J

    def _append(self, p, x, ux, uy, uz):
        p["x"] = np.concatenate([p["x"], x])
        p["ux"] = np.concatenate([p["ux"], ux])
        p["uy"] = np.concatenate([p["uy"], uy])
        p["uz"] = np.concatenate([p["uz"], uz])

    # ------------------------------------------------------------ multi-thread helpers
    def _nworkers(self):
        w = self.cfg.workers or min(8, os.cpu_count() or 1)
        return max(1, int(w))

    def _map_chunks(self, n, fn, min_chunk=20000):
        """Apply fn(slice) over n particles, in parallel threads when workers > 1.

        numpy releases the GIL during array operations, so chunking the particle
        loops across threads speeds them up on multi-core machines. All random
        draws stay in the main thread, so results are identical for any worker
        count (deterministic).
        """
        w = self._nworkers()
        if w == 1 or n < min_chunk:
            fn(slice(0, n))
            return
        nch = min(w, max(1, n // min_chunk))
        bounds = np.linspace(0, n, nch + 1).astype(int)
        slices = [slice(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]
        with ThreadPoolExecutor(w) as ex:
            list(ex.map(fn, slices))

    # ------------------------------------------------------------ push (Eqs. 1-2)
    def push(self, E, q_over_m, q):
        p = self.pe if q < 0 else self.pi
        n = len(p["x"])
        if n == 0:
            return 0, 0
        dt = self.cfg.dt

        if self.cfg.backend == "numba":
            kernels.push_kernel(p["x"], p["ux"], p["uy"], p["uz"], E, self.dx,
                                self.cfg.nx, q_over_m * dt, dt)
        else:
            def work(sl):
                E_p = self._interp(E, p["x"][sl])
                p["ux"][sl] = p["ux"][sl] + q_over_m * E_p * dt
                vx, _, _ = ph.v_from_u(p["ux"][sl], p["uy"][sl], p["uz"][sl])
                p["x"][sl] = p["x"][sl] + vx * dt

            self._map_chunks(n, work)
        alive = (p["x"] >= 0.0) & (p["x"] < self.cfg.d)
        n_cath = int(np.sum(p["x"] < 0.0))
        n_anode = int(np.sum(p["x"] >= self.cfg.d)) if q < 0 else 0
        if not np.all(alive):
            for k in ("x", "ux", "uy", "uz"):
                p[k] = p[k][alive]
        return n_cath, n_anode

    # ------------------------------------------------------------ MCC (null collision)
    def mcc(self):
        cfg = self.cfg
        if not cfg.mcc or cfg.n_nl <= 0.0:
            return
        p = self.pe
        idx = np.nonzero(p["x"] < cfg.d_nl)[0]
        if len(idx) == 0:
            return
        eps = ph.energy_eV_from_u(p["ux"][idx], p["uy"][idx], p["uz"][idx])
        v = np.minimum(np.sqrt(2.0 * np.maximum(eps, 0.0) * EV / M_E), 0.999 * C_LIGHT)
        nu_max = cfg.n_nl * ph.SIG_MAX * v
        P = 1.0 - np.exp(-nu_max * cfg.dt)
        coll = self.rng.random(len(idx)) < P
        ci = idx[coll]
        if len(ci) == 0:
            return
        eps_c = eps[coll]
        s_el = ph.sigma_elastic(eps_c)
        s_2 = ph.sigma_exc2(eps_c)
        s_3 = ph.sigma_exc3(eps_c)
        s_i = ph.sigma_ion(eps_c)
        cum = np.cumsum(np.stack([s_el, s_2, s_3, s_i]), axis=0)
        r = self.rng.random(len(ci)) * ph.SIG_MAX
        chan = (cum <= r[None, :]).sum(axis=0)  # 0 elastic, 1 exc2, 2 exc3, 3 ion, 4 null
        active = chan < 4
        ca = ci[active]
        ch = chan[active]
        eps_a = eps_c[active]
        dirs = self._isotropic(len(ca))
        new_eps = eps_a.copy()
        new_eps[ch == 1] -= ph.E_EXC2
        new_eps[ch == 2] -= ph.E_EXC3
        new_eps[ch == 3] -= ph.E_ION + 2.0  # ionization + ejected secondary electron
        bad = new_eps < 0.05
        new_eps[bad] = eps_a[bad]
        u = ph.u_from_energy_dir(new_eps, dirs)
        p["ux"][ca] = u[:, 0]
        p["uy"][ca] = u[:, 1]
        p["uz"][ca] = u[:, 2]
        ion_m = ch == 3
        if np.any(ion_m):
            xi = p["x"][ca[ion_m]]
            k = len(xi)
            self._append(self.pi, xi, np.zeros(k), np.zeros(k), np.zeros(k))
            u2 = ph.u_from_energy_dir(np.full(k, 2.0), self._isotropic(k))
            self._append(self.pe, xi, u2[:, 0], u2[:, 1], u2[:, 2])

    def _isotropic(self, n):
        ct = 2.0 * self.rng.random(n) - 1.0
        st = np.sqrt(1.0 - ct * ct)
        phi = 2.0 * PI * self.rng.random(n)
        return np.stack([st * np.cos(phi), st * np.sin(phi), ct], axis=1)

    # ------------------------------------------------------------ Coulomb (Langevin, grid-based)
    def _cell_moments(self, p, m):
        nx = self.cfg.nx
        if len(p["x"]) == 0:
            z = np.zeros(nx + 1)
            return z, np.zeros((nx + 1, 3)), np.zeros(nx + 1)
        cell = self._cell_of(p["x"])
        vx, vy, vz = ph.v_from_u(p["ux"], p["uy"], p["uz"])
        cnt = np.bincount(cell, minlength=nx + 1).astype(float)
        n_c = cnt * self.cfg.W / self.dx
        sx = np.bincount(cell, weights=vx, minlength=nx + 1)
        sy = np.bincount(cell, weights=vy, minlength=nx + 1)
        sz = np.bincount(cell, weights=vz, minlength=nx + 1)
        s2 = np.bincount(cell, weights=vx * vx + vy * vy + vz * vz, minlength=nx + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            u_c = np.stack([sx / cnt, sy / cnt, sz / cnt], axis=1)
            var = np.maximum(s2 / cnt - (u_c ** 2).sum(axis=1), 0.0)
        u_c[cnt == 0] = 0.0
        var = np.where(cnt > 0, var, 0.0)  # (3/2) k_B T = m <|v-u|^2>/2 -> T_eV = m var/(3 e)
        T_eV = m * var / (3.0 * EV)
        return n_c, u_c, T_eV

    def coulomb(self):
        cfg = self.cfg
        if not cfg.coulomb:
            return
        p = self.pe
        if len(p["x"]) == 0:
            return
        n_e_c, u_e_c, Te_c = self._cell_moments(self.pe, M_E)
        n_i_c, u_i_c, Ti_c = self._cell_moments(self.pi, M_P)
        cell = self._cell_of(p["x"])
        vx, vy, vz = ph.v_from_u(p["ux"], p["uy"], p["uz"])
        ne = n_e_c[cell]
        Te = Te_c[cell]
        with np.errstate(invalid="ignore", divide="ignore"):
            ld = np.sqrt(EPS0 * np.maximum(Te, 1e-6) * EV / (np.maximum(ne, 1e-30) * E_CHARGE ** 2))
            lnL = np.log(12.0 * PI * np.maximum(ne, 1e-30) * ld ** 3)
        lnL = np.where((ne > 1e10) & (Te > 1e-6), lnL, 10.0)
        lnL = np.nan_to_num(np.clip(lnL, 2.0, 25.0), nan=10.0)
        n = len(p["x"])
        if cfg.backend == "numba":
            nf = np.zeros((n, 2))
            cfall = np.zeros((n, 2))
            ufx = np.zeros((n, 2))
            ufy = np.zeros((n, 2))
            ufz = np.zeros((n, 2))
            CF = np.zeros((n, 2))
            CD = np.zeros((n, 2))
            for sp, (n_f_c, u_f_c, T_f_c, m_f, mu) in enumerate((
                (n_i_c, u_i_c, Ti_c, M_P, M_E * M_P / (M_E + M_P)),
                (n_e_c, u_e_c, Te_c, M_E, M_E / 2.0),
            )):
                nfc = n_f_c[cell]
                nf[:, sp] = np.where(nfc > 1e8, nfc, 0.0)
                cfall[:, sp] = np.maximum(np.sqrt(2.0 * np.nan_to_num(np.maximum(T_f_c[cell], 1e-6),
                                                                      nan=1e-6) * EV / m_f), 1.0)
                ufx[:, sp] = u_f_c[cell, 0]
                ufy[:, sp] = u_f_c[cell, 1]
                ufz[:, sp] = u_f_c[cell, 2]
                CF[:, sp] = nf[:, sp] * E_CHARGE ** 4 * lnL / (EPS0 ** 2 * M_E * mu)
                CD[:, sp] = CF[:, sp] * mu / M_E
            # random draws stay in the main thread: deterministic for any core count
            r1 = np.maximum(self.rng.random((n, 2)), 1e-12)
            r2 = self.rng.random((n, 2))
            r3 = np.maximum(self.rng.random((n, 2)), 1e-12)
            r4 = self.rng.random((n, 2))
            kernels.coulomb_kernel(p["ux"], p["uy"], p["uz"], nf, cfall, ufx, ufy, ufz,
                                   CF, CD, r1, r2, r3, r4, cfg.dt)
            return
        dvx = np.zeros(n)
        dvy = np.zeros(n)
        dvz = np.zeros(n)
        for n_f_c, u_f_c, T_f_c, m_f, mu in (
            (n_i_c, u_i_c, Ti_c, M_P, M_E * M_P / (M_E + M_P)),
            (n_e_c, u_e_c, Te_c, M_E, M_E / 2.0),
        ):
            n_f = n_f_c[cell]
            valid = n_f > 1e8
            if not np.any(valid):
                continue
            c_f = np.sqrt(2.0 * np.nan_to_num(np.maximum(T_f_c[cell], 1e-6), nan=1e-6) * EV / m_f)
            c_f = np.maximum(c_f, 1.0)
            uf = u_f_c[cell]
            wx = vx - uf[:, 0]
            wy = vy - uf[:, 1]
            wz = vz - uf[:, 2]
            w = np.sqrt(wx * wx + wy * wy + wz * wz)
            C_F = n_f * E_CHARGE ** 4 * lnL / (EPS0 ** 2 * M_E * mu)
            C_D = C_F * mu / M_E
            # random draws stay in the main thread: deterministic for any worker count
            r1 = np.maximum(self.rng.random(n), 1e-12)
            r2 = self.rng.random(n)
            r3 = np.maximum(self.rng.random(n), 1e-12)
            r4 = self.rng.random(n)

            def work(sl, w=w, c_f=c_f, C_F=C_F, C_D=C_D, wx=wx, wy=wy, wz=wz,
                     r1=r1, r2=r2, r3=r3, r4=r4):
                Fpp, DZ, DX = ph.langevin_coeffs(w[sl], c_f[sl], C_F[sl], C_D[sl])
                w_safe = np.maximum(w[sl], 1e-30)
                dvx[sl] += np.where(w[sl] > 0, Fpp * wx[sl] / w_safe, 0.0) * cfg.dt
                dvy[sl] += np.where(w[sl] > 0, Fpp * wy[sl] / w_safe, 0.0) * cfg.dt
                dvz[sl] += np.where(w[sl] > 0, Fpp * wz[sl] / w_safe, 0.0) * cfg.dt
                QX = np.sqrt(-2.0 * DX * cfg.dt * np.log(r1[sl])) * np.cos(2 * PI * r2[sl])
                QY = np.sqrt(-2.0 * DX * cfg.dt * np.log(r1[sl])) * np.sin(2 * PI * r2[sl])
                QZ = np.sqrt(-2.0 * DZ * cfg.dt * np.log(r3[sl])) * np.cos(2 * PI * r4[sl])
                A = ph.rotation_matrices(wx[sl], wy[sl], wz[sl])
                Q = np.einsum("nij,nj->ni", A, np.stack([QX, QY, QZ], axis=1))
                dvx[sl] += Q[:, 0]
                dvy[sl] += Q[:, 1]
                dvz[sl] += Q[:, 2]

            self._map_chunks(n, work)
        nvx = np.where(np.isfinite(dvx), vx + dvx, vx)
        nvy = np.where(np.isfinite(dvy), vy + dvy, vy)
        nvz = np.where(np.isfinite(dvz), vz + dvz, vz)
        v2 = (nvx * nvx + nvy * nvy + nvz * nvz) / C_LIGHT ** 2
        over = v2 > 0.999
        if np.any(over):
            s = np.sqrt(0.999 / v2[over])
            nvx[over] *= s
            nvy[over] *= s
            nvz[over] *= s
        ux, uy, uz = ph.u_from_v(nvx, nvy, nvz)
        p["ux"] = ux
        p["uy"] = uy
        p["uz"] = uz

    # ------------------------------------------------------------ diagnostics
    def diagnostics(self, V, J_fn):
        nx = self.cfg.nx
        n_i = np.bincount(self._cell_of(self.pi["x"]), minlength=nx + 1) * self.cfg.W / self.dx \
            if len(self.pi["x"]) else np.zeros(nx + 1)
        n_i_s = uniform_filter1d(n_i, size=5, mode="nearest")
        above = np.nonzero(n_i_s > 1e15)[0]  # plasma front threshold, Sec. III.C
        front = self.x_nodes[above[-1]] if len(above) else 0.0
        J_rs = 0.0
        if len(self.pe["x"]):
            vx_e, _, _ = ph.v_from_u(self.pe["ux"], self.pe["uy"], self.pe["uz"])
            J_rs += float(np.sum(E_CHARGE * self.cfg.W * vx_e)) / self.cfg.d / self.cfg.area
        if len(self.pi["x"]):
            vx_i, _, _ = ph.v_from_u(self.pi["ux"], self.pi["uy"], self.pi["uz"])
            J_rs -= float(np.sum(E_CHARGE * self.cfg.W * vx_i)) / self.cfg.d / self.cfg.area
        J_anode = E_CHARGE * self.cfg.W * self._anode_flux / (self.cfg.dt * self.cfg.area)
        n_e_c, _, Te_c = self._cell_moments(self.pe, M_E)
        _, _, Ti_c = self._cell_moments(self.pi, M_P)
        plas = n_i_s > 1e19
        Te_avg = float(np.mean(Te_c[plas])) if np.any(plas) else 0.0
        Ti_avg = float(np.mean(Ti_c[plas])) if np.any(plas) else 0.0
        self.diag["t"].append(self.t)
        self.diag["V"].append(V)
        self.diag["J_rs"].append(J_rs)
        self.diag["J_anode"].append(J_anode)
        self.diag["front"].append(front)
        self.diag["n_max"].append(float(np.max(n_i_s)) if len(n_i_s) else 0.0)
        self.diag["Te_avg"].append(Te_avg)
        self.diag["Ti_avg"].append(Ti_avg)
        self.diag["n_emit"].append(J_fn)
        self.diag["n_e_tot"].append(len(self.pe["x"]))
        self.diag["n_i_tot"].append(len(self.pi["x"]))

    def snapshot(self, phi, rho):
        self.snaps["t"].append(self.t)
        self.snaps["phi"].append(phi[::4].copy())
        self.snaps["n_e"].append((np.bincount(self._cell_of(self.pe["x"]), minlength=self.cfg.nx + 1)
                                  * self.cfg.W / self.dx)[::4] if len(self.pe["x"]) else np.zeros(self.cfg.nx // 4 + 1))
        self.snaps["n_i"].append((np.bincount(self._cell_of(self.pi["x"]), minlength=self.cfg.nx + 1)
                                  * self.cfg.W / self.dx)[::4] if len(self.pi["x"]) else np.zeros(self.cfg.nx // 4 + 1))

    # ------------------------------------------------------------ main loop
    def step(self):
        cfg = self.cfg
        V = ph.pulse_voltage(self.t, cfg.v_max, cfg.t_ramp, cfg.t_flat_end, cfg.t_off)
        phi, E, rho = self.solve_fields(V)
        J_fn = self.emit(-E[0], V)  # cathode surface field magnitude |E_c|
        self._anode_flux = 0
        nc_e, na_e = self.push(E, -E_CHARGE / M_E, -E_CHARGE)
        nc_i, _ = self.push(E, E_CHARGE / M_P, E_CHARGE)
        self._anode_flux = na_e
        self.n_abs_anode_e += na_e
        self.n_abs_cathode += nc_e + nc_i
        self.mcc()
        self.coulomb()
        self.t += cfg.dt
        self.n_steps += 1
        if self.n_steps % cfg.diag_every == 0:
            self.diagnostics(V, J_fn)
        if self.n_steps % cfg.snap_every == 0:
            self.snapshot(phi, rho)

    def run(self, verbose=True):
        import time

        n_total = int(round(self.cfg.t_end / self.cfg.dt))
        t0 = time.time()
        for i in range(n_total):
            self.step()
            if verbose and (i + 1) % 20000 == 0:
                el = time.time() - t0
                ms = el / (i + 1) * 1e3
                eta = ms * 1e-3 * (n_total - i - 1)
                print(f"  step {i+1}/{n_total}  t={self.t*1e9:.2f} ns  "
                      f"Ne={len(self.pe['x'])} Ni={len(self.pi['x'])}  "
                      f"{ms:.2f} ms/pas  écoulé {el:.0f} s  ETA ~{eta/60:.1f} min", flush=True)
        self.wall_time_s = time.time() - t0
        return self.results()

    # ------------------------------------------------------------ results
    def results(self):
        cfg = self.cfg
        d = {k: np.array(v) for k, v in self.diag.items()}
        snaps = {k: np.array(v) for k, v in self.snaps.items()}
        t = d["t"]
        front = d["front"]
        # plasma expansion speed during pulse-on: linear fit of front(t), Sec. III.C
        mask = (t >= 20e-9) & (t <= min(cfg.t_off, cfg.t_end)) & (front > 1e-4)
        if np.sum(mask) > 5:
            slope = np.polyfit(t[mask], front[mask], 1)[0]
        else:
            slope = 0.0
        # current vs relativistic SCL with effective gap d_eff = d - front
        V = d["V"]
        d_eff = np.maximum(cfg.d - front, 1e-4)
        J_scl = np.array([ph.relativistic_scl(V[i], d_eff[i]) for i in range(len(t))])
        flat = (t >= 25e-9) & (t <= min(58e-9, cfg.t_end))
        J_rs_s = uniform_filter1d(d["J_rs"], size=max(1, int(2e-9 / (t[1] - t[0]))), mode="nearest") if len(t) > 1 else d["J_rs"]
        if np.any(flat & (J_scl > 0)):
            rel = np.abs(J_rs_s[flat] - J_scl[flat]) / J_scl[flat]
            scl_err = float(np.mean(rel))
            spike_ratio = float(np.max(J_rs_s[flat]) / np.median(J_rs_s[flat])) if np.any(flat) else 1.0
        else:
            scl_err = float("nan")
            spike_ratio = 1.0
        summary = {
            "wall_time_s": float(getattr(self, "wall_time_s", float("nan"))),
            "ms_per_step": float(getattr(self, "wall_time_s", 0.0)) / max(self.n_steps, 1) * 1e3,
            "expansion_speed_m_s": float(slope),
            "expansion_speed_cm_us": float(slope) / 1e4,
            "scl_mean_rel_err_flat": scl_err,
            "spike_ratio_flat": spike_ratio,
            "Te_avg_flat": float(np.mean(d["Te_avg"][flat])) if np.any(flat) else 0.0,
            "Ti_avg_flat": float(np.mean(d["Ti_avg"][flat])) if np.any(flat) else 0.0,
            "n_max": float(np.max(d["n_max"])),
            "n_emit_total": int(self.n_emit_total),
            "n_abs_anode_e": int(self.n_abs_anode_e),
            "n_steps": int(self.n_steps),
        }
        return {"diag": d, "snaps": snaps, "summary": summary, "cfg": cfg.__dict__}


def run_config(cfg: Config, verbose=True):
    sim = PICMCC1D(cfg)
    return sim.run(verbose=verbose)
