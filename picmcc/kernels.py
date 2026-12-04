"""Numba-jitted hot kernels: relativistic push and grid-based Langevin Coulomb.

Both kernels are element-wise over particles and use prange, so they run in
parallel on all CPU cores (numba threading layer). Random numbers are
generated in the main thread and passed in, so results are deterministic.
Used when Config.backend == "numba"; the pure-numpy path remains the reference.
"""
import math

from numba import njit, prange

C_LIGHT = 299792458.0
PI = math.pi


@njit(parallel=True, cache=True)
def push_kernel(x, ux, uy, uz, E, dx, nx, qm_dt, dt):
    """Relativistic leapfrog push, Eqs. (1)-(2): u += qE dt/m ; x += v dt, v = u/gamma_u."""
    n = x.shape[0]
    c2 = C_LIGHT * C_LIGHT
    for i in prange(n):
        g = x[i] / dx
        j = int(g)
        if j < 0:
            j = 0
        elif j > nx - 1:
            j = nx - 1
        f = g - j
        ep = E[j] * (1.0 - f) + E[j + 1] * f
        ux[i] += qm_dt * ep
        s = ux[i] * ux[i] + uy[i] * uy[i] + uz[i] * uz[i]
        gu = math.sqrt(1.0 + s / c2)
        x[i] += (ux[i] / gu) * dt


@njit(parallel=True, cache=True)
def coulomb_kernel(ux, uy, uz, nf, cf, ufx, ufy, ufz, CF, CD, r1, r2, r3, r4, dt):
    """Langevin e-i + e-e Coulomb kick, Eqs. (13)-(15) + rotation (A1)-(A3).

    Per-electron field-particle data is precomputed on the numpy side and stacked
    as (n, 2) arrays (species 0 = ions, 1 = electrons); randoms r1..r4 likewise.
    Updates ux, uy, uz in place.
    """
    n = ux.shape[0]
    c2 = C_LIGHT * C_LIGHT
    inv_sqrt_pi = 1.0 / math.sqrt(PI)
    for i in prange(n):
        s = ux[i] * ux[i] + uy[i] * uy[i] + uz[i] * uz[i]
        g = math.sqrt(1.0 + s / c2)
        vx = ux[i] / g
        vy = uy[i] / g
        vz = uz[i] / g
        dvx = 0.0
        dvy = 0.0
        dvz = 0.0
        for sp in range(2):
            n_f = nf[i, sp]
            if n_f > 1e8:
                wx = vx - ufx[i, sp]
                wy = vy - ufy[i, sp]
                wz = vz - ufz[i, sp]
                w = math.sqrt(wx * wx + wy * wy + wz * wz)
                c_f = cf[i, sp]
                xx = w / c_f
                ex = math.exp(-xx * xx)
                er = math.erf(xx)
                B = er - 2.0 * inv_sqrt_pi * xx * ex
                C_F = CF[i, sp]
                C_D = CD[i, sp]
                if w > 1e-6 * c_f:
                    Fpp = -C_F / (4.0 * PI * w * w) * B
                    DZ = C_D / (4.0 * PI) * (c_f * c_f / (w * w * w)) * B
                    DX = C_D / (4.0 * PI) * (c_f * c_f / (w * w * w)) * (
                        (xx * xx - 0.5) * er + inv_sqrt_pi * xx * ex)
                else:
                    Fpp = 0.0
                    DZ = C_D / (3.0 * PI * math.sqrt(PI) * c_f)
                    DX = DZ
                if w > 0.0:
                    dvx += Fpp * wx / w * dt
                    dvy += Fpp * wy / w * dt
                    dvz += Fpp * wz / w * dt
                qx = math.sqrt(-2.0 * DX * dt * math.log(r1[i, sp])) * math.cos(2.0 * PI * r2[i, sp])
                qy = math.sqrt(-2.0 * DX * dt * math.log(r1[i, sp])) * math.sin(2.0 * PI * r2[i, sp])
                qz = math.sqrt(-2.0 * DZ * dt * math.log(r3[i, sp])) * math.cos(2.0 * PI * r4[i, sp])
                wp = math.sqrt(wx * wx + wy * wy)
                if w > 0.0:
                    sin_t = wp / w
                    cos_t = wz / w
                else:
                    sin_t = 0.0
                    cos_t = 1.0
                if wp > 0.0:
                    sin_p = wx / wp
                    cos_p = -wy / wp
                else:
                    sin_p = 0.0
                    cos_p = 1.0
                QX = cos_p * qx - cos_t * sin_p * qy + sin_t * sin_p * qz
                QY = sin_p * qx + cos_t * cos_p * qy - sin_t * cos_p * qz
                QZ = sin_t * qy + cos_t * qz
                dvx += QX
                dvy += QY
                dvz += QZ
        nvx = vx + dvx
        nvy = vy + dvy
        nvz = vz + dvz
        if nvx != nvx or nvy != nvy or nvz != nvz:  # NaN guard: keep old v
            nvx = vx
            nvy = vy
            nvz = vz
        v2 = (nvx * nvx + nvy * nvy + nvz * nvz) / c2
        if v2 > 0.999:
            sc = math.sqrt(0.999 / v2)
            nvx *= sc
            nvy *= sc
            nvz *= sc
            v2 = 0.999
        gu = 1.0 / math.sqrt(1.0 - v2 if v2 < 1.0 else 1e-12)
        ux[i] = gu * nvx
        uy[i] = gu * nvy
        uz[i] = gu * nvz
