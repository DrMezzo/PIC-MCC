"""Physics models of Sharma, Yamashita & Hara, J. Appl. Phys. 138, 053303 (2025).

Implements:
  - Fowler-Nordheim field emission, Eq. (3)
  - applied voltage pulse, Fig. 2
  - exact relativistic space-charge-limited (SCL) current (planar diode)
    and the paper's Eq. (17) for reference
  - electron-neutral cross sections for atomic hydrogen (elastic, excitation
    n=2 / n=3, ionization), Fig. 3 / Ref. 62 (Morgan/LXCat database)
  - Debye length, Coulomb logarithm, collision frequencies of Table II
  - grid-based Langevin Coulomb coefficients, Eqs. (13)-(15), and the
    collisional-frame rotation matrix, Appendix Eqs. (A1)-(A3)
  - relativistic kinematics helpers for the leapfrog pusher, Eqs. (1)-(2)
"""
import math

import numpy as np
from scipy.special import erf, hyp2f1

from .constants import (C_LIGHT, E_CHARGE, EPS0, EV, K_B, M_E, M_P, PI)

# ---------------------------------------------------------------- Fowler-Nordheim
# Eq. (3): A = e^2/(8 pi h) = 1.5414e-6 A eV / V^2, B = 8 pi sqrt(2 m_e)/(3 h e)
# = 6.8309e9 V m^-1 eV^-1.5 (work function in eV).
A_FN = 1.5414e-6
B_FN = 6.8309e9


def fowler_nordheim(E_c, beta, phi_w):
    """Fowler-Nordheim current density, Eq. (3).

    E_c [V/m] cathode surface field, beta field-enhancement, phi_w [eV].
    Returns J [A/m^2].
    """
    BE = beta * E_c
    if BE <= 0.0:
        return 0.0
    y = math.sqrt(E_CHARGE * BE / (4.0 * PI * EPS0)) / phi_w
    nu = 1.0 - y ** 1.69
    t = 1.0 + 0.1107 * y ** 1.33
    arg = -B_FN * nu * phi_w ** 1.5 / BE
    if arg < -700.0:
        return 0.0
    return A_FN * BE * BE / phi_w / (t * t) * math.exp(arg)


# ---------------------------------------------------------------- voltage pulse (Fig. 2)
def pulse_voltage(t, v_max=600e3, t_ramp=19.5e-9, t_flat_end=58.01e-9, t_off=96.85e-9):
    """Pulsed voltage waveform of Fig. 2: linear ramp 0->Vmax, flat-top, ramp down to 0."""
    if t <= 0.0:
        return 0.0
    if t < t_ramp:
        return v_max * t / t_ramp
    if t < t_flat_end:
        return v_max
    if t < t_off:
        return v_max * (t_off - t) / (t_off - t_flat_end)
    return 0.0


# ---------------------------------------------------------------- SCL current
def child_langmuir(V, d):
    """Non-relativistic Child-Langmuir current density [A/m^2]."""
    return (4.0 / 9.0) * EPS0 * math.sqrt(2.0 * E_CHARGE / M_E) * V ** 1.5 / d ** 2


def relativistic_scl(V, d):
    """Exact relativistic SCL current density of a planar diode (cold cathode).

    Solving Poisson's equation with relativistic kinematics gives
        d = sqrt(eps0 m c^3 / (2 e J)) * I(phi0),
        I = int_1^{1+phi0} (gamma^2 - 1)^(-1/4) dgamma
          = (2/3) t_a^(3/2) 2F1(1/4, 3/4; 7/4; -t_a^2),
    with phi0 = e V/(m c^2) and t_a^2 = 2 phi0 + phi0^2.
    Reduces to Child-Langmuir as V -> 0.
    """
    if V <= 0.0:
        return 0.0
    phi0 = E_CHARGE * V / (M_E * C_LIGHT ** 2)
    if phi0 < 1e-8:
        return child_langmuir(V, d)
    ta2 = 2.0 * phi0 + phi0 ** 2
    F = float(hyp2f1(0.5, 0.75, 1.75, -ta2))
    I = (2.0 / 3.0) * ta2 ** 0.75 * F
    return EPS0 * M_E * C_LIGHT ** 3 * I * I / (2.0 * E_CHARGE * d * d)


def relativistic_scl_numeric(V, d):
    """Same as relativistic_scl but with I(phi0) evaluated by quadrature (cross-check)."""
    from scipy.integrate import quad

    if V <= 0.0:
        return 0.0
    phi0 = E_CHARGE * V / (M_E * C_LIGHT ** 2)
    I, _ = quad(lambda g: (g * g - 1.0) ** -0.25, 1.0, 1.0 + phi0, epsabs=1e-14, limit=200)
    return EPS0 * M_E * C_LIGHT ** 3 * I * I / (2.0 * E_CHARGE * d * d)


def paper_eq17(V, d):
    """Eq. (17) of the paper, verbatim (hypergeometric form of the relativistic SCL)."""
    z = -V * E_CHARGE / (2.0 * M_E * C_LIGHT ** 2)
    F = float(hyp2f1(0.25, 0.75, 1.75, z))
    return (4.0 / 9.0) * EPS0 * math.sqrt(2.0 * E_CHARGE / M_E) * V ** 2 / d ** 2 * F * F


# ---------------------------------------------------------------- e-H cross sections (Fig. 3)
# Tabulated values (eV, m^2) for electron impact on ground-state atomic H,
# after the Morgan/LXCat database (Ref. 62): momentum-transfer elastic,
# excitation to n=2 (10.2 eV) and n=3 (12.09 eV), ionization (13.6 eV).
_E_TAB = np.array([0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0,
                   70.0, 100.0, 200.0, 500.0, 1000.0, 5000.0, 10000.0])
_SIG_EL = np.array([5.5e-20, 5.5e-20, 5.8e-20, 6.0e-20, 6.5e-20, 8.0e-20, 1.05e-19,
                    1.35e-19, 1.45e-19, 1.30e-19, 1.00e-19, 8.0e-20, 6.0e-20,
                    3.5e-20, 1.5e-20, 8.0e-21, 2.0e-21, 8.0e-22])
_E_EXC = np.array([10.2, 12.0, 15.0, 20.0, 30.0, 50.0, 70.0, 100.0, 200.0, 500.0, 1000.0, 10000.0])
_SIG_E2 = np.array([0.0, 1.0e-21, 4.0e-21, 7.0e-21, 1.0e-20, 9.0e-21, 7.0e-21, 5.0e-21,
                    3.0e-21, 1.5e-21, 8.0e-22, 1.0e-22])
_SIG_E3 = np.array([0.0, 6.0e-22, 2.5e-21, 4.5e-21, 6.5e-21, 5.5e-21, 4.5e-21, 3.2e-21,
                    1.8e-21, 9.0e-22, 5.0e-22, 6.0e-23])
_E_ION = np.array([13.6, 15.0, 20.0, 30.0, 50.0, 70.0, 100.0, 200.0, 500.0, 1000.0, 10000.0])
_SIG_IO = np.array([0.0, 5.0e-22, 2.5e-21, 4.5e-21, 6.0e-21, 6.7e-21, 6.3e-21,
                    4.5e-21, 2.5e-21, 1.2e-21, 1.0e-22])

E_EXC2 = 10.2    # eV, excitation n=2 threshold
E_EXC3 = 12.09   # eV, excitation n=3 threshold
E_ION = 13.6     # eV, ionization threshold
SIG_MAX = 2.0e-19  # null-collision upper bound [m^2], exceeds all sigma


def _interp_log(E, Etab, Stab):
    E = np.asarray(E, dtype=float)
    out = np.zeros_like(E)
    pos = E > 0
    out[pos] = np.exp(np.interp(np.log(E[pos]), np.log(Etab), np.log(np.maximum(Stab, 1e-30))))
    return out


def sigma_elastic(E_eV):
    return _interp_log(E_eV, _E_TAB, _SIG_EL)


def sigma_exc2(E_eV):
    E = np.asarray(E_eV, dtype=float)
    return np.where(E >= E_EXC2, _interp_log(np.maximum(E, E_EXC2), _E_EXC, _SIG_E2), 0.0)


def sigma_exc3(E_eV):
    E = np.asarray(E_eV, dtype=float)
    return np.where(E >= E_EXC3, _interp_log(np.maximum(E, E_EXC3), _E_EXC, _SIG_E3), 0.0)


def sigma_ion(E_eV):
    E = np.asarray(E_eV, dtype=float)
    return np.where(E >= E_ION, _interp_log(np.maximum(E, E_ION), _E_ION, _SIG_IO), 0.0)


def sigma_total(E_eV):
    return sigma_elastic(E_eV) + sigma_exc2(E_eV) + sigma_exc3(E_eV) + sigma_ion(E_eV)


def rate_coefficient(sig_fun, Te_eV, thr_eV, e_max=5000.0):
    """Maxwellian rate coefficient <sigma v> [m^3/s] at electron temperature Te_eV."""
    from scipy.integrate import quad

    kT = Te_eV

    def integrand(eps):
        v = math.sqrt(2.0 * eps * EV / M_E)  # non-relativistic, as in the paper
        f = 2.0 / math.sqrt(PI) * math.sqrt(eps / kT) * math.exp(-eps / kT) / kT
        return float(sig_fun(eps)) * v * f

    val, _ = quad(integrand, thr_eV, e_max, epsabs=0.0, epsrel=1e-6, limit=200)
    return val


def ionization_rate_coeff(Te_eV):
    return rate_coefficient(sigma_ion, Te_eV, E_ION)


# ---------------------------------------------------------------- Debye / Coulomb log / Table II
def debye_length(n, T_eV):
    """Electron Debye length [m] for density n [m^-3], temperature T_eV [eV]."""
    return math.sqrt(EPS0 * T_eV * EV / (n * E_CHARGE ** 2))


def coulomb_log(n, T_eV):
    """ln Lambda = ln(12 pi n lambda_D^3), as used in the paper."""
    ld = debye_length(n, T_eV)
    return math.log(12.0 * PI * n * ld ** 3)


def nu_ei(n_i, lnL, T_e_eV):
    return 2.906e-12 * n_i * lnL * T_e_eV ** -1.5


def nu_ee(n_e, lnL, T_e_eV):
    return 2.055e-12 * n_e * lnL * T_e_eV ** -1.5


def nu_ie(n_e, n_i, lnL, T_e_eV):
    return 5.446e-4 * (n_e / n_i) * nu_ei(n_i, lnL, T_e_eV)


def nu_ii(n_i, lnL_i, T_i_eV):
    return 4.796e-14 * n_i * lnL_i * T_i_eV ** -1.5


def nu_en(n_n, sigma, T_e_eV):
    v = math.sqrt(2.0 * T_e_eV * EV / M_E)  # most probable speed, as in Table II
    return n_n * sigma * v


# ---------------------------------------------------------------- Langevin Coulomb, Eqs. (13)-(15)
def langevin_coeffs(w, c, C_F, C_D):
    """Drag F''(w) [m/s^2] and diffusion coefficients D_Z'', D_X'' [m^2/s^3].

    w: relative speed array [m/s], c: field-particle thermal speed [m/s]
    (scalar or array), C_F, C_D as defined below Eqs. (7)/(10).
    """
    w = np.asarray(w, dtype=float)
    c = np.broadcast_to(np.asarray(c, dtype=float), w.shape)
    x = np.divide(w, c, out=np.zeros_like(w), where=c > 0)
    ex = np.exp(-x * x)
    erf_x = erf(x)
    B = erf_x - 2.0 / math.sqrt(PI) * x * ex
    w_safe = np.maximum(w, 1e-30)
    Fpp = np.where(w > 0, -C_F / (4.0 * PI * w_safe ** 2) * B, 0.0)
    D0 = C_D / (3.0 * PI ** 1.5 * np.maximum(c, 1e-30))
    DZ = np.where(w > 1e-6 * c, C_D / (4.0 * PI) * (c ** 2 / w_safe ** 3) * B, D0)
    DX = np.where(w > 1e-6 * c,
                  C_D / (4.0 * PI) * (c ** 2 / w_safe ** 3)
                  * ((x * x - 0.5) * erf_x + (1.0 / math.sqrt(PI)) * x * ex),
                  D0)
    return Fpp, DZ, DX


def rotation_matrices(wx, wy, wz):
    """Transformation matrix A~(w), Appendix Eqs. (A1)-(A3): (N,3,3)."""
    w = np.sqrt(wx * wx + wy * wy + wz * wz)
    wp = np.sqrt(wx * wx + wy * wy)
    sin_t = np.divide(wp, w, out=np.zeros_like(w), where=w > 0)
    cos_t = np.divide(wz, w, out=np.ones_like(w), where=w > 0)
    sin_p = np.divide(wx, wp, out=np.zeros_like(w), where=wp > 0)
    cos_p = np.divide(-wy, wp, out=np.ones_like(w), where=wp > 0)
    A = np.empty((w.shape[0], 3, 3))
    A[:, 0, 0] = cos_p
    A[:, 0, 1] = -cos_t * sin_p
    A[:, 0, 2] = sin_t * sin_p
    A[:, 1, 0] = sin_p
    A[:, 1, 1] = cos_t * cos_p
    A[:, 1, 2] = -sin_t * cos_p
    A[:, 2, 0] = 0.0
    A[:, 2, 1] = sin_t
    A[:, 2, 2] = cos_t
    return A


# ---------------------------------------------------------------- relativistic kinematics (Eqs. 1-2)
def gamma_from_u(ux, uy, uz):
    return np.sqrt(1.0 + (ux * ux + uy * uy + uz * uz) / C_LIGHT ** 2)


def v_from_u(ux, uy, uz):
    g = gamma_from_u(ux, uy, uz)
    return ux / g, uy / g, uz / g


def u_from_v(vx, vy, vz):
    v2 = (vx * vx + vy * vy + vz * vz) / C_LIGHT ** 2
    g = 1.0 / np.sqrt(np.maximum(1.0 - v2, 1e-12))
    return g * vx, g * vy, g * vz


def energy_eV_from_u(ux, uy, uz):
    return (gamma_from_u(ux, uy, uz) - 1.0) * M_E * C_LIGHT ** 2 / EV


def energy_eV_from_v(vx, vy, vz):
    v2 = (vx * vx + vy * vy + vz * vz) / C_LIGHT ** 2
    g = 1.0 / np.sqrt(np.maximum(1.0 - v2, 1e-12))
    return (g - 1.0) * M_E * C_LIGHT ** 2 / EV


def u_from_energy_dir(eps_eV, dirs, mass=M_E):
    """Proper velocity from kinetic energy [eV] and unit direction (N,3)."""
    eps_J = np.maximum(eps_eV, 0.0) * EV
    pc = np.sqrt(eps_J * (eps_J + 2.0 * mass * C_LIGHT ** 2))  # |p| c
    u = pc / (mass * C_LIGHT)  # |u| = |p|/m = |p|c/(m c)
    return u[:, None] * dirs


def ion_acoustic_speed(Te_eV):
    """Ion acoustic speed sqrt(k_B T_e / m_i) [m/s] = sqrt(e T_eV / m_i)."""
    return math.sqrt(Te_eV * EV / M_P)


def ion_thermal_speed(Ti_eV):
    """Ion thermal speed sqrt(2 k_B T_i / m_i) [m/s]."""
    return math.sqrt(2.0 * Ti_eV * EV / M_P)
