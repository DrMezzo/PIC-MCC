"""Unit tests of the physics module against analytic results and paper values."""
import math

import numpy as np
import pytest

from picmcc import physics as ph
from picmcc.constants import C_LIGHT, E_CHARGE, EV, M_E, M_P, PI


# ------------------------------------------------------------- Fowler-Nordheim (Eq. 3)
def test_fn_zero_field():
    assert ph.fowler_nordheim(0.0, 500.0, 4.5) == 0.0
    assert ph.fowler_nordheim(-1e8, 500.0, 4.5) == 0.0


def test_fn_monotonic_in_field():
    Es = np.array([1e8, 3e8, 1e9, 3e9])
    Js = [ph.fowler_nordheim(E, 500.0, 4.5) for E in Es]
    assert all(Js[i] < Js[i + 1] for i in range(len(Js) - 1))
    assert all(J > 0 for J in Js)


def test_fn_magnitude_and_scl_dominance():
    # At the flat-top field E = 600 kV / 1 cm, beta = 500 -> beta*E = 3e11 V/m.
    J = ph.fowler_nordheim(6e8, 500.0, 4.5)
    assert 1e15 < J < 1e18  # strong field emission
    J_scl = ph.relativistic_scl(600e3, 0.01)
    assert J > 100 * J_scl  # FN >> SCL: the diode transitions to SCL (Sec. III.D)


# ------------------------------------------------------------- SCL current
def test_scl_low_voltage_limit_is_child_langmuir():
    for V in (10.0, 100.0, 1000.0):
        assert ph.relativistic_scl(V, 0.01) == pytest.approx(ph.child_langmuir(V, 0.01), rel=2e-3)


def test_scl_closed_form_matches_quadrature():
    for V in (100e3, 300e3, 600e3, 1e6):
        assert ph.relativistic_scl(V, 0.01) == pytest.approx(
            ph.relativistic_scl_numeric(V, 0.01), rel=1e-3)


def test_scl_600kV_1cm_value():
    # Reference value used for the PIC benchmark (Fig. 7).
    J = ph.relativistic_scl(600e3, 0.01)
    assert 5e6 < J < 1.2e7
    # relativistic electrons are slower than the non-relativistic estimate at the
    # same potential -> more space charge -> J_rel < Child-Langmuir at high V
    assert 0.7 < J / ph.child_langmuir(600e3, 0.01) < 1.0


def test_scl_scaling():
    assert ph.relativistic_scl(600e3, 0.005) == pytest.approx(4 * ph.relativistic_scl(600e3, 0.01), rel=1e-6)


# ------------------------------------------------------------- pulse (Fig. 2)
def test_pulse_waveform():
    assert ph.pulse_voltage(0.0) == 0.0
    assert ph.pulse_voltage(19.5e-9) == pytest.approx(600e3)
    assert ph.pulse_voltage(40e-9) == 600e3
    assert ph.pulse_voltage(58.01e-9) == pytest.approx(600e3)
    assert ph.pulse_voltage(96.85e-9) == pytest.approx(0.0, abs=1e-6)
    assert ph.pulse_voltage(167e-9) == 0.0
    assert ph.pulse_voltage(30e-9) == pytest.approx(600e3)
    # ramp-down value at 75 ns: ~340 kV (Sec. III.A)
    assert ph.pulse_voltage(75e-9) == pytest.approx(340e3, rel=0.02)


# ------------------------------------------------------------- Debye / Coulomb log / Table II
def test_debye_length_and_coulomb_log_match_tableII():
    # Table II uses n = 5e20 m^-3, Te = 5 eV; the quoted nu_ei implies lnΛ = 8.95.
    ld = ph.debye_length(5e20, 5.0)
    assert ld == pytest.approx(7.43e-7, rel=0.02)
    assert ph.coulomb_log(5e20, 5.0) == pytest.approx(8.95, rel=0.02)


def test_tableII_collision_frequencies():
    n, Te, lnL = 5e20, 5.0, 8.95
    assert ph.nu_ei(n, lnL, Te) == pytest.approx(1.164e9, rel=0.01)
    assert ph.nu_ee(n, lnL, Te) == pytest.approx(8.230e8, rel=0.01)
    assert ph.nu_ie(n, n, lnL, Te) == pytest.approx(6.338e5, rel=0.01)
    assert ph.nu_ii(n, lnL, 1.0) == pytest.approx(2.147e8, rel=0.01)
    assert ph.nu_en(5e23, 1e-19, 5.0) == pytest.approx(6.631e10, rel=0.01)


# ------------------------------------------------------------- expansion-speed estimates (Sec. III.C)
def test_ion_acoustic_speed_matches_paper():
    # Paper: sqrt(k Te / m_i) with Te = 3.53 eV -> 1.84 cm/us.
    assert ph.ion_acoustic_speed(3.53) == pytest.approx(1.84e4, rel=0.01)


def test_ion_thermal_speed_matches_paper():
    # Paper: sqrt(2 k Ti / m_i) with Ti = 1.41 eV -> 1.64 cm/us.
    assert ph.ion_thermal_speed(1.41) == pytest.approx(1.64e4, rel=0.01)


def test_eq16_steady_state_balance():
    # Eq. (16): n_e n_NL k_ion d_NL = n_i (u_Bohm + u_exp) -> u_exp > 0 with paper numbers.
    n_nl_d = 5e23 * 1e-4
    k_ion = 1e-15  # m^3/s, order of magnitude quoted in Sec. III.A
    u_bohm = ph.ion_acoustic_speed(2.0)  # ~1.4e4 m/s as quoted
    u_exp = k_ion * n_nl_d - u_bohm
    assert u_exp > 0


# ------------------------------------------------------------- Langevin coefficients (Eqs. 13-15)
def test_langevin_limits():
    C_F, C_D, c = 1e-12, 1e-6, 1e6
    w = np.array([0.0, 1e-9, 1e3, 1e6, 1e9])
    Fpp, DZ, DX = ph.langevin_coeffs(w, c, C_F, C_D)
    assert Fpp[0] == 0.0  # F''(w=0) = 0 (paper Sec. II.D.2.d)
    D0 = C_D / (3.0 * PI ** 1.5 * c)
    assert DZ[0] == pytest.approx(D0, rel=1e-6)
    assert DX[0] == pytest.approx(D0, rel=1e-6)
    assert Fpp[-1] == pytest.approx(-C_F / w[-1] ** 2, rel=1e-3)  # high-w drag
    assert np.all(Fpp <= 0.0)
    assert np.all(DZ >= 0.0) and np.all(DX >= 0.0)


def test_langevin_thermalization():
    # Test electrons in a fixed Maxwellian field relax to the field temperature.
    rng = np.random.default_rng(0)
    n, T_eV, lnL = 1e22, 3.0, 10.0
    m_f, m_s = M_E, M_E
    mu = m_s * m_f / (m_s + m_f)
    C_F = n * E_CHARGE ** 4 * lnL / (ph.EPS0 ** 2 * m_s * mu)
    C_D = C_F * mu / m_s
    c = math.sqrt(2.0 * T_eV * EV / m_f)
    N = 4000
    v = np.sqrt(2.0 * 20.0 * EV / M_E) * rng.normal(size=(N, 3))  # hot beam, 20 eV scale
    dt = 2e-12
    for _ in range(8000):
        w = np.sqrt((v ** 2).sum(axis=1))
        Fpp, DZ, DX = ph.langevin_coeffs(w, c, C_F, C_D)
        ws = np.maximum(w, 1e-30)
        dv = Fpp[:, None] * v / ws[:, None] * dt
        r1 = np.maximum(rng.random(N), 1e-12)
        r2 = rng.random(N)
        r3 = np.maximum(rng.random(N), 1e-12)
        r4 = rng.random(N)
        QX = np.sqrt(-2 * DX * dt * np.log(r1)) * np.cos(2 * PI * r2)
        QY = np.sqrt(-2 * DX * dt * np.log(r1)) * np.sin(2 * PI * r2)
        QZ = np.sqrt(-2 * DZ * dt * np.log(r3)) * np.cos(2 * PI * r4)
        A = ph.rotation_matrices(v[:, 0], v[:, 1], v[:, 2])
        Q = np.einsum("nij,nj->ni", A, np.stack([QX, QY, QZ], axis=1))
        v = v + dv + Q
    eps = 0.5 * M_E * (v ** 2).sum(axis=1) / EV
    assert np.mean(eps) == pytest.approx(1.5 * T_eV, rel=0.15)


# ------------------------------------------------------------- rotation matrix (Appendix A1-A3)
def test_rotation_matrix():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(100, 3)) * 1e6
    A = ph.rotation_matrices(w[:, 0], w[:, 1], w[:, 2])
    I = np.eye(3)
    assert np.allclose(np.einsum("nij,nkj->nik", A, A), I, atol=1e-12)  # orthonormal
    wh = w / np.linalg.norm(w, axis=1)[:, None]
    col2 = A[:, :, 2]
    assert np.allclose(col2, wh, atol=1e-12)  # Z axis = w/w


# ------------------------------------------------------------- kinematics (Eqs. 1-2)
def test_kinematics_roundtrip():
    rng = np.random.default_rng(2)
    v = rng.uniform(-1.0, 1.0, size=(50, 3))
    v *= 0.9 * C_LIGHT / np.linalg.norm(v, axis=1)[:, None]  # keep |v| < c
    ux, uy, uz = ph.u_from_v(v[:, 0], v[:, 1], v[:, 2])
    vx, vy, vz = ph.v_from_u(ux, uy, uz)
    assert np.allclose(v, np.stack([vx, vy, vz], axis=1), rtol=1e-12)


def test_600keV_electron_gamma():
    eps = 600e3  # eV
    u = ph.u_from_energy_dir(np.array([eps]), np.array([[1.0, 0, 0]]))[0, 0]
    g = ph.gamma_from_u(np.array([u]), np.zeros(1), np.zeros(1))[0]
    assert g == pytest.approx(1 + 600e3 / 510.999e3, rel=1e-4)  # gamma = 2.17 at the anode
    v = ph.v_from_u(np.array([u]), np.zeros(1), np.zeros(1))[0][0]
    assert v == pytest.approx(2.6e8, rel=0.05)  # Fig. 5: ~2.6e8 m/s near the anode


# ------------------------------------------------------------- cross sections (Fig. 3)
def test_cross_section_thresholds():
    assert ph.sigma_exc2(5.0) == 0.0
    assert ph.sigma_exc3(11.0) == 0.0
    assert ph.sigma_ion(13.0) == 0.0
    assert ph.sigma_exc2(20.0) > 0
    assert ph.sigma_ion(20.0) > 0


def test_sigma_max_bounds_total():
    E = np.linspace(0.1, 1e4, 2000)
    assert np.all(ph.sigma_total(E) <= ph.SIG_MAX)


def test_ionization_rate_coefficient_range():
    k = ph.ionization_rate_coeff(10.0)
    assert 1e-16 < k < 1e-13  # m^3/s, order of magnitude for H
    assert ph.ionization_rate_coeff(100.0) > ph.ionization_rate_coeff(10.0)
