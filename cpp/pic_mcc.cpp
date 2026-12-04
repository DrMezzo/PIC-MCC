// pic_mcc.cpp — 1D electrostatic relativistic PIC-MCC (1D3V), C++/OpenMP port of
// picmcc/ (Python), reproducing Sharma, Yamashita & Hara, J. Appl. Phys. 138,
// 053303 (2025): leapfrog relativistic push (Eqs. 1-2), CIC deposit, tridiagonal
// Poisson (Dirichlet), Fowler-Nordheim emission (Eq. 3), null-collision MCC for
// e-H, grid-based Langevin Coulomb collisions (Eqs. 13-15 + rotation A1-A3),
// voltage pulse of Fig. 2. Deterministic per-particle RNG (index-hashed splitmix64).
//
// Build:  make            (g++ -O3 -march=native -fopenmp -std=c++17)
// Run:    ./pic_mcc <case> [outdir] [--estimate]
// Cases:  vacuum vacuum_cpp reduced reduced_nocoulomb reduced_spikes paper_full cpp_test
// Output: <outdir>/<case>.csv (diag series) + <case>.json (summary+cfg) + <case>_snaps.csv

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#ifdef _OPENMP
#include <omp.h>
#else
// fallback stubs so the code also builds/runs single-threaded without OpenMP
static int omp_get_max_threads() { return 1; }
static int omp_get_thread_num() { return 0; }
#endif
#include <sstream>
#include <string>
#include <vector>

// ------------------------------------------------------------- constants
static const double QE = 1.602176634e-19, ME = 9.1093837015e-31, MP = 1.67262192369e-27;
static const double C = 299792458.0, EPS0 = 8.8541878128e-12, PI = 3.14159265358979323846;
static const double EV = QE;

// ------------------------------------------------------------- deterministic RNG
static inline uint64_t splitmix64(uint64_t &x) {
    x += 0x9E3779B97F4A7C15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
// uniform in [0,1), deterministic in (seed, step, particle index, draw index)
static inline double rng01(uint64_t seed, uint64_t step, uint64_t i, uint64_t k) {
    uint64_t x = seed ^ (step * 0x9E3779B97F4A7C15ULL) ^ (i * 0xD1B54A32D192ED03ULL) ^
                 (k * 0x2545F4914F6CDD1DULL);
    return (double)(splitmix64(x) >> 11) * (1.0 / 9007199254740992.0);
}

// ------------------------------------------------------------- physics
static double fowler_nordheim(double Ec, double beta, double phi_w) {
    double BE = beta * Ec;
    if (BE <= 0) return 0.0;
    double y = std::sqrt(QE * BE / (4.0 * PI * EPS0)) / phi_w;
    double nu = 1.0 - std::pow(y, 1.69);
    double t = 1.0 + 0.1107 * std::pow(y, 1.33);
    double arg = -6.8309e9 * nu * std::pow(phi_w, 1.5) / BE;
    if (arg < -700) return 0.0;
    return 1.5414e-6 * BE * BE / phi_w / (t * t) * std::exp(arg);
}

static double pulse_voltage(double t, double vmax, double t_ramp, double t_flat, double t_off) {
    if (t <= 0) return 0;
    if (t < t_ramp) return vmax * t / t_ramp;
    if (t < t_flat) return vmax;
    if (t < t_off) return vmax * (t_off - t) / (t_off - t_flat);
    return 0;
}

static double child_langmuir(double V, double d) {
    return (4.0 / 9.0) * EPS0 * std::sqrt(2.0 * QE / ME) * std::pow(V, 1.5) / (d * d);
}

// exact relativistic SCL: J = eps0 m c^3 I^2 / (2 e d^2), I = int_0^{ta} t^0.5/sqrt(1+t^2) dt
static double relativistic_scl(double V, double d) {
    if (V <= 0) return 0.0;
    double phi0 = QE * V / (ME * C * C);
    if (phi0 < 1e-8) return child_langmuir(V, d);
    double ta = std::sqrt(2.0 * phi0 + phi0 * phi0);
    int n = 200000;  // Simpson
    double h = ta / n, sum = 0.0;
    for (int i = 0; i <= n; i++) {
        double t = i * h;
        double f = std::sqrt(t) / std::sqrt(1.0 + t * t);
        double w = (i == 0 || i == n) ? 1.0 : ((i % 2) ? 4.0 : 2.0);
        sum += w * f;
    }
    double I = sum * h / 3.0;
    return EPS0 * ME * C * C * C * I * I / (2.0 * QE * d * d);
}

// ------------------------------------------------------- e-H cross sections (Fig. 3)
static const int N_ET = 18;
static const double E_TAB[N_ET] = {0.05, 0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 50, 70, 100, 200, 500, 1000, 5000, 10000};
static const double SIG_EL[N_ET] = {5.5e-20, 5.5e-20, 5.8e-20, 6.0e-20, 6.5e-20, 8.0e-20, 1.05e-19, 1.35e-19, 1.45e-19, 1.30e-19, 1.00e-19, 8.0e-20, 6.0e-20, 3.5e-20, 1.5e-20, 8.0e-21, 2.0e-21, 8.0e-22};
static const int N_EX = 12;
static const double E_EXC[N_EX] = {10.2, 12.0, 15, 20, 30, 50, 70, 100, 200, 500, 1000, 10000};
static const double SIG_E2[N_EX] = {0, 1e-21, 4e-21, 7e-21, 1e-20, 9e-21, 7e-21, 5e-21, 3e-21, 1.5e-21, 8e-22, 1e-22};
static const double SIG_E3[N_EX] = {0, 6e-22, 2.5e-21, 4.5e-21, 6.5e-21, 5.5e-21, 4.5e-21, 3.2e-21, 1.8e-21, 9e-22, 5e-22, 6e-23};
static const int N_IO = 11;
static const double E_ION[N_IO] = {13.6, 15, 20, 30, 50, 70, 100, 200, 500, 1000, 10000};
static const double SIG_IO[N_IO] = {0, 5e-22, 2.5e-21, 4.5e-21, 6e-21, 6.7e-21, 6.3e-21, 4.5e-21, 2.5e-21, 1.2e-21, 1e-22};
static const double E_EXC2 = 10.2, E_EXC3 = 12.09, E_IONZ = 13.6, SIG_MAX = 2.0e-19;

static double interp_log(double e, const double *et, const double *st, int n) {
    if (e <= et[0]) return st[0];
    if (e >= et[n - 1]) return st[n - 1];
    double le = std::log(e);
    for (int i = 0; i < n - 1; i++)
        if (le <= std::log(et[i + 1]))
            return std::exp(std::log(st[i]) + (std::log(st[i + 1]) - std::log(st[i])) *
                                               (le - std::log(et[i])) / (std::log(et[i + 1]) - std::log(et[i])));
    return st[n - 1];
}
static double sig_el(double e) { return interp_log(e, E_TAB, SIG_EL, N_ET); }
static double sig_e2(double e) { return e >= E_EXC2 ? interp_log(std::max(e, E_EXC2), E_EXC, SIG_E2, N_EX) : 0.0; }
static double sig_e3(double e) { return e >= E_EXC3 ? interp_log(std::max(e, E_EXC3), E_EXC, SIG_E3, N_EX) : 0.0; }
static double sig_io(double e) { return e >= E_IONZ ? interp_log(std::max(e, E_IONZ), E_ION, SIG_IO, N_IO) : 0.0; }

// ------------------------------------------------------------- config
struct Cfg {
    int nx = 3600;
    double dt = 5e-13, t_end = 60e-9, W = 3.3e12;
    double beta = 500, phi_w = 4.5, n_nl = 5e23, d_nl = 1e-4;
    bool mcc = true, coulomb = true;
    int diag_every = 200, snap_every = 8000;
    uint64_t seed = 1;
    double d = 0.01, v_max = 600e3, t_ramp = 19.5e-9, t_flat = 58.01e-9, t_off = 96.85e-9;
};

static Cfg make_cfg(const std::string &name) {
    Cfg c;
    if (name == "vacuum" || name == "vacuum_cpp") {
        c.nx = 1000; c.dt = 2e-13; c.t_end = (name == "vacuum") ? 25e-9 : 20.5e-9;
        c.W = 1e11; c.n_nl = 0; c.d_nl = 0; c.mcc = false; c.coulomb = false;
        c.diag_every = 250; c.snap_every = 5000;
    } else if (name == "reduced" || name == "reduced_nocoulomb" || name == "reduced_spikes") {
        c.nx = 3600; c.dt = 5e-13; c.t_end = 60e-9; c.W = 3.3e12; c.n_nl = 5e23;
        c.coulomb = (name != "reduced_nocoulomb");
        c.seed = (name == "reduced_spikes") ? 7 : 1;
        if (name == "reduced_spikes") c.n_nl = 2e23;
        c.diag_every = 200; c.snap_every = 8000;
    } else if (name == "paper_full") {
        c.nx = 24000; c.dt = 1.667e-13; c.t_end = 167e-9; c.W = 8.34e10; c.n_nl = 5e23;
        c.diag_every = 2000; c.snap_every = 40000;
    } else if (name == "cpp_test") {
        c.nx = 400; c.dt = 5e-13; c.t_end = 4e-9; c.W = 3.3e12; c.n_nl = 5e23;
        c.diag_every = 100; c.snap_every = 2000;
    } else {
        std::fprintf(stderr, "unknown case '%s'\n", name.c_str());
        std::exit(1);
    }
    return c;
}

// ------------------------------------------------------------- solver
struct Particles {
    std::vector<double> x, ux, uy, uz;
    size_t size() const { return x.size(); }
};

struct Solver {
    Cfg cfg;
    double dx;
    std::vector<double> xn;  // nodes
    Particles pe, pi;
    double emit_acc = 0;
    uint64_t rng_state;
    double t = 0;
    uint64_t step = 0;
    uint64_t n_emit_total = 0, n_abs_anode_e = 0, n_abs_cathode = 0;
    uint64_t anode_flux = 0;
    // diagnostics
    std::vector<double> d_t, d_V, d_J, d_Jan, d_front, d_nmax, d_Te, d_Ti, d_Jem, d_ne, d_ni;
    std::vector<double> s_t;
    std::vector<std::vector<float>> s_phi, s_ne, s_ni;

    explicit Solver(const Cfg &c) : cfg(c) {
        dx = cfg.d / cfg.nx;
        xn.resize(cfg.nx + 1);
        for (int j = 0; j <= cfg.nx; j++) xn[j] = j * dx;
        rng_state = cfg.seed;
    }
    double urand() { return (double)(splitmix64(rng_state) >> 11) * (1.0 / 9007199254740992.0); }

    int cell_of(double x) const {
        int j = (int)std::floor(x / dx);
        return std::min(std::max(j, 0), cfg.nx - 1);
    }

    // CIC deposit of one species into rho (rho in C/m^3, area=1)
    void deposit(const Particles &p, double q, std::vector<double> &rho) {
        std::fill(rho.begin(), rho.end(), 0.0);
        int nth = omp_get_max_threads();
        std::vector<std::vector<double>> loc(nth, std::vector<double>(cfg.nx + 1, 0.0));
        double w = q * cfg.W / dx;
        size_t n = p.size();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            int th = omp_get_thread_num();
            double g = p.x[i] / dx;
            int j = cell_of(p.x[i]);
            double f = g - j;
            loc[th][j] += w * (1.0 - f);
            loc[th][j + 1] += w * f;
        }
        for (int th = 0; th < nth; th++)
            for (int j = 0; j <= cfg.nx; j++) rho[j] += loc[th][j];
    }

    // tridiagonal Poisson (Thomas), phi[0]=0, phi[nx]=V
    void solve_fields(double V, std::vector<double> &phi, std::vector<double> &Ef,
                      std::vector<double> &rho) {
        static thread_local std::vector<double> rh;
        rh.assign(cfg.nx + 1, 0.0);
        deposit(pe, -QE, rho);
        deposit(pi, QE, rh);
        for (int j = 0; j <= cfg.nx; j++) rho[j] += rh[j];
        int n = cfg.nx - 1;
        static thread_local std::vector<double> cp(n > 0 ? n : 1), dp(n > 0 ? n : 1);
        // -phi[j-1] + 2 phi[j] - phi[j+1] = dx^2 rho[j]/eps0
        double bet = 2.0;
        cp[0] = -1.0 / bet;
        dp[0] = (dx * dx * rho[1] / EPS0 + 0.0) / bet;
        for (int j = 1; j < n; j++) {
            double b = dx * dx * rho[j + 1] / EPS0 + (j == n - 1 ? V : 0.0);
            double m = bet + cp[j - 1];
            cp[j] = -1.0 / m;
            dp[j] = (b + dp[j - 1]) / m;
        }
        phi.assign(cfg.nx + 1, 0.0);
        phi[cfg.nx] = V;
        phi[0] = 0.0;
        // back-substitution: unknowns phi[1..nx-1]; last one has no upper term
        for (int j = n - 1; j >= 0; j--)
            phi[j + 1] = dp[j] - (j < n - 1 ? cp[j] * phi[j + 2] : 0.0);
        Ef.assign(cfg.nx + 1, 0.0);
        Ef[0] = -(phi[1] - phi[0]) / dx;
        Ef[cfg.nx] = -(phi[cfg.nx] - phi[cfg.nx - 1]) / dx;
        for (int j = 1; j < cfg.nx; j++) Ef[j] = -(phi[j + 1] - phi[j - 1]) / (2.0 * dx);
    }

    void emit(double Ec, double V) {
        double J = fowler_nordheim(Ec, cfg.beta, cfg.phi_w);
        double Jcap = 10.0 * relativistic_scl(V, cfg.d);
        if (J > Jcap) J = Jcap;
        double nn = J * cfg.dt / (QE * cfg.W);
        if (nn > 10000) nn = 10000;
        emit_acc += nn;
        long k = (long)emit_acc;
        if (urand() < emit_acc - k) k++;
        emit_acc -= k;
        if (k <= 0) return;
        double eps = 0.5 * EV;  // 0.5 eV in +x
        double pc = std::sqrt(eps * (eps + 2 * ME * C * C));
        double u = pc / (ME * C);
        for (long i = 0; i < k; i++) {
            pe.x.push_back(0.5 * dx);
            pe.ux.push_back(u);
            pe.uy.push_back(0);
            pe.uz.push_back(0);
        }
        n_emit_total += k;
    }

    void push(Particles &p, double qm, double q, std::vector<double> &Efield) {
        size_t n = p.size();
        double dt = cfg.dt;
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            double g = p.x[i] / dx;
            int j = cell_of(p.x[i]);
            double f = g - j;
            double ep = Efield[j] * (1.0 - f) + Efield[j + 1] * f;
            p.ux[i] += qm * ep * dt;
            double s = p.ux[i] * p.ux[i] + p.uy[i] * p.uy[i] + p.uz[i] * p.uz[i];
            double gu = std::sqrt(1.0 + s / (C * C));
            p.x[i] += (p.ux[i] / gu) * dt;
        }
        // absorption + compaction (serial)
        size_t m = 0;
        for (size_t i = 0; i < n; i++) {
            if (p.x[i] >= 0.0 && p.x[i] < cfg.d) {
                if (i != m) {
                    p.x[m] = p.x[i]; p.ux[m] = p.ux[i]; p.uy[m] = p.uy[i]; p.uz[m] = p.uz[i];
                }
                m++;
            } else if (p.x[i] < 0.0) {
                n_abs_cathode++;
            } else if (q < 0) {
                anode_flux++;
                n_abs_anode_e++;
            }
        }
        p.x.resize(m); p.ux.resize(m); p.uy.resize(m); p.uz.resize(m);
    }

    void mcc() {
        if (!cfg.mcc || cfg.n_nl <= 0) return;
        size_t n = pe.size();
        // pass 1: per-electron outcomes (deterministic per-index RNG)
        std::vector<int> chan(n, -1);
        std::vector<double> neweps(n, 0.0), dirx(n), diry(n), dirz(n);
        std::vector<char> collide(n, 0);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            if (pe.x[i] >= cfg.d_nl) continue;
            double s = pe.ux[i] * pe.ux[i] + pe.uy[i] * pe.uy[i] + pe.uz[i] * pe.uz[i];
            double g = std::sqrt(1.0 + s / (C * C));
            double eps = (g - 1.0) * ME * C * C / EV;  // eV
            double v = std::min(std::sqrt(2.0 * std::max(eps, 0.0) * EV / ME), 0.999 * C);
            double nu_max = cfg.n_nl * SIG_MAX * v;
            double P = 1.0 - std::exp(-nu_max * cfg.dt);
            if (rng01(cfg.seed, step, i, 0) < P) {
                collide[i] = 1;
                double r = rng01(cfg.seed, step, i, 1) * SIG_MAX;
                double c1 = sig_el(eps), c2 = c1 + sig_e2(eps), c3 = c2 + sig_e3(eps), c4 = c3 + sig_io(eps);
                int ch = (r <= c1) ? 0 : (r <= c2) ? 1 : (r <= c3) ? 2 : (r <= c4) ? 3 : 4;
                if (ch < 4) {
                    chan[i] = ch;
                    double ct = 2.0 * rng01(cfg.seed, step, i, 2) - 1.0;
                    double ph = 2.0 * PI * rng01(cfg.seed, step, i, 3);
                    double st = std::sqrt(1 - ct * ct);
                    dirx[i] = st * std::cos(ph); diry[i] = st * std::sin(ph); dirz[i] = ct;
                    double e2 = eps;
                    if (ch == 1) e2 -= E_EXC2;
                    if (ch == 2) e2 -= E_EXC3;
                    if (ch == 3) e2 -= E_IONZ + 2.0;
                    if (e2 < 0.05) e2 = eps;
                    neweps[i] = e2;
                }
            }
        }
        // pass 2: apply + spawn ions/secondaries (serial)
        std::vector<double> ionx;
        for (size_t i = 0; i < n; i++) {
            if (chan[i] < 0) continue;
            double ej = std::max(neweps[i], 0.0) * EV;
            double pc = std::sqrt(ej * (ej + 2 * ME * C * C));
            double u = pc / (ME * C);
            pe.ux[i] = u * dirx[i]; pe.uy[i] = u * diry[i]; pe.uz[i] = u * dirz[i];
            if (chan[i] == 3) ionx.push_back(pe.x[i]);
        }
        for (double x : ionx) {
            pi.x.push_back(x); pi.ux.push_back(0); pi.uy.push_back(0); pi.uz.push_back(0);
            double ct = 2.0 * urand() - 1.0, ph = 2.0 * PI * urand(), st = std::sqrt(1 - ct * ct);
            double ej = 2.0 * EV, pc = std::sqrt(ej * (ej + 2 * ME * C * C));
            double u = pc / (ME * C);
            pe.x.push_back(x); pe.ux.push_back(u * st * std::cos(ph));
            pe.uy.push_back(u * st * std::sin(ph)); pe.uz.push_back(u * ct);
        }
    }

    // per-cell moments (n, bulk v, T_eV) with per-thread buffers
    void cell_moments(const Particles &p, double m, std::vector<double> &n_c,
                      std::vector<double> &uxc, std::vector<double> &uyc,
                      std::vector<double> &uzc, std::vector<double> &T) {
        int nn = cfg.nx + 1;
        n_c.assign(nn, 0.0); uxc.assign(nn, 0.0); uyc.assign(nn, 0.0);
        uzc.assign(nn, 0.0); T.assign(nn, 0.0);
        int nth = omp_get_max_threads();
        std::vector<std::vector<double>> bn(nth, std::vector<double>(nn, 0.0));
        std::vector<std::vector<double>> bsx(nth, std::vector<double>(nn, 0.0));
        std::vector<std::vector<double>> bsy(nth, std::vector<double>(nn, 0.0));
        std::vector<std::vector<double>> bsz(nth, std::vector<double>(nn, 0.0));
        std::vector<std::vector<double>> bs2(nth, std::vector<double>(nn, 0.0));
        size_t n = p.size();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            int th = omp_get_thread_num();
            int j = cell_of(p.x[i]);
            double s = p.ux[i] * p.ux[i] + p.uy[i] * p.uy[i] + p.uz[i] * p.uz[i];
            double g = std::sqrt(1.0 + s / (C * C));
            double vx = p.ux[i] / g, vy = p.uy[i] / g, vz = p.uz[i] / g;
            bn[th][j] += 1;
            bsx[th][j] += vx; bsy[th][j] += vy; bsz[th][j] += vz;
            bs2[th][j] += vx * vx + vy * vy + vz * vz;
        }
        std::vector<double> cnt(nn, 0.0), sx(nn, 0.0), sy(nn, 0.0), sz(nn, 0.0), s2(nn, 0.0);
        for (int th = 0; th < nth; th++)
            for (int j = 0; j < nn; j++) {
                cnt[j] += bn[th][j]; sx[j] += bsx[th][j]; sy[j] += bsy[th][j];
                sz[j] += bsz[th][j]; s2[j] += bs2[th][j];
            }
        for (int j = 0; j < nn; j++) {
            if (cnt[j] > 0) {
                n_c[j] = cnt[j] * cfg.W / dx;
                double mx = sx[j] / cnt[j], my = sy[j] / cnt[j], mz = sz[j] / cnt[j];
                double var = std::max(s2[j] / cnt[j] - (mx * mx + my * my + mz * mz), 0.0);
                uxc[j] = mx; uyc[j] = my; uzc[j] = mz;
                T[j] = m * var / (3.0 * EV);
            }
        }
    }

    void coulomb() {
        if (!cfg.coulomb) return;
        size_t n = pe.size();
        if (n == 0) return;
        int nn = cfg.nx + 1;
        std::vector<double> ne_c(nn), uxe(nn), uye(nn), uze(nn), Te(nn);
        std::vector<double> ni_c(nn), uxi(nn), uyi(nn), uzi(nn), Ti(nn);
        cell_moments(pe, ME, ne_c, uxe, uye, uze, Te);
        cell_moments(pi, MP, ni_c, uxi, uyi, uzi, Ti);
        // per-electron field data, species 0 = ions, 1 = electrons
        std::vector<int> cell(n);
        std::vector<double> vx(n), vy(n), vz(n);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            cell[i] = cell_of(pe.x[i]);
            double s = pe.ux[i] * pe.ux[i] + pe.uy[i] * pe.uy[i] + pe.uz[i] * pe.uz[i];
            double g = std::sqrt(1.0 + s / (C * C));
            vx[i] = pe.ux[i] / g; vy[i] = pe.uy[i] / g; vz[i] = pe.uz[i] / g;
        }
        std::vector<double> lnL(n);
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            int j = cell[i];
            double ne = ne_c[j], Tv = Te[j];
            double l = 10.0;
            if (ne > 1e10 && Tv > 1e-6) {
                double ld = std::sqrt(EPS0 * Tv * EV / (ne * QE * QE));
                l = std::log(12.0 * PI * ne * ld * ld * ld);
            }
            lnL[i] = std::min(std::max(l, 2.0), 25.0);
        }
        double dt = cfg.dt, c2 = C * C;
        double mu_ei = ME * MP / (ME + MP), mu_ee = ME / 2.0;
        const double *nfc[2] = {ni_c.data(), ne_c.data()};
        const double *uxfc[2] = {uxi.data(), uxe.data()};
        const double *uyfc[2] = {uyi.data(), uye.data()};
        const double *uzfc[2] = {uzi.data(), uze.data()};
        const double *Tfc[2] = {Ti.data(), Te.data()};
        double mf[2] = {MP, ME}, mu[2] = {mu_ei, mu_ee};
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) {
            int j = cell[i];
            double dvx = 0, dvy = 0, dvz = 0;
            for (int sp = 0; sp < 2; sp++) {
                double n_f = nfc[sp][j];
                if (n_f <= 1e8) continue;
                double c_f = std::max(std::sqrt(2.0 * std::max(Tfc[sp][j], 1e-6) * EV / mf[sp]), 1.0);
                double wx = vx[i] - uxfc[sp][j], wy = vy[i] - uyfc[sp][j], wz = vz[i] - uzfc[sp][j];
                double w = std::sqrt(wx * wx + wy * wy + wz * wz);
                double CF = n_f * std::pow(QE, 4) * lnL[i] / (EPS0 * EPS0 * ME * mu[sp]);
                double CD = CF * mu[sp] / ME;
                double xx = w / c_f, ex = std::exp(-xx * xx), er = std::erf(xx);
                double B = er - 2.0 / std::sqrt(PI) * xx * ex;
                double Fpp, DZ, DX;
                if (w > 1e-6 * c_f) {
                    Fpp = -CF / (4.0 * PI * w * w) * B;
                    DZ = CD / (4.0 * PI) * (c_f * c_f / (w * w * w)) * B;
                    DX = CD / (4.0 * PI) * (c_f * c_f / (w * w * w)) *
                         ((xx * xx - 0.5) * er + (1.0 / std::sqrt(PI)) * xx * ex);
                } else {
                    Fpp = 0;
                    DZ = CD / (3.0 * PI * std::sqrt(PI) * c_f);
                    DX = DZ;
                }
                if (w > 0) {
                    dvx += Fpp * wx / w * dt;
                    dvy += Fpp * wy / w * dt;
                    dvz += Fpp * wz / w * dt;
                }
                double r1 = std::max(rng01(cfg.seed, step, i, 10 + sp * 4 + 0), 1e-12);
                double r2 = rng01(cfg.seed, step, i, 10 + sp * 4 + 1);
                double r3 = std::max(rng01(cfg.seed, step, i, 10 + sp * 4 + 2), 1e-12);
                double r4 = rng01(cfg.seed, step, i, 10 + sp * 4 + 3);
                double qx = std::sqrt(-2.0 * DX * dt * std::log(r1)) * std::cos(2 * PI * r2);
                double qy = std::sqrt(-2.0 * DX * dt * std::log(r1)) * std::sin(2 * PI * r2);
                double qz = std::sqrt(-2.0 * DZ * dt * std::log(r3)) * std::cos(2 * PI * r4);
                double wp = std::sqrt(wx * wx + wy * wy);
                double sin_t = w > 0 ? wp / w : 0, cos_t = w > 0 ? wz / w : 1;
                double sin_p = wp > 0 ? wx / wp : 0, cos_p = wp > 0 ? -wy / wp : 1;
                dvx += cos_p * qx - cos_t * sin_p * qy + sin_t * sin_p * qz;
                dvy += sin_p * qx + cos_t * cos_p * qy - sin_t * cos_p * qz;
                dvz += sin_t * qy + cos_t * qz;
            }
            double nvx = vx[i] + dvx, nvy = vy[i] + dvy, nvz = vz[i] + dvz;
            if (!(nvx == nvx && nvy == nvy && nvz == nvz)) { nvx = vx[i]; nvy = vy[i]; nvz = vz[i]; }
            double v2 = (nvx * nvx + nvy * nvy + nvz * nvz) / c2;
            if (v2 > 0.999) {
                double sc = std::sqrt(0.999 / v2);
                nvx *= sc; nvy *= sc; nvz *= sc; v2 = 0.999;
            }
            double gu = 1.0 / std::sqrt(v2 < 1.0 ? 1.0 - v2 : 1e-12);
            pe.ux[i] = gu * nvx; pe.uy[i] = gu * nvy; pe.uz[i] = gu * nvz;
        }
    }

    void diagnostics(double V, double Jfn) {
        int nn = cfg.nx + 1;
        std::vector<double> ni_c(nn), tmp(nn), t1(nn), t2(nn), t3(nn);
        cell_moments(pi, MP, ni_c, tmp, t1, t2, t3);
        // smooth n_i over 5 cells
        std::vector<double> ni_s(nn);
        for (int j = 0; j < nn; j++) {
            double s = 0;
            for (int k = -2; k <= 2; k++) s += ni_c[std::min(std::max(j + k, 0), nn - 1)];
            ni_s[j] = s / 5.0;
        }
        int front_j = -1;
        for (int j = nn - 1; j >= 0; j--)
            if (ni_s[j] > 1e15) { front_j = j; break; }
        double front = front_j >= 0 ? xn[front_j] : 0.0;
        double nmax = *std::max_element(ni_s.begin(), ni_s.end());
        double J = 0;
        size_t n = pe.size();
        #pragma omp parallel for reduction(+ : J) schedule(static)
        for (size_t i = 0; i < n; i++) {
            double s = pe.ux[i] * pe.ux[i] + pe.uy[i] * pe.uy[i] + pe.uz[i] * pe.uz[i];
            double g = std::sqrt(1.0 + s / (C * C));
            J += QE * cfg.W * (pe.ux[i] / g);
        }
        size_t ni_n = pi.size();
        double Ji = 0;
        #pragma omp parallel for reduction(+ : Ji) schedule(static)
        for (size_t i = 0; i < ni_n; i++) {
            double s = pi.ux[i] * pi.ux[i] + pi.uy[i] * pi.uy[i] + pi.uz[i] * pi.uz[i];
            double g = std::sqrt(1.0 + s / (C * C));
            Ji -= QE * cfg.W * (pi.ux[i] / g);
        }
        J = (J + Ji) / cfg.d;
        double Jan = QE * cfg.W * anode_flux / (cfg.dt);
        std::vector<double> ne_c(nn), uxe(nn), uye(nn), uze(nn), Te(nn);
        cell_moments(pe, ME, ne_c, uxe, uye, uze, Te);
        std::vector<double> Ti2(nn);
        cell_moments(pi, MP, ni_c, uxe, uye, uze, Ti2);
        double Te_sum = 0, Ti_sum = 0; int cntp = 0;
        for (int j = 0; j < nn; j++)
            if (ni_s[j] > 1e19) { Te_sum += Te[j]; Ti_sum += Ti2[j]; cntp++; }
        d_t.push_back(t); d_V.push_back(V); d_J.push_back(J); d_Jan.push_back(Jan);
        d_front.push_back(front); d_nmax.push_back(nmax);
        d_Te.push_back(cntp ? Te_sum / cntp : 0);
        d_Ti.push_back(cntp ? Ti_sum / cntp : 0);
        d_Jem.push_back(Jfn); d_ne.push_back((double)pe.size()); d_ni.push_back((double)pi.size());
    }

    void snapshot(const std::vector<double> &phi) {
        int nn = cfg.nx + 1, stride = 4;
        std::vector<double> ne_c(nn), tmp(nn), t1(nn), t2(nn), t3(nn);
        cell_moments(pe, ME, ne_c, tmp, t1, t2, t3);
        std::vector<double> ni_c(nn);
        cell_moments(pi, MP, ni_c, tmp, t1, t2, t3);
        int m = (nn + stride - 1) / stride;
        std::vector<float> fp(m), fe(m), fi(m);
        for (int k = 0; k < m; k++) {
            fp[k] = (float)phi[k * stride];
            fe[k] = (float)ne_c[k * stride];
            fi[k] = (float)ni_c[k * stride];
        }
        s_t.push_back(t);
        s_phi.push_back(fp); s_ne.push_back(fe); s_ni.push_back(fi);
    }

    void step_once() {
        double V = pulse_voltage(t, cfg.v_max, cfg.t_ramp, cfg.t_flat, cfg.t_off);
        std::vector<double> phi, Ef, rho(cfg.nx + 1);
        solve_fields(V, phi, Ef, rho);
        double Jfn = 0;
        {
            double J = fowler_nordheim(-Ef[0], cfg.beta, cfg.phi_w);
            double Jcap = 10.0 * relativistic_scl(V, cfg.d);
            Jfn = std::min(J, Jcap);
        }
        emit(-Ef[0], V);
        if (std::getenv("PIC_DEBUG2") && step % (uint64_t)cfg.diag_every == 0) {
            double mux = 0, mx = 0;
            for (size_t i = 0; i < pe.size(); i++) { mux += pe.ux[i]; mx += pe.x[i]; }
            if (pe.size()) { mux /= pe.size(); mx /= pe.size(); }
            std::fprintf(stderr, "DBG2 step=%llu t=%.3g V=%.4g Ef0=%.4g Ef1=%.4g phi1=%.4g phi2=%.4g Ne=%zu mean_ux=%.3g mean_x=%.3g\n",
                         (unsigned long long)step, t, V, Ef[0], Ef.size() > 1 ? Ef[1] : 0,
                         phi.size() > 1 ? phi[1] : 0, phi.size() > 2 ? phi[2] : 0, pe.size(), mux, mx);
        }
        if (std::getenv("PIC_DEBUG") && step < 600)
            std::fprintf(stderr, "DBG step=%llu t=%.3g V=%.4g Ef0=%.4g Jfn=%.4g acc=%.3gnemit=%llu\n",
                         (unsigned long long)step, t, V, Ef[0], Jfn, emit_acc,
                         (unsigned long long)n_emit_total);
        anode_flux = 0;
        push(pe, -QE / ME, -QE, Ef);
        push(pi, QE / MP, QE, Ef);
        mcc();
        coulomb();
        t += cfg.dt;
        step++;
        if (step % (uint64_t)cfg.diag_every == 0) diagnostics(V, Jfn);
        if (step % (uint64_t)cfg.snap_every == 0) snapshot(phi);
    }

    void write_outputs(const std::string &outdir, const std::string &name, double wall_s) {
        // diag CSV
        {
            std::ofstream f(outdir + "/" + name + ".csv");
            f << "t,V,J_rs,J_anode,front,n_max,Te_avg,Ti_avg,n_emit,n_e_tot,n_i_tot\n";
            f << std::scientific;
            for (size_t i = 0; i < d_t.size(); i++)
                f << d_t[i] << "," << d_V[i] << "," << d_J[i] << "," << d_Jan[i] << ","
                  << d_front[i] << "," << d_nmax[i] << "," << d_Te[i] << "," << d_Ti[i] << ","
                  << d_Jem[i] << "," << d_ne[i] << "," << d_ni[i] << "\n";
        }
        // snaps CSV (long format)
        {
            std::ofstream f(outdir + "/" + name + "_snaps.csv");
            f << "snap,t,j,phi,n_e,n_i\n";
            for (size_t s = 0; s < s_t.size(); s++)
                for (size_t j = 0; j < s_phi[s].size(); j++)
                    f << s << "," << s_t[s] << "," << (j * 4) << "," << s_phi[s][j] << ","
                      << s_ne[s][j] << "," << s_ni[s][j] << "\n";
        }
        // summary JSON: expansion speed fit (t>=20ns, front>1e-4), SCL err, spike ratio
        double slope = 0;
        {
            double sx = 0, sy = 0, sxx = 0, sxy = 0; int m = 0;
            for (size_t i = 0; i < d_t.size(); i++)
                if (d_t[i] >= 20e-9 && d_front[i] > 1e-4) {
                    sx += d_t[i]; sy += d_front[i]; sxx += d_t[i] * d_t[i];
                    sxy += d_t[i] * d_front[i]; m++;
                }
            if (m > 5) slope = (m * sxy - sx * sy) / (m * sxx - sx * sx);
        }
        double scl_err = -1, spike = 1, Te_avg = 0, Ti_avg = 0; int mc = 0;
        {
            double sum = 0, mx = 0, med_sum = 0; std::vector<double> flat;
            for (size_t i = 0; i < d_t.size(); i++) {
                if (d_t[i] >= 25e-9 && d_t[i] <= std::min(58e-9, cfg.t_end)) {
                    double deff = std::max(cfg.d - d_front[i], 1e-4);
                    double js = relativistic_scl(d_V[i], deff);
                    if (js > 0) sum += std::fabs(d_J[i] - js) / js;
                    flat.push_back(d_J[i]);
                    Te_avg += d_Te[i]; Ti_avg += d_Ti[i]; mc++;
                }
            }
            if (mc > 0) {
                scl_err = sum / mc;
                Te_avg /= mc; Ti_avg /= mc;
                std::sort(flat.begin(), flat.end());
                double med = flat[flat.size() / 2];
                mx = *std::max_element(flat.begin(), flat.end());
                spike = med > 0 ? mx / med : 1;
            }
        }
        double nmax_all = d_nmax.empty() ? 0 : *std::max_element(d_nmax.begin(), d_nmax.end());
        std::ofstream f(outdir + "/" + name + ".json");
        f << std::scientific;
        f << "{\n \"wall_time_s\": " << wall_s
          << ",\n \"ms_per_step\": " << (wall_s / std::max<uint64_t>(step, 1) * 1e3)
          << ",\n \"expansion_speed_m_s\": " << slope
          << ",\n \"expansion_speed_cm_us\": " << slope / 1e4
          << ",\n \"scl_mean_rel_err_flat\": " << scl_err
          << ",\n \"spike_ratio_flat\": " << spike
          << ",\n \"Te_avg_flat\": " << Te_avg
          << ",\n \"Ti_avg_flat\": " << Ti_avg
          << ",\n \"n_max\": " << nmax_all
          << ",\n \"n_emit_total\": " << n_emit_total
          << ",\n \"n_abs_anode_e\": " << n_abs_anode_e
          << ",\n \"n_steps\": " << step
          << ",\n \"cfg\": {\"d\": " << cfg.d << ", \"nx\": " << cfg.nx
          << ", \"dt\": " << cfg.dt << ", \"t_end\": " << cfg.t_end
          << ", \"W\": " << cfg.W << ", \"n_nl\": " << cfg.n_nl
          << ", \"beta\": " << cfg.beta << ", \"seed\": " << cfg.seed << "}\n}\n";
    }
};

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <case> [outdir] [--estimate]\n", argv[0]);
        return 1;
    }
    std::string name = argv[1];
    std::string outdir = "results";
    bool estimate = false;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--estimate") estimate = true;
        else outdir = a;
    }
    Cfg cfg = make_cfg(name);
    uint64_t n_total = (uint64_t)std::llround(cfg.t_end / cfg.dt);
    Solver sim(cfg);
    auto t0 = std::chrono::steady_clock::now();
    if (estimate) {
        uint64_t n_cal = std::min<uint64_t>(500, n_total);
        for (uint64_t i = 0; i < n_cal; i++) sim.step_once();
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / n_cal;
        double est = ms * 1e-3 * n_total;
        std::printf("case '%s': %llu steps (dt=%.4f ps, nx=%d)\n  calibration %llu steps: %.2f ms/step\n"
                    "  => estimate ~%.1f min (~%.2f h) on this machine (lower bound)\n",
                    name.c_str(), (unsigned long long)n_total, cfg.dt * 1e12, cfg.nx,
                    (unsigned long long)n_cal, ms, est / 60.0, est / 3600.0);
        return 0;
    }
    for (uint64_t i = 0; i < n_total; i++) {
        sim.step_once();
        if ((i + 1) % 20000 == 0) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double ms = el / (i + 1) * 1e3;
            double eta = ms * 1e-3 * (n_total - i - 1);
            std::printf("  step %llu/%llu  t=%.2f ns  Ne=%zu Ni=%zu  %.2f ms/step  elapsed %.0f s  ETA ~%.1f min\n",
                        (unsigned long long)(i + 1), (unsigned long long)n_total, sim.t * 1e9,
                        sim.pe.size(), sim.pi.size(), ms, el, eta / 60.0);
            std::fflush(stdout);
        }
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::string cmd = std::string("mkdir -p ") + outdir;
    std::system(cmd.c_str());
    sim.write_outputs(outdir, name, wall);
    std::printf("[%s] done in %.1f s (%.2f ms/step) -> %s/%s.{csv,json}\n  ", name.c_str(), wall,
                wall / std::max<uint64_t>(sim.step, 1) * 1e3, outdir.c_str(), name.c_str());
    // print summary
    std::ifstream f(outdir + "/" + name + ".json");
    std::stringstream ss; ss << f.rdbuf();
    std::printf("%s\n", ss.str().c_str());
    return 0;
}
