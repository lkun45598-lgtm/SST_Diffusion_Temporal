// Equal-weight Gaussian mixtures with a common within-site scale.
#include <algorithm>
#include <cmath>

static double abs_expectation(double x, double s) {
    const double z = x / s;
    return x * std::erf(z * 0.7071067811865475) + s * .7978845608028654 * std::exp(-.5 * z * z);
}

static double cdf(double x) {
    return .5 * std::erfc(-.7071067811865475 * x);
}

// e is the location minus the observation. u contains zero-mean member offsets.
// flags = 0 computes CRPS and NLL, 1 adds tail probability and CDF, 3 skips CRPS.
extern "C" void forecast(long n, int k, double a, double b, const double* u, const double* e,
                         const double* scale, double* out, int flags) {
    for (long i = 0; i < n; ++i) {
        const double* x = u + i * k;
        const double s = scale[i] * b;
        double loss = 0, risk = 0, probability = 0;
        double z[32], mx = -1e280, sum = 0;
        for (int j = 0; j < k; ++j) {
            const double q = a * x[j], v = e[i] + q;
            if (flags != 3) {
                loss += abs_expectation(v, s) / k;
                loss -= s * .5641895835477563 / (k * k);
                for (int l = 0; l < j; ++l) {
                    loss -= abs_expectation(q - a * x[l], 1.4142135623730951 * s) / (k * k);
                }
            }
            z[j] = -.5 * (v / s) * (v / s);
            mx = std::max(mx, z[j]);
            if (flags == 1) {
                risk += cdf((q - 1.) / s) + cdf((-q - 1.) / s);
                probability += cdf(-v / s);
            }
        }
        for (int j = 0; j < k; ++j) {
            sum += std::exp(z[j] - mx);
        }
        out[4 * i] = loss;
        out[4 * i + 1] = .9189385332046727 + std::log(s) - mx - std::log(sum / k);
        out[4 * i + 2] = risk / k;
        out[4 * i + 3] = probability / k;
    }
}

// Component quantiles bracket each mixture quantile.
extern "C" void quantiles(long n, int k, const double* x, const double* sig, double* out) {
    constexpr double q[] = {.05, .10, .90, .95};
    constexpr double g[] = {-1.64485362695147, -1.28155156554460, 1.28155156554460, 1.64485362695147};
    for (long i = 0; i < n; ++i) {
        const double* u = x + i * k;
        const double s = sig[i];
        const auto [mn, mx] = std::minmax_element(u, u + k);
        for (int l = 0; l < 4; ++l) {
            double lo = *mn + g[l] * s, hi = *mx + g[l] * s;
            for (int it = 0; it < 32; ++it) {
                const double mid = .5 * (lo + hi);
                double p = 0;
                for (int j = 0; j < k; ++j) {
                    p += cdf((mid - u[j]) / s);
                }
                if (p < q[l] * k) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            out[i * 4 + l] = .5 * (lo + hi);
        }
    }
}

// Integrate over the disk in principal axes. z = tau * sin(theta) removes the
// endpoint singularity. The weights include the Jacobian and normalizing factor.
extern "C" void front(long n, const double* x, const double* y, const double* sx, const double* sy,
                      int nodes, const double* gx, const double* gy, const double* gw,
                      double* out, int threads) {
    constexpr double isq = 0.70710678118654752440;
#ifdef _OPENMP
#pragma omp parallel for num_threads(threads) schedule(static)
#else
    (void)threads;
#endif
    for (long i = 0; i < n; ++i) {
        double p = 0;
        for (int k = 0; k < 8; ++k) {
            const double u = x[8 * i + k], v = y[8 * i + k];
            double z = 0;
            for (int j = 0; j < nodes; ++j) {
                const double e = (gx[j] - u) / sx[i];
                if (std::abs(e) > 10) continue;
                z += gw[j] * std::exp(-.5 * e * e) *
                     (std::erf((gy[j] - v) * isq / sy[i]) + std::erf((gy[j] + v) * isq / sy[i]));
            }
            p += z / sx[i];
        }
        out[i] = 1 - p / 8;
    }
}
