// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file metricsTests.cpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Unit tests of the fixed space-time metrics (Liptai & Price 2019, Appendix C).
 */

#include "shambase/aliases_float.hpp"
#include "shambase/aliases_int.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/math.hpp"
#include "shambackends/typeAliasVec.hpp"
#include "shamcomm/logs.hpp"
#include "shamphys/metrics.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/shamtest.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <vector>

namespace {

    namespace gr = shamphys::metrics;

    using Tscal = f64;
    using Tvec  = f64_3;
    using Mat4  = shammath::mat<Tscal, 4, 4>;

    constexpr f64 pi = std::numbers::pi;

    /// Cartesian-like position of the Boyer-Lindquist point (r, theta, phi), eq. (C8)
    Tvec bl_to_cartesian(f64 a, f64 r, f64 theta, f64 phi) {
        f64 rc = std::sqrt(r * r + a * a);
        return {
            rc * std::sin(theta) * std::cos(phi),
            rc * std::sin(theta) * std::sin(phi),
            r * std::cos(theta)};
    }

    constexpr f64 inf = std::numeric_limits<f64>::infinity();

    /**
     * @brief max(acc, err) for error reductions, with a non-finite err giving +inf
     *
     * std::max(acc, NaN) returns acc, so a NaN error would be silently dropped by the
     * reduction and the test would pass.
     */
    f64 max_err(f64 acc, f64 err) { return std::isfinite(err) ? std::max(acc, err) : inf; }

    /**
     * @brief Error res normalised by scale, +inf if either is not finite
     *
     * scale == 0 is only accepted with an exactly zero residual (e.g. an off-diagonal entry
     * of g g^-1 where every product vanishes), instead of the NaN of 0 / 0.
     */
    f64 normalised_err(f64 res, f64 scale) {
        if (!std::isfinite(res) || !std::isfinite(scale)) {
            return inf;
        }
        if (scale == 0) {
            return (res == 0) ? 0 : inf;
        }
        return res / scale;
    }

    /// largest |component| of a 4x4 matrix (+inf if a component is not finite)
    f64 max_abs(const Mat4 &m) {
        f64 ret = 0;
        for (auto v : m.data) {
            ret = max_err(ret, std::abs(v));
        }
        return ret;
    }

    /// largest |a - b| over the components, relative to the largest |component| of a
    f64 max_rel_diff(const Mat4 &a, const Mat4 &b) {
        f64 ret = 0;
        for (int i = 0; i < 16; i++) {
            ret = max_err(ret, std::abs(a.data[i] - b.data[i]));
        }
        return normalised_err(ret, max_abs(a));
    }

    /**
     * @brief Error on g_{mu alpha} g^{alpha nu} = delta_mu^nu (eq. C19)
     *
     * Each entry is normalised by sum_alpha |g_{mu alpha}| |g^{alpha nu}|, the scale of the
     * round-off of the product, so that the error is comparable near and far from the horizon.
     */
    f64 inverse_error(const Mat4 &g, const Mat4 &ginv) {
        f64 ret = 0;
        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                f64 sum = 0, scale = 0;
                for (int al = 0; al < 4; al++) {
                    sum += g(mu, al) * ginv(al, nu);
                    scale += std::abs(g(mu, al) * ginv(al, nu));
                }
                ret = max_err(ret, normalised_err(std::abs(sum - (mu == nu ? 1. : 0.)), scale));
            }
        }
        return ret;
    }

    bool all_finite(const Mat4 &m) {
        return std::all_of(m.data.begin(), m.data.end(), [](f64 v) {
            return std::isfinite(v);
        });
    }

    /// Black hole spins tested (M = 1), from Schwarzschild to extremal Kerr
    const std::vector<f64> spins = {0., 0.3, 0.9, 0.999, 1.};

    /// Boyer-Lindquist radii tested, in units of the horizon radius r_+
    const std::vector<f64> radii_over_rplus = {1.01, 1.1, 1.5, 3., 10., 100.};

    /// Polar angles tested, including both poles (spin axis) and the equator
    const std::vector<f64> thetas = {0., 0.3, pi / 4, pi / 2, 2.2, pi};

    /// Azimuths tested
    const std::vector<f64> phis = {0., 1.1, 2.5, 4.};

    /// Call fct(a, r_over_rplus, pos) for every tested point outside the horizon
    template<class Fct>
    void for_each_test_point(Fct &&fct) {
        for (f64 a : spins) {
            f64 rplus = 1. + std::sqrt(1. - a * a);
            for (f64 rr : radii_over_rplus) {
                for (f64 th : thetas) {
                    for (f64 ph : phis) {
                        fct(a, rr, bl_to_cartesian(a, rr * rplus, th, ph));
                    }
                }
            }
        }
    }

    /// Kerr covariant metric, literal transcription of eqs. (C9) and (C11-C17)
    /// (singular on the spin axis, used away from it only)
    Mat4 kerr_gcov_paper(f64 M, f64 a, Tvec pos) {
        f64 x = pos.x(), y = pos.y(), z = pos.z();
        f64 R2 = x * x + y * y + z * z; // C12
        f64 r  = std::sqrt(
            (R2 - a * a
             + std::sqrt(
                 sycl::pown(R2 - a * a, 2) // C11
                 + 4 * a * a * z * z))
            / 2);
        f64 r2    = r * r;
        f64 rho2  = r2 + a * a * z * z / r2;                               // C13
        f64 Delta = r2 - 2 * M * r + a * a;                                // C7
        f64 sin2  = 1 - z * z / r2;                                        // C17
        f64 gtt   = -(1 - 2 * M * r / rho2);                               // C14
        f64 gpp   = (r2 + a * a + 2 * M * r * a * a * sin2 / rho2) * sin2; // C15
        f64 gtp   = -2 * M * r * a * sin2 / rho2;                          // C16
        f64 w2    = x * x + y * y;
        f64 ra    = a * a + r2;
        f64 brk   = 1 - z * z * ra / (r2 * rho2);

        Mat4 g{};
        g(0, 0) = gtt;
        g(1, 0) = g(0, 1) = -y / w2 * gtp;
        g(2, 0) = g(0, 2) = x / w2 * gtp;
        g(3, 0) = g(0, 3) = 0;
        g(1, 1)           = r2 * x * x / (rho2 * Delta) + gpp * sycl::pown(y / w2, 2)
                            + x * x * z * z / (rho2 * (r2 - z * z));
        g(2, 2)           = r2 * y * y / (rho2 * Delta) + gpp * sycl::pown(x / w2, 2)
                            + y * y * z * z / (rho2 * (r2 - z * z));
        g(3, 3)           = z * z * ra * ra / (r2 * rho2 * Delta) + rho2 / (r2 - z * z) * brk * brk;
        g(1, 2) = g(2, 1) = r2 * x * y / (rho2 * Delta) - gpp * x * y / (w2 * w2)
                            + x * y * z * z / (rho2 * (r2 - z * z));
        g(1, 3) = g(3, 1) = ra * x * z / (rho2 * Delta) - x * z / (r2 - z * z) * brk;
        g(2, 3) = g(3, 2) = ra * y * z / (rho2 * Delta) - y * z / (r2 - z * z) * brk;
        return g;
    }

    /// Kerr contravariant metric, literal transcription of eqs. (C10) and (C11-C17)
    Mat4 kerr_gcon_paper(f64 M, f64 a, Tvec pos) {
        f64 x = pos.x(), y = pos.y(), z = pos.z();
        f64 R2 = x * x + y * y + z * z;
        f64 r  = std::sqrt(
            (R2 - a * a + std::sqrt(sycl::pown(R2 - a * a, 2) + 4 * a * a * z * z)) / 2);
        f64 r2    = r * r;
        f64 rho2  = r2 + a * a * z * z / r2;
        f64 Delta = r2 - 2 * M * r + a * a;
        f64 sin2  = 1 - z * z / r2;
        f64 gtt   = -(1 - 2 * M * r / rho2);
        f64 gpp   = (r2 + a * a + 2 * M * r * a * a * sin2 / rho2) * sin2;
        f64 gtp   = -2 * M * r * a * sin2 / rho2;
        f64 D     = gtp * gtp - gpp * gtt;
        f64 ra    = a * a + r2;

        Mat4 g{};
        g(0, 0) = -gpp / D;
        g(1, 0) = g(0, 1) = -y * gtp / D;
        g(2, 0) = g(0, 2) = x * gtp / D;
        g(3, 0) = g(0, 3) = 0;
        g(1, 1)           = r2 * x * x * Delta / (rho2 * ra * ra) - y * y * gtt / D
                            + x * x * z * z / (rho2 * (r2 - z * z));
        g(2, 2)           = r2 * y * y * Delta / (rho2 * ra * ra) - x * x * gtt / D
                            + y * y * z * z / (rho2 * (r2 - z * z));
        g(3, 3)           = (r2 - z * z) / rho2 + z * z * Delta / (r2 * rho2);
        g(1, 2) = g(2, 1) = r2 * x * y * Delta / (rho2 * ra * ra) + x * y * gtt / D
                            + x * y * z * z / (rho2 * (r2 - z * z));
        g(1, 3) = g(3, 1) = -x * z / rho2 + x * z * Delta / (rho2 * ra);
        g(2, 3) = g(3, 2) = -y * z / rho2 + y * z * Delta / (rho2 * ra);
        return g;
    }

    /// 4x4 rotation by psi about the z axis (identity on t)
    Mat4 rotation_z(f64 psi) {
        Mat4 L{};
        L(0, 0) = 1;
        L(1, 1) = std::cos(psi);
        L(1, 2) = -std::sin(psi);
        L(2, 1) = std::sin(psi);
        L(2, 2) = std::cos(psi);
        L(3, 3) = 1;
        return L;
    }

    Mat4 matmul(const Mat4 &A, const Mat4 &B) {
        Mat4 C{};
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                for (int k = 0; k < 4; k++) {
                    C(i, j) += A(i, k) * B(k, j);
                }
            }
        }
        return C;
    }

    Mat4 transpose(const Mat4 &A) {
        Mat4 T{};
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 4; j++) {
                T(i, j) = A(j, i);
            }
        }
        return T;
    }

} // namespace

NEW_TEST(Unittest, "shamphys/metrics/inverse_adjugate", 1) {

    // a generic (non symmetric) matrix: A inv(A) = inv(A) A = I and det matches
    std::mt19937 eng(0x5eed);
    std::uniform_real_distribution<f64> dist(-1, 1);

    f64 err = 0;
    for (u32 n = 0; n < 100; n++) {
        Mat4 A{};
        for (auto &v : A.data) {
            v = dist(eng);
        }
        Mat4 Ainv = gr::inverse_adjugate(A);
        err       = max_err(max_err(err, inverse_error(A, Ainv)), inverse_error(Ainv, A));
    }
    REQUIRE_FLOAT_EQUAL_NAMED("random 4x4: A adj(A)/det(A) = I", err, 0., 1e-12);

    // determinant of a known matrix
    Mat4 B{};
    B(0, 0) = 2;
    B(1, 1) = 3;
    B(2, 2) = 5;
    B(3, 3) = 7;
    B(0, 3) = 1;
    B(3, 0) = 1;
    REQUIRE_FLOAT_EQUAL(gr::determinant(B), 2. * 3 * 5 * 7 - 3. * 5, 1e-13);
}

NEW_TEST(Unittest, "shamphys/metrics/gcov_gcon_identity", 1) {

    // eq. (C19), g_{mu alpha} g^{alpha nu} = delta, down to 1.01 r_+, both inverses
    f64 err_adj_kerr = 0, err_ana_kerr = 0, err_adj_schw = 0, err_ana_schw = 0;
    f64 err_adj_mink = 0, err_ana_mink = 0;
    bool finite = true;

    for_each_test_point([&](f64 a, f64 rr, Tvec pos) {
        gr::KerrBLCartesian<f64> kerr{.M = 1., .a = a};
        Mat4 g       = gr::gcovar(kerr, pos);
        finite       = finite && all_finite(g);
        err_adj_kerr = max_err(err_adj_kerr, inverse_error(g, gr::gcontra_adjugate(kerr, pos)));
        err_ana_kerr = max_err(err_ana_kerr, inverse_error(g, gr::gcontra_analytic(kerr, pos)));

        if (a == 0.) {
            gr::SchwarzschildCartesian<f64> schw{1.};
            Mat4 gs = gr::gcovar(schw, pos);
            err_adj_schw
                = max_err(err_adj_schw, inverse_error(gs, gr::gcontra_adjugate(schw, pos)));
            err_ana_schw
                = max_err(err_ana_schw, inverse_error(gs, gr::gcontra_analytic(schw, pos)));

            gr::Minkowski<f64> mink{};
            Mat4 gm = gr::gcovar(mink, pos);
            err_adj_mink
                = max_err(err_adj_mink, inverse_error(gm, gr::gcontra_adjugate(mink, pos)));
            err_ana_mink
                = max_err(err_ana_mink, inverse_error(gm, gr::gcontra_analytic(mink, pos)));
        }
    });

    shamcomm::logs::raw_ln(
        sham::format(
            "max normalised error on g g^-1 = I (adjugate / analytic):\n"
            "  Kerr          {:.3e} / {:.3e}\n"
            "  Schwarzschild {:.3e} / {:.3e}\n"
            "  Minkowski     {:.3e} / {:.3e}",
            err_adj_kerr,
            err_ana_kerr,
            err_adj_schw,
            err_ana_schw,
            err_adj_mink,
            err_ana_mink));

    REQUIRE_NAMED("Kerr metric finite everywhere (axis included)", finite);
    // The tolerances follow the conditioning: the worst point is a = M at 1.01 r_+ on the axis,
    // where g_{mu nu} has entries ~ 1/Delta = 1e4 and g^{mu nu} entries ~ Delta, so the
    // round-off of the components (~ eps r / (r - r_+) ~ 4e-14, checked against a 50 digit
    // evaluation, which satisfies the identity to 1e-45) is amplified in the product. Measured
    // on Apple M (AdaptiveCpp OpenMP): analytic 6.5e-12, adjugate 3.4e-8 (cancellation in the
    // cofactors, see metric_utils.hpp).
    REQUIRE_FLOAT_EQUAL_NAMED("Kerr adjugate", err_adj_kerr, 0., 1e-6);
    REQUIRE_FLOAT_EQUAL_NAMED("Kerr analytic", err_ana_kerr, 0., 5e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("Schwarzschild adjugate", err_adj_schw, 0., 1e-13);
    REQUIRE_FLOAT_EQUAL_NAMED("Schwarzschild analytic", err_ana_schw, 0., 1e-13);
    REQUIRE_FLOAT_EQUAL_NAMED("Minkowski adjugate", err_adj_mink, 0., 1e-15);
    REQUIRE_FLOAT_EQUAL_NAMED("Minkowski analytic", err_ana_mink, 0., 1e-15);
}

NEW_TEST(Unittest, "shamphys/metrics/kerr_matches_paper_C9_C10", 1) {

    // the regular form of the Kerr metric equals the literal eqs. (C9-C10) away from the axis
    f64 err_cov = 0, err_con = 0, err_r = 0;

    for_each_test_point([&](f64 a, f64 rr, Tvec pos) {
        if (pos.x() * pos.x() + pos.y() * pos.y() < 1e-6 * sham::dot(pos, pos)) {
            return; // eqs. (C9-C10) are singular on the axis
        }
        gr::KerrBLCartesian<f64> kerr{.M = 1., .a = a};
        err_cov
            = max_err(err_cov, max_rel_diff(kerr_gcov_paper(1., a, pos), gr::gcovar(kerr, pos)));
        err_con = max_err(
            err_con, max_rel_diff(kerr_gcon_paper(1., a, pos), gr::gcontra_analytic(kerr, pos)));
    });

    // eq. (C11): the Boyer-Lindquist radius is recovered from (x, y, z)
    for (f64 a : spins) {
        gr::KerrBLCartesian<f64> kerr{.M = 1., .a = a};
        for (f64 r : {0.5, 1., 2., 7.}) {
            for (f64 th : thetas) {
                Tvec pos = bl_to_cartesian(a, r, th, 0.4);
                err_r    = max_err(err_r, std::abs(kerr.r_bl(pos.x(), pos.y(), pos.z()) / r - 1));
            }
        }
    }

    // the literal eqs. compute Delta = r^2 - 2Mr + a^2, which loses ~ eps M^2 / Delta near the
    // horizon (measured: 4e-12 at 1.01 r_+, a = M)
    REQUIRE_FLOAT_EQUAL_NAMED("g_munu vs eq. (C9)", err_cov, 0., 5e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("g^munu vs eq. (C10)", err_con, 0., 5e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("r_BL vs eq. (C11)", err_r, 0., 1e-14);
}

NEW_TEST(Unittest, "shamphys/metrics/limits", 1) {

    f64 err_kerr_schw_cov = 0, err_kerr_schw_con = 0, err_flat = 0;

    gr::Minkowski<f64> mink{};

    for_each_test_point([&](f64 a, f64 rr, Tvec pos) {
        if (a != 0.) {
            return;
        }
        // Kerr with a = 0 is Schwarzschild
        gr::KerrBLCartesian<f64> kerr{.M = 1., .a = 0.};
        gr::SchwarzschildCartesian<f64> schw{1.};
        err_kerr_schw_cov = max_err(
            err_kerr_schw_cov, max_rel_diff(gr::gcovar(schw, pos), gr::gcovar(kerr, pos)));
        err_kerr_schw_con = max_err(
            err_kerr_schw_con,
            max_rel_diff(gr::gcontra_analytic(schw, pos), gr::gcontra_analytic(kerr, pos)));

        // M -> 0 gives Minkowski (for any a: flat space in oblate spheroidal coordinates)
        for (f64 a0 : {0., 0.5, 1.}) {
            gr::KerrBLCartesian<f64> flat_kerr{.M = 0., .a = a0};
            err_flat = max_err(
                err_flat, max_rel_diff(gr::gcovar(mink, pos), gr::gcovar(flat_kerr, pos)));
            err_flat = max_err(
                err_flat,
                max_rel_diff(
                    gr::gcontra_analytic(mink, pos), gr::gcontra_analytic(flat_kerr, pos)));
        }
        gr::SchwarzschildCartesian<f64> flat_schw{0.};
        err_flat
            = max_err(err_flat, max_rel_diff(gr::gcovar(mink, pos), gr::gcovar(flat_schw, pos)));
        err_flat = max_err(
            err_flat,
            max_rel_diff(gr::gcontra_analytic(mink, pos), gr::gcontra_analytic(flat_schw, pos)));
    });

    REQUIRE_FLOAT_EQUAL_NAMED("Kerr(a=0) == Schwarzschild, g_munu", err_kerr_schw_cov, 0., 1e-14);
    REQUIRE_FLOAT_EQUAL_NAMED("Kerr(a=0) == Schwarzschild, g^munu", err_kerr_schw_con, 0., 1e-14);
    REQUIRE_FLOAT_EQUAL_NAMED("M = 0 gives Minkowski", err_flat, 0., 1e-15);

    // horizon radii
    // (the REQUIRE macros format their stringified arguments, so no braces inside them)
    f64 rh_kerr_a0 = gr::KerrBLCartesian<f64>{.M = 1., .a = 0.}.horizon_radius();
    f64 rh_kerr_a1 = gr::KerrBLCartesian<f64>{.M = 1., .a = 1.}.horizon_radius();
    f64 rh_schw_m3 = gr::SchwarzschildCartesian<f64>{3.}.horizon_radius();
    REQUIRE_FLOAT_EQUAL(rh_kerr_a0, 2., 1e-15);
    REQUIRE_FLOAT_EQUAL(rh_kerr_a1, 1., 1e-15);
    REQUIRE_FLOAT_EQUAL(rh_schw_m3, 6., 1e-15);
}

NEW_TEST(Unittest, "shamphys/metrics/sqrt_minus_g", 1) {

    // sqrt(-g) = 1 in the Cartesian coordinates of Appendices C1 and C2. The metrics return it
    // exactly; here the numerical det(g_{mu nu}) of the implemented g_{mu nu} is checked
    // against it. Near the horizon the determinant of delta_ij + O(1/Delta) k_i k_j cancels
    // terms of order 1/Delta^2, so the check is split: tight away from the horizon, loose near.
    f64 err_far = 0, err_near = 0;
    bool exact = true;

    auto check = [&](const auto &metric, f64 rr, Tvec pos) {
        exact   = exact && (gr::sqrt_minus_g(metric, pos) == 1.);
        f64 err = std::abs(std::sqrt(-gr::determinant(gr::gcovar(metric, pos))) - 1);
        if (rr >= 3.) {
            err_far = max_err(err_far, err);
        } else {
            err_near = max_err(err_near, err);
        }
    };

    for_each_test_point([&](f64 a, f64 rr, Tvec pos) {
        check(gr::KerrBLCartesian<f64>{.M = 1., .a = a}, rr, pos);
        if (a == 0.) {
            check(gr::SchwarzschildCartesian<f64>{1.}, rr, pos);
        }
    });
    check(gr::Minkowski<f64>{}, 10., Tvec{1., 2., 3.});

    shamcomm::logs::raw_ln(
        sham::format(
            "max |sqrt(-det g) - 1|: r >= 3 r_+ {:.3e}, 1.01 r_+ <= r < 3 r_+ {:.3e}",
            err_far,
            err_near));

    REQUIRE_NAMED("sqrt_minus_g returns exactly 1", exact);
    REQUIRE_FLOAT_EQUAL_NAMED("sqrt(-det g) = 1, r >= 3 r_+", err_far, 0., 1e-13);
    REQUIRE_FLOAT_EQUAL_NAMED("sqrt(-det g) = 1, r < 3 r_+", err_near, 0., 1e-4);
}

NEW_TEST(Unittest, "shamphys/metrics/derivatives", 1) {

    // dual-number derivatives against:
    //  - the analytic Schwarzschild derivatives (Appendix C3), to round-off
    //  - centred finite differences (eq. C18), to truncation / round-off accuracy
    f64 err_schw_ana = 0, err_kerr_fd = 0, err_schw_fd = 0;
    f64 err_val = 0;

    auto rel_err_derivs = [](const std::array<Mat4, 3> &d1, const std::array<Mat4, 3> &d2) {
        f64 scale = 0, diff = 0;
        for (int i = 0; i < 3; i++) {
            scale = max_err(scale, max_abs(d1[i]));
            for (int k = 0; k < 16; k++) {
                diff = max_err(diff, std::abs(d1[i].data[k] - d2[i].data[k]));
            }
        }
        return normalised_err(diff, scale);
    };

    for_each_test_point([&](f64 a, f64 rr, Tvec pos) {
        f64 eps = 1e-5 * std::sqrt(sham::dot(pos, pos));

        gr::KerrBLCartesian<f64> kerr{.M = 1., .a = a};
        Mat4 g{};
        std::array<Mat4, 3> dg{};
        gr::gcov_and_derivatives(kerr, pos, g, dg);
        err_val = max_err(err_val, max_rel_diff(gr::gcovar(kerr, pos), g));
        err_kerr_fd
            = max_err(err_kerr_fd, rel_err_derivs(dg, gr::dgcovar_dx_centered(kerr, pos, eps)));

        if (a == 0.) {
            gr::SchwarzschildCartesian<f64> schw{1.};
            auto dgs     = gr::dgcovar_dx(schw, pos);
            err_schw_ana = max_err(
                err_schw_ana,
                rel_err_derivs(dgs, schw.dgcovar_dx_analytic(pos.x(), pos.y(), pos.z())));
            err_schw_fd = max_err(
                err_schw_fd, rel_err_derivs(dgs, gr::dgcovar_dx_centered(schw, pos, eps)));
        }
    });

    shamcomm::logs::raw_ln(
        sham::format(
            "derivatives, max relative error: Schwarzschild dual vs analytic {:.3e}, "
            "vs centred differences: Schwarzschild {:.3e}, Kerr {:.3e}",
            err_schw_ana,
            err_schw_fd,
            err_kerr_fd));

    // not bitwise: dual divisions multiply by the inverse (measured 1.6e-14 near the horizon)
    REQUIRE_FLOAT_EQUAL_NAMED("dual evaluation gives the same metric", err_val, 0., 1e-13);
    REQUIRE_FLOAT_EQUAL_NAMED("Schwarzschild: dual vs analytic", err_schw_ana, 0., 1e-13);
    REQUIRE_FLOAT_EQUAL_NAMED("Schwarzschild: dual vs eq. (C18)", err_schw_fd, 0., 1e-5);
    REQUIRE_FLOAT_EQUAL_NAMED("Kerr: dual vs eq. (C18)", err_kerr_fd, 0., 1e-5);

    // Minkowski: all derivatives vanish
    auto dgm = gr::dgcovar_dx(gr::Minkowski<f64>{}, Tvec{1., -2., 0.5});
    f64 sum  = 0;
    for (auto &d : dgm) {
        sum += max_abs(d);
    }
    REQUIRE_EQUAL(sum, 0.);
}

NEW_TEST(Unittest, "shamphys/metrics/axis_regularity", 1) {

    // on the spin axis, the metric is finite and continuous with its neighbourhood
    f64 err     = 0;
    bool finite = true;
    for (f64 a : spins) {
        gr::KerrBLCartesian<f64> kerr{.M = 1., .a = a};
        for (f64 z : {-30., -2.5, 2.5, 30.}) {
            Tvec on_axis{0., 0., z};
            Tvec near_axis{1e-7, -2e-7, z};
            Mat4 g0 = gr::gcovar(kerr, on_axis);
            std::array<Mat4, 3> dg0{};
            Mat4 tmp{};
            gr::gcov_and_derivatives(kerr, on_axis, tmp, dg0);
            finite = finite && all_finite(g0) && all_finite(gr::gcontra_analytic(kerr, on_axis))
                     && all_finite(dg0[0]) && all_finite(dg0[1]) && all_finite(dg0[2]);
            err    = max_err(err, max_rel_diff(g0, gr::gcovar(kerr, near_axis)));
            err    = max_err(
                err,
                max_rel_diff(
                    gr::gcontra_analytic(kerr, on_axis), gr::gcontra_analytic(kerr, near_axis)));
        }
    }
    REQUIRE_NAMED("Kerr metric and derivatives finite on the axis", finite);
    REQUIRE_FLOAT_EQUAL_NAMED("continuity across the axis", err, 0., 1e-6);
}

NEW_TEST(Unittest, "shamphys/metrics/symmetries", 1) {

    // reflection z -> -z: g(x, y, -z) = P g(x, y, z) P, P = diag(1, 1, 1, -1)
    // rotation about z:   g(L x) = L g(x) L^T
    f64 err_refl = 0, err_rot = 0;

    Mat4 L  = rotation_z(0.7);
    Mat4 Lt = transpose(L);

    auto check = [&](const auto &metric, Tvec pos) {
        Mat4 g = gr::gcovar(metric, pos);

        Mat4 gr_ = gr::gcovar(metric, Tvec{pos.x(), pos.y(), -pos.z()});
        Mat4 Pg  = g;
        for (int mu = 0; mu < 3; mu++) {
            Pg(mu, 3) = -Pg(mu, 3);
            Pg(3, mu) = -Pg(3, mu);
        }
        err_refl = max_err(err_refl, max_rel_diff(Pg, gr_));

        f64 c = std::cos(0.7), s = std::sin(0.7);
        Tvec pos_rot{c * pos.x() - s * pos.y(), s * pos.x() + c * pos.y(), pos.z()};
        err_rot
            = max_err(err_rot, max_rel_diff(matmul(matmul(L, g), Lt), gr::gcovar(metric, pos_rot)));
    };

    for_each_test_point([&](f64 a, f64 rr, Tvec pos) {
        check(gr::KerrBLCartesian<f64>{.M = 1., .a = a}, pos);
        if (a == 0.) {
            check(gr::SchwarzschildCartesian<f64>{1.}, pos);
        }
    });

    // both checks compare two independently evaluated points, so the residual is round-off that
    // depends on the toolchain (reflection measured 4.5e-14 on the conda AdaptiveCpp CI lane)
    REQUIRE_FLOAT_EQUAL_NAMED("reflection z -> -z", err_refl, 0., 1e-12);
    REQUIRE_FLOAT_EQUAL_NAMED("rotation about z", err_rot, 0., 1e-12);
}

NEW_TEST(Unittest, "shamphys/metrics/decomposition_3p1", 1) {

    // eq. (11) identities, and the known lapse and shift of Schwarzschild and Kerr
    f64 err_gtt = 0, err_gamma_inv = 0, err_beta_low = 0;
    f64 err_alpha = 0, err_beta = 0;

    for_each_test_point([&](f64 a, f64 rr, Tvec pos) {
        gr::KerrBLCartesian<f64> kerr{.M = 1., .a = a};
        Mat4 g = gr::gcovar(kerr, pos);
        auto d = gr::decompose_3p1(kerr, pos);

        // g_tt = -alpha^2 + beta_i beta^i
        err_gtt = max_err(
            err_gtt,
            std::abs(-d.alpha * d.alpha + sham::dot(d.beta_up, d.beta_down) - g(0, 0))
                / std::max(1., std::abs(g(0, 0))));

        // gamma_ij gamma^jk = delta_i^k and beta_i = gamma_ij beta^j
        for (int i = 0; i < 3; i++) {
            f64 bl = 0;
            for (int k = 0; k < 3; k++) {
                f64 sum = 0, scale = 0;
                for (int j = 0; j < 3; j++) {
                    sum += d.gamma_down(i, j) * d.gamma_up(j, k);
                    scale += std::abs(d.gamma_down(i, j) * d.gamma_up(j, k));
                }
                err_gamma_inv = max_err(
                    err_gamma_inv, normalised_err(std::abs(sum - (i == k ? 1. : 0.)), scale));
                bl += d.gamma_down(i, k) * d.beta_up[k];
            }
            err_beta_low = max_err(err_beta_low, std::abs(bl - d.beta_down[i]));
        }

        // Kerr: alpha^2 = rho^2 Delta / Sigma^2, beta^i = -omega l^i, omega = 2 M a r / Sigma^2
        f64 r      = kerr.r_bl(pos.x(), pos.y(), pos.z());
        f64 r2     = r * r;
        f64 rho2   = r2 + a * a * pos.z() * pos.z() / r2;
        f64 Delta  = r2 - 2 * r + a * a;
        f64 sin2   = (pos.x() * pos.x() + pos.y() * pos.y()) / (r2 + a * a);
        f64 Sigma2 = sycl::pown(r2 + a * a, 2) - a * a * Delta * sin2;
        f64 omega  = 2 * a * r / Sigma2;
        err_alpha  = max_err(err_alpha, std::abs(d.alpha / std::sqrt(rho2 * Delta / Sigma2) - 1));
        Tvec beta_ref{omega * pos.y(), -omega * pos.x(), 0.};
        // beta^i is a coordinate velocity (|beta| < 1 here), compare it in absolute terms
        err_beta = max_err(err_beta, sycl::length(d.beta_up - beta_ref));
    });

    // Schwarzschild: alpha = sqrt(1 - 2M/r), beta = 0
    f64 err_schw = 0;
    gr::SchwarzschildCartesian<f64> schw{1.};
    for (f64 r : {2.02, 3., 10.}) {
        Tvec pos = bl_to_cartesian(0., r, 0.9, 2.);
        auto d   = gr::decompose_3p1(schw, pos);
        err_schw = max_err(err_schw, std::abs(d.alpha - std::sqrt(1 - 2 / r)));
        err_schw = max_err(err_schw, sycl::length(d.beta_up));
    }

    REQUIRE_FLOAT_EQUAL_NAMED("g_tt = -alpha^2 + beta_i beta^i", err_gtt, 0., 1e-13);
    // same conditioning as in gcov_gcon_identity (measured 7.4e-12 and 8.1e-13)
    REQUIRE_FLOAT_EQUAL_NAMED("gamma_ij gamma^jk = delta", err_gamma_inv, 0., 5e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("beta_i = gamma_ij beta^j", err_beta_low, 0., 1e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("Kerr lapse", err_alpha, 0., 1e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("Kerr shift (frame dragging)", err_beta, 0., 1e-11);
    REQUIRE_FLOAT_EQUAL_NAMED("Schwarzschild lapse and shift", err_schw, 0., 1e-13);
}

NEW_TEST(Unittest, "shamphys/metrics/device_kernel", 1) {

    // the metric library runs in device code and gives the host result
    using Metric = gr::KerrBLCartesian<f64>;
    Metric kerr{.M = 1., .a = 0.9};

    std::vector<Tvec> positions;
    for_each_test_point([&](f64 a, f64 rr, Tvec pos) {
        if (a == 0.9) {
            positions.push_back(pos);
        }
    });

    u32 N                        = positions.size();
    constexpr u32 nval_per_point = 16 * 6; // gcov, 2 x gcon, 3 derivatives
    auto dev_sched               = shamsys::instance::get_compute_scheduler_ptr();

    sham::DeviceBuffer<Tvec> pos_buf(N, dev_sched);
    pos_buf.copy_from_stdvec(positions);
    sham::DeviceBuffer<f64> out_buf(N * nval_per_point, dev_sched);

    const auto &pos_buf_const = pos_buf;

    sham::kernel_call(
        dev_sched->get_queue(),
        sham::MultiRef{pos_buf_const},
        sham::MultiRef{out_buf},
        N,
        [kerr](u32 i, const Tvec *__restrict pos, f64 *__restrict out) {
            Mat4 g{};
            std::array<Mat4, 3> dg{};
            gr::gcov_and_derivatives(kerr, pos[i], g, dg);
            Mat4 ginv     = gr::gcontra(kerr, pos[i]);
            Mat4 ginv_adj = gr::inverse_adjugate(g);

            f64 *o = out + i * nval_per_point;
            for (int k = 0; k < 16; k++) {
                o[k]      = g.data[k];
                o[16 + k] = ginv.data[k];
                o[32 + k] = ginv_adj.data[k];
                o[48 + k] = dg[0].data[k];
                o[64 + k] = dg[1].data[k];
                o[80 + k] = dg[2].data[k];
            }
        });

    std::vector<f64> out = out_buf.copy_to_stdvec();

    f64 err = 0;
    for (u32 i = 0; i < N; i++) {
        Mat4 g        = gr::gcovar(kerr, positions[i]);
        Mat4 ginv     = gr::gcontra(kerr, positions[i]);
        Mat4 ginv_adj = gr::gcontra_adjugate(kerr, positions[i]);
        auto dg       = gr::dgcovar_dx(kerr, positions[i]);

        std::array<const Mat4 *, 6> ref{&g, &ginv, &ginv_adj, &dg[0], &dg[1], &dg[2]};
        for (u32 m = 0; m < 6; m++) {
            f64 scale = max_abs(*ref[m]);
            for (int k = 0; k < 16; k++) {
                err = max_err(
                    err,
                    normalised_err(
                        std::abs(out[i * nval_per_point + 16 * m + k] - ref[m]->data[k]), scale));
            }
        }
    }

    // not bitwise: the device compiler may contract operations differently (fma), and the
    // near-horizon points amplify the difference (measured 5e-12, host vs OpenMP device)
    REQUIRE_FLOAT_EQUAL_NAMED("device == host", err, 0., 1e-10);
}
