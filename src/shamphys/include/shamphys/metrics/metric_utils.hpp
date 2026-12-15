// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#pragma once

/**
 * @file metric_utils.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Generic operations on a fixed space-time metric, usable in device code.
 *
 * A metric type (Minkowski, SchwarzschildCartesian, KerrBLCartesian) provides
 * - `template<class U> shammath::mat<U, 4, 4> gcovar(U x, U y, U z) const` (covariant metric),
 * - `template<class U> shammath::mat<U, 4, 4> gcontra_analytic(U x, U y, U z) const`,
 * - `template<class U> U sqrt_minus_g(U x, U y, U z) const`,
 * - `Tscal horizon_radius() const`,
 *
 * where `U` is either the plain scalar type or a shammath::DualNumber. This file builds on it:
 * the adjugate inverse of Liptai & Price (2019, MNRAS 485, 819), Appendix C4, eqs. (C19-C20),
 * the 3+1 decomposition of eq. (11), the exact metric derivatives obtained with dual numbers,
 * and the centred finite differences of Appendix C3, eq. (C18), kept as a cross-check.
 *
 * Choice of the inverse metric. The paper (Appendix C4) uses the adjugate inverse by default,
 * having found it more accurate than its analytic eq. (C10) near the horizon. With the regular
 * forms of the metrics used here the opposite holds: the spatial metric is
 * \f$ \delta_{ij} + O(1/\Delta)\, k_i k_j \f$, so the cofactors of the adjugate cancel terms of
 * order \f$ 1/\Delta^2 \f$. In the unit tests, at \f$ 1.01\, r_+ \f$ for \f$ a \to M \f$,
 * \f$ g_{\mu\alpha} g^{\alpha\nu} = \delta_\mu^\nu \f$ holds to \f$ \sim 10^{-8} \f$ with the
 * adjugate and to \f$ \sim 10^{-11} \f$ with the analytic inverse. gcontra() therefore returns the
 * analytic inverse; gcontra_adjugate() is kept for metrics without one and as a cross-check. For
 * the same reason \f$ \sqrt{-g} \f$ is taken from the metric (exactly 1 for the metrics of
 * Appendix C) and not from \f$ \det g_{\mu\nu} \f$.
 */

#include "shambackends/sycl.hpp"
#include "shammath/DualNumber.hpp"
#include "shammath/matrix.hpp"
#include <array>

namespace shamphys::metrics {

    /// Determinant of a 3x3 matrix
    template<class T>
    inline T determinant(const shammath::mat<T, 3, 3> &m) {
        return m(0, 0) * (m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1))
               - m(0, 1) * (m(1, 0) * m(2, 2) - m(1, 2) * m(2, 0))
               + m(0, 2) * (m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0));
    }

    /// Determinant of a 4x4 matrix (Laplace expansion on 2x2 minors)
    template<class T>
    inline T determinant(const shammath::mat<T, 4, 4> &m) {
        T s0 = m(0, 0) * m(1, 1) - m(1, 0) * m(0, 1);
        T s1 = m(0, 0) * m(1, 2) - m(1, 0) * m(0, 2);
        T s2 = m(0, 0) * m(1, 3) - m(1, 0) * m(0, 3);
        T s3 = m(0, 1) * m(1, 2) - m(1, 1) * m(0, 2);
        T s4 = m(0, 1) * m(1, 3) - m(1, 1) * m(0, 3);
        T s5 = m(0, 2) * m(1, 3) - m(1, 2) * m(0, 3);

        T c5 = m(2, 2) * m(3, 3) - m(3, 2) * m(2, 3);
        T c4 = m(2, 1) * m(3, 3) - m(3, 1) * m(2, 3);
        T c3 = m(2, 1) * m(3, 2) - m(3, 1) * m(2, 2);
        T c2 = m(2, 0) * m(3, 3) - m(3, 0) * m(2, 3);
        T c1 = m(2, 0) * m(3, 2) - m(3, 0) * m(2, 2);
        T c0 = m(2, 0) * m(3, 1) - m(3, 0) * m(2, 1);

        return s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
    }

    /**
     * @brief Inverse of a 4x4 matrix through its adjugate, eqs. (C19-C20)
     *
     * \f$ g^{\mu\nu} = {\rm adj}(g_{\mu\nu}) / g \f$. Works for any invertible matrix (the
     * symmetry of the metric is not assumed). Less accurate than the analytic inverses of the
     * metrics of this module near the horizon, see the file documentation.
     */
    template<class T>
    inline shammath::mat<T, 4, 4> inverse_adjugate(const shammath::mat<T, 4, 4> &m) {
        T s0 = m(0, 0) * m(1, 1) - m(1, 0) * m(0, 1);
        T s1 = m(0, 0) * m(1, 2) - m(1, 0) * m(0, 2);
        T s2 = m(0, 0) * m(1, 3) - m(1, 0) * m(0, 3);
        T s3 = m(0, 1) * m(1, 2) - m(1, 1) * m(0, 2);
        T s4 = m(0, 1) * m(1, 3) - m(1, 1) * m(0, 3);
        T s5 = m(0, 2) * m(1, 3) - m(1, 2) * m(0, 3);

        T c5 = m(2, 2) * m(3, 3) - m(3, 2) * m(2, 3);
        T c4 = m(2, 1) * m(3, 3) - m(3, 1) * m(2, 3);
        T c3 = m(2, 1) * m(3, 2) - m(3, 1) * m(2, 2);
        T c2 = m(2, 0) * m(3, 3) - m(3, 0) * m(2, 3);
        T c1 = m(2, 0) * m(3, 2) - m(3, 0) * m(2, 2);
        T c0 = m(2, 0) * m(3, 1) - m(3, 0) * m(2, 1);

        T inv_det = T(1) / (s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0);

        shammath::mat<T, 4, 4> r{};

        r(0, 0) = (m(1, 1) * c5 - m(1, 2) * c4 + m(1, 3) * c3) * inv_det;
        r(0, 1) = (-m(0, 1) * c5 + m(0, 2) * c4 - m(0, 3) * c3) * inv_det;
        r(0, 2) = (m(3, 1) * s5 - m(3, 2) * s4 + m(3, 3) * s3) * inv_det;
        r(0, 3) = (-m(2, 1) * s5 + m(2, 2) * s4 - m(2, 3) * s3) * inv_det;

        r(1, 0) = (-m(1, 0) * c5 + m(1, 2) * c2 - m(1, 3) * c1) * inv_det;
        r(1, 1) = (m(0, 0) * c5 - m(0, 2) * c2 + m(0, 3) * c1) * inv_det;
        r(1, 2) = (-m(3, 0) * s5 + m(3, 2) * s2 - m(3, 3) * s1) * inv_det;
        r(1, 3) = (m(2, 0) * s5 - m(2, 2) * s2 + m(2, 3) * s1) * inv_det;

        r(2, 0) = (m(1, 0) * c4 - m(1, 1) * c2 + m(1, 3) * c0) * inv_det;
        r(2, 1) = (-m(0, 0) * c4 + m(0, 1) * c2 - m(0, 3) * c0) * inv_det;
        r(2, 2) = (m(3, 0) * s4 - m(3, 1) * s2 + m(3, 3) * s0) * inv_det;
        r(2, 3) = (-m(2, 0) * s4 + m(2, 1) * s2 - m(2, 3) * s0) * inv_det;

        r(3, 0) = (-m(1, 0) * c3 + m(1, 1) * c1 - m(1, 2) * c0) * inv_det;
        r(3, 1) = (m(0, 0) * c3 - m(0, 1) * c1 + m(0, 2) * c0) * inv_det;
        r(3, 2) = (-m(3, 0) * s3 + m(3, 1) * s1 - m(3, 2) * s0) * inv_det;
        r(3, 3) = (m(2, 0) * s3 - m(2, 1) * s1 + m(2, 2) * s0) * inv_det;

        return r;
    }

    /**
     * @brief 3+1 (lapse, shift, spatial metric) decomposition of a metric, eq. (11)
     *
     * \f$ ds^2 = -\alpha^2 dt^2 + \gamma_{ij} (dx^i + \beta^i dt)(dx^j + \beta^j dt) \f$.
     */
    template<class Tscal>
    struct Decomposition3p1 {
        /// Lapse \f$ \alpha \f$
        Tscal alpha;
        /// Contravariant shift \f$ \beta^i \f$
        sycl::vec<Tscal, 3> beta_up;
        /// Covariant shift \f$ \beta_i = \gamma_{ij} \beta^j = g_{ti} \f$
        sycl::vec<Tscal, 3> beta_down;
        /// Covariant spatial metric \f$ \gamma_{ij} = g_{ij} \f$
        shammath::mat<Tscal, 3, 3> gamma_down;
        /// Contravariant spatial metric \f$ \gamma^{ij} \f$ (inverse of \f$ \gamma_{ij} \f$)
        shammath::mat<Tscal, 3, 3> gamma_up;
        /// \f$ \sqrt{\gamma} = \sqrt{\det \gamma_{ij}} = \sqrt{-g} / \alpha \f$
        Tscal sqrt_gamma;
    };

    /**
     * @brief 3+1 decomposition from the covariant and contravariant metrics and \f$ \sqrt{-g} \f$
     *
     * Uses \f$ g^{tt} = -1/\alpha^2 \f$, \f$ g^{ti} = \beta^i / \alpha^2 \f$, \f$ g_{ti} = \beta_i
     * \f$, \f$ g_{ij} = \gamma_{ij} \f$, \f$ g^{ij} = \gamma^{ij} - \beta^i \beta^j / \alpha^2
     * \f$ and \f$ \sqrt{-g} = \alpha \sqrt{\gamma} \f$ (\f$ \sqrt{\gamma} \f$ is not computed
     * from \f$ \det \gamma_{ij} \f$, which loses digits near the horizon).
     */
    template<class Tscal>
    inline Decomposition3p1<Tscal> decompose_3p1(
        const shammath::mat<Tscal, 4, 4> &gcovar,
        const shammath::mat<Tscal, 4, 4> &gcontra,
        Tscal sqrt_minus_g) {
        Decomposition3p1<Tscal> d{};

        Tscal gtt_up = gcontra(0, 0);
        d.alpha      = sycl::sqrt(-Tscal(1) / gtt_up);

        d.beta_up   = {-gcontra(0, 1) / gtt_up, -gcontra(0, 2) / gtt_up, -gcontra(0, 3) / gtt_up};
        d.beta_down = {gcovar(0, 1), gcovar(0, 2), gcovar(0, 3)};

        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                d.gamma_down(i, j) = gcovar(i + 1, j + 1);
                d.gamma_up(i, j)
                    = gcontra(i + 1, j + 1) - gcontra(0, i + 1) * gcontra(0, j + 1) / gtt_up;
            }
        }

        d.sqrt_gamma = sqrt_minus_g / d.alpha;
        return d;
    }

    /// Covariant metric \f$ g_{\mu\nu} \f$ at position `pos`
    template<class Metric, class Tscal>
    inline shammath::mat<Tscal, 4, 4> gcovar(const Metric &metric, sycl::vec<Tscal, 3> pos) {
        return metric.gcovar(pos.x(), pos.y(), pos.z());
    }

    /// Contravariant metric \f$ g^{\mu\nu} \f$ at position `pos`, from its analytic expression
    template<class Metric, class Tscal>
    inline shammath::mat<Tscal, 4, 4> gcontra_analytic(
        const Metric &metric, sycl::vec<Tscal, 3> pos) {
        return metric.gcontra_analytic(pos.x(), pos.y(), pos.z());
    }

    /// Contravariant metric \f$ g^{\mu\nu} \f$ at position `pos`, by the adjugate inverse of
    /// \f$ g_{\mu\nu} \f$ (eqs. C19-C20)
    template<class Metric, class Tscal>
    inline shammath::mat<Tscal, 4, 4> gcontra_adjugate(
        const Metric &metric, sycl::vec<Tscal, 3> pos) {
        return inverse_adjugate(gcovar(metric, pos));
    }

    /// Contravariant metric \f$ g^{\mu\nu} \f$ at position `pos` (the default: the analytic
    /// inverse, more accurate near the horizon than the adjugate, see the file documentation)
    template<class Metric, class Tscal>
    inline shammath::mat<Tscal, 4, 4> gcontra(const Metric &metric, sycl::vec<Tscal, 3> pos) {
        return gcontra_analytic(metric, pos);
    }

    /// \f$ \sqrt{-g} \f$ at position `pos`, as given by the metric (exact, not from the
    /// determinant)
    template<class Metric, class Tscal>
    inline Tscal sqrt_minus_g(const Metric &metric, sycl::vec<Tscal, 3> pos) {
        return metric.sqrt_minus_g(pos.x(), pos.y(), pos.z());
    }

    /// 3+1 decomposition (eq. 11) of the metric at position `pos`
    template<class Metric, class Tscal>
    inline Decomposition3p1<Tscal> decompose_3p1(const Metric &metric, sycl::vec<Tscal, 3> pos) {
        return decompose_3p1(gcovar(metric, pos), gcontra(metric, pos), sqrt_minus_g(metric, pos));
    }

    /**
     * @brief Covariant metric and its exact spatial derivatives at position `pos`
     *
     * The metric is evaluated once on shammath::DualNumber<Tscal, 3> seeded with
     * \f$ (x, y, z) \f$, which gives \f$ g_{\mu\nu} \f$ and \f$ \partial g_{\mu\nu} / \partial x^i
     * \f$ together, exact to round-off (no step size as in eq. C18).
     *
     * @param[in] metric the space-time metric
     * @param[in] pos spatial position \f$ (x, y, z) \f$
     * @param[out] g covariant metric \f$ g_{\mu\nu} \f$
     * @param[out] dg element `i` is \f$ \partial g_{\mu\nu} / \partial x^{i+1} \f$
     */
    template<class Metric, class Tscal>
    inline void gcov_and_derivatives(
        const Metric &metric,
        sycl::vec<Tscal, 3> pos,
        shammath::mat<Tscal, 4, 4> &g,
        std::array<shammath::mat<Tscal, 4, 4>, 3> &dg) {

        using Tdual = shammath::DualNumber<Tscal, 3>;

        shammath::mat<Tdual, 4, 4> gd = metric.gcovar(
            Tdual::variable(pos.x(), 0), Tdual::variable(pos.y(), 1), Tdual::variable(pos.z(), 2));

        for (int mu = 0; mu < 4; mu++) {
            for (int nu = 0; nu < 4; nu++) {
                g(mu, nu) = gd(mu, nu).val;
                for (int i = 0; i < 3; i++) {
                    dg[i](mu, nu) = gd(mu, nu).grad[i];
                }
            }
        }
    }

    /// Exact spatial derivatives of the covariant metric at position `pos` (dual numbers)
    template<class Metric, class Tscal>
    inline std::array<shammath::mat<Tscal, 4, 4>, 3> dgcovar_dx(
        const Metric &metric, sycl::vec<Tscal, 3> pos) {
        shammath::mat<Tscal, 4, 4> g{};
        std::array<shammath::mat<Tscal, 4, 4>, 3> dg{};
        gcov_and_derivatives(metric, pos, g, dg);
        return dg;
    }

    /**
     * @brief Spatial derivatives of the covariant metric by centred finite differences, eq.
     * (C18)
     *
     * \f$ \partial g_{\mu\nu} / \partial x^i \approx [g_{\mu\nu}(x^i + \epsilon) -
     * g_{\mu\nu}(x^i - \epsilon)] / (2\epsilon) \f$. Second order in \f$ \epsilon \f$ with a
     * round-off error \f$ \sim |g| \varepsilon_{\rm mach} / \epsilon \f$; kept as a cross-check of
     * dgcovar_dx.
     */
    template<class Metric, class Tscal>
    inline std::array<shammath::mat<Tscal, 4, 4>, 3> dgcovar_dx_centered(
        const Metric &metric, sycl::vec<Tscal, 3> pos, Tscal eps) {

        std::array<shammath::mat<Tscal, 4, 4>, 3> dg{};

        for (int i = 0; i < 3; i++) {
            sycl::vec<Tscal, 3> dx = {0, 0, 0};
            dx[i]                  = eps;

            shammath::mat<Tscal, 4, 4> gp = gcovar(metric, pos + dx);
            shammath::mat<Tscal, 4, 4> gm = gcovar(metric, pos - dx);

            Tscal inv_2eps = Tscal(1) / (Tscal(2) * eps);
            for (int mu = 0; mu < 4; mu++) {
                for (int nu = 0; nu < 4; nu++) {
                    dg[i](mu, nu) = (gp(mu, nu) - gm(mu, nu)) * inv_2eps;
                }
            }
        }
        return dg;
    }

} // namespace shamphys::metrics
