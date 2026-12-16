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
 * @file KerrBLCartesian.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Kerr metric in Cartesian-like Boyer-Lindquist coordinates, \f$ G = c = 1 \f$.
 *
 * Liptai & Price (2019, MNRAS 485, 819), Appendix C2: the Boyer-Lindquist line element (C5-C7)
 * in the Cartesian-like coordinates (C8). Index 0 is \f$ t \f$, indices 1 to 3 are
 * \f$ x, y, z \f$.
 *
 * The metric is the one of eqs. (C9) and (C10), but written in a different, equivalent form.
 * Eqs. (C9-C10) contain \f$ (x^2 + y^2) \f$ and \f$ (r^2 - z^2) \f$ in denominators, which
 * vanish on the spin axis although the metric is regular there (a particle on the axis would
 * produce NaNs). For \f$ M = 0 \f$ the Boyer-Lindquist spatial metric is the flat metric in
 * oblate spheroidal coordinates,
 * \f$ \rho^2/(r^2+a^2)\,dr^2 + \rho^2 d\theta^2 + (r^2+a^2)\sin^2\theta\, d\phi^2 \f$, which the
 * transformation (C8) maps to \f$ \delta_{ij} \f$. Only the \f$ rr \f$, \f$ \phi\phi \f$,
 * \f$ tt \f$ and \f$ t\phi \f$ components of (C5) differ from it, so
 * \f[
 *   g_{tt} = -\left(1 - \frac{2Mr}{\rho^2}\right), \quad
 *   g_{ti} = -\frac{2Mra}{\rho^2 (r^2+a^2)}\, \ell_i, \quad
 *   g_{ij} = \delta_{ij} + \frac{2Mr}{\rho^2 \Delta (r^2+a^2)}\, k_i k_j
 *            + \frac{2Mra^2}{\rho^2 (r^2+a^2)^2}\, \ell_i \ell_j,
 * \f]
 * with \f$ \ell = \partial \vec x / \partial \phi = (-y, x, 0) \f$ and
 * \f$ k = \rho^2 \nabla r = (r x, r y, (r^2+a^2) z / r) \f$. Similarly, for the inverse
 * (\f$ g^{rr} = \Delta/\rho^2 \f$, \f$ g^{t\phi} = g_{t\phi}/(\Delta \sin^2\theta) \f$, ...)
 * \f[
 *   g^{tt} = -\frac{1}{\Delta}\left(r^2 + a^2 + \frac{2Mra^2 (x^2+y^2)}{\rho^2 (r^2+a^2)}
 *            \right), \quad
 *   g^{ti} = -\frac{2Mra}{\rho^2 \Delta}\, \ell^i, \quad
 *   g^{ij} = \delta^{ij} - \frac{2Mr}{\rho^2} X^i X^j
 *            - \frac{2Mra^2}{\rho^2 \Delta (r^2+a^2)}\, \ell^i \ell^j,
 * \f]
 * with \f$ X = \partial \vec x / \partial r = (r x/(r^2+a^2), r y/(r^2+a^2), z/r) \f$. These
 * expressions are regular everywhere outside the horizon, the axis included, and the unit
 * tests check them against the literal eqs. (C9-C10) away from the axis.
 */

#include "shammath/DualNumber.hpp"
#include "shammath/matrix.hpp"
#include <array>

namespace shamphys::metrics {

    /**
     * @brief Kerr space-time of mass \f$ M \f$ and spin \f$ a \f$ (\f$ |a| \leq M \f$), in
     * Cartesian-like Boyer-Lindquist coordinates, spin along \f$ +z \f$
     *
     * Valid outside the outer horizon \f$ r_+ = M + \sqrt{M^2 - a^2} \f$, with \f$ r \f$ the
     * Boyer-Lindquist radius of eq. (C11). In these coordinates \f$ \sqrt{-g} = 1 \f$.
     * For \f$ a \neq 0 \f$ the Cartesian origin maps to \f$ r = 0 \f$ (centre of the disk
     * bounded by the ring singularity), where terms such as \f$ z/r \f$ are \f$ 0/0 \f$ and the
     * metric evaluates to NaN; for \f$ M > 0 \f$ this is inside the horizon.
     *
     * @tparam Tscal scalar type of the metric parameters
     */
    template<class Tscal>
    struct KerrBLCartesian {

        /// Mass of the black hole
        Tscal M;

        /// Spin parameter (angular momentum per unit mass), \f$ |a| \leq M \f$
        Tscal a;

        /// Radius of the outer event horizon, \f$ r_+ = M + \sqrt{M^2 - a^2} \f$
        inline Tscal horizon_radius() const { return M + sycl::sqrt(M * M - a * a); }

        /**
         * @brief Square of the Boyer-Lindquist radius, eqs. (C11-C12)
         *
         * \f$ r^2 = \frac12 \left[ R^2 - a^2 + \sqrt{(R^2 - a^2)^2 + 4 a^2 z^2} \right] \f$.
         * When \f$ R^2 < a^2 \f$ the sum cancels, so the equivalent form
         * \f$ r^2 = 2 a^2 z^2 / [\sqrt{(R^2 - a^2)^2 + 4 a^2 z^2} - (R^2 - a^2)] \f$ is used.
         */
        template<class U>
        inline U r2_bl(U x, U y, U z) const {
            Tscal a2 = a * a;
            U b      = x * x + y * y + z * z - a2;
            U s      = shammath::ad::sqrt(b * b + Tscal(4) * a2 * z * z);
            if (shammath::ad::value(b) >= 0) {
                return (b + s) * Tscal(0.5);
            }
            return (Tscal(2) * a2 * z * z) / (s - b);
        }

        /// Boyer-Lindquist radius, eq. (C11)
        template<class U>
        inline U r_bl(U x, U y, U z) const {
            return shammath::ad::sqrt(r2_bl(x, y, z));
        }

        /**
         * @brief \f$ \Delta = r^2 - 2Mr + a^2 \f$, eq. (C7), at Boyer-Lindquist radius `r`
         *
         * For \f$ |a| \leq M \f$ it is evaluated as \f$ (r - r_+)(r - r_-) \f$ with
         * \f$ r_- = a^2 / r_+ \f$: near the horizon the expanded form loses digits to the
         * cancellation of terms of order \f$ M^2 \f$ (relative error
         * \f$ \sim \varepsilon_{\rm mach} M^2 / \Delta \f$), the factored one only
         * \f$ \sim \varepsilon_{\rm mach} r / (r - r_+) \f$. Every metric component carrying a
         * \f$ 1/\Delta \f$ inherits that error. The expanded form is kept for \f$ |a| > M \f$
         * (naked singularity, no real roots), only used by the \f$ M \to 0 \f$ tests.
         */
        template<class U>
        inline U delta_bl(U r) const {
            Tscal disc = M * M - a * a;
            if (disc >= Tscal(0)) {
                Tscal rp = M + sycl::sqrt(disc);
                Tscal rm = (rp > Tscal(0)) ? a * a / rp : Tscal(0);
                return (r - rp) * (r - rm);
            }
            return r * r - Tscal(2) * M * r + a * a;
        }

        /// \f$ \sqrt{-g} \f$, exactly 1 in these coordinates (Appendix C2)
        template<class U>
        inline U sqrt_minus_g(U /*x*/, U /*y*/, U /*z*/) const {
            return U(1);
        }

        /**
         * @brief Covariant metric \f$ g_{\mu\nu} \f$ at \f$ (x, y, z) \f$, eq. (C9) in its regular
         * form (see the file documentation)
         *
         * @tparam U scalar type of the evaluation (plain float or shammath::DualNumber)
         */
        template<class U>
        inline shammath::mat<U, 4, 4> gcovar(U x, U y, U z) const {
            Tscal a2 = a * a;

            U r2    = r2_bl(x, y, z);
            U r     = shammath::ad::sqrt(r2);
            U ra    = r2 + a2;                   // r^2 + a^2
            U rho2  = r2 + a2 * z * z / r2;      // eq. (C13)
            U delta = delta_bl(r);               // eq. (C7)
            U q     = (Tscal(2) * M) * r / rho2; // 2 M r / rho^2

            // k = rho^2 grad(r), l = d(x, y, z)/d(phi)
            std::array<U, 3> k{r * x, r * y, ra * z / r};
            std::array<U, 3> l{-y, x, U(0)};

            U ck = q / (delta * ra);   // coefficient of k_i k_j
            U cl = q * a2 / (ra * ra); // coefficient of l_i l_j
            U ct = -q * a / ra;        // g_ti = ct l_i

            shammath::mat<U, 4, 4> g{};
            g(0, 0) = q - Tscal(1); // eq. (C14)
            for (int i = 0; i < 3; i++) {
                g(0, i + 1) = ct * l[i];
                g(i + 1, 0) = g(0, i + 1);
                for (int j = 0; j < 3; j++) {
                    U gij = ck * k[i] * k[j] + cl * l[i] * l[j];
                    if (i == j) {
                        gij += Tscal(1);
                    }
                    g(i + 1, j + 1) = gij;
                }
            }
            return g;
        }

        /**
         * @brief Contravariant metric \f$ g^{\mu\nu} \f$ at \f$ (x, y, z) \f$, eq. (C10) in its
         * regular form (see the file documentation)
         */
        template<class U>
        inline shammath::mat<U, 4, 4> gcontra_analytic(U x, U y, U z) const {
            Tscal a2 = a * a;

            U r2    = r2_bl(x, y, z);
            U r     = shammath::ad::sqrt(r2);
            U ra    = r2 + a2;
            U rho2  = r2 + a2 * z * z / r2;
            U delta = delta_bl(r);
            U q     = (Tscal(2) * M) * r / rho2;

            // X = d(x, y, z)/dr at fixed (theta, phi), l = d(x, y, z)/d(phi)
            std::array<U, 3> X{r * x / ra, r * y / ra, z / r};
            std::array<U, 3> l{-y, x, U(0)};

            U cX = q;                     // coefficient of X^i X^j
            U cl = q * a2 / (delta * ra); // coefficient of l^i l^j
            U ct = -q * a / delta;        // g^ti = ct l^i

            shammath::mat<U, 4, 4> g{};
            g(0, 0) = -(ra + q * a2 * (x * x + y * y) / ra) / delta;
            for (int i = 0; i < 3; i++) {
                g(0, i + 1) = ct * l[i];
                g(i + 1, 0) = g(0, i + 1);
                for (int j = 0; j < 3; j++) {
                    U gij = -(cX * X[i] * X[j] + cl * l[i] * l[j]);
                    if (i == j) {
                        gij += Tscal(1);
                    }
                    g(i + 1, j + 1) = gij;
                }
            }
            return g;
        }
    };

} // namespace shamphys::metrics
