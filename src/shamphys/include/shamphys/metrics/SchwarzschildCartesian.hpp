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
 * @file SchwarzschildCartesian.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Schwarzschild metric in Cartesian coordinates, \f$ G = c = 1 \f$.
 *
 * Liptai & Price (2019, MNRAS 485, 819), Appendix C1: the line element (C1) in the coordinates
 * (C2) gives the covariant metric (C3) and the contravariant metric (C4). Index 0 is \f$ t \f$,
 * indices 1 to 3 are \f$ x, y, z \f$.
 */

#include "shammath/DualNumber.hpp"
#include "shammath/matrix.hpp"
#include <array>

namespace shamphys::metrics {

    /**
     * @brief Schwarzschild space-time of mass \f$ M \f$ in Cartesian coordinates
     *
     * With \f$ r = \sqrt{x^2 + y^2 + z^2} \f$, eq. (C3) reads
     * \f[
     *   g_{tt} = -\left(1 - \frac{2M}{r}\right), \qquad g_{ti} = 0, \qquad
     *   g_{ij} = \delta_{ij} + \frac{2M}{r^2 (r - 2M)} x_i x_j ,
     * \f]
     * and eq. (C4)
     * \f[
     *   g^{tt} = -\frac{1}{1 - 2M/r}, \qquad g^{ti} = 0, \qquad
     *   g^{ij} = \delta^{ij} - \frac{2M}{r^3} x^i x^j .
     * \f]
     * In these coordinates \f$ \sqrt{-g} = 1 \f$. Valid outside the horizon \f$ r > 2M \f$.
     *
     * @tparam Tscal scalar type of the metric parameters
     */
    template<class Tscal>
    struct SchwarzschildCartesian {

        /// Mass of the black hole
        Tscal M;

        /// Radius of the event horizon, \f$ 2M \f$
        inline Tscal horizon_radius() const { return Tscal(2) * M; }

        /**
         * @brief Covariant metric \f$ g_{\mu\nu} \f$ at \f$ (x, y, z) \f$, eq. (C3)
         *
         * @tparam U scalar type of the evaluation (plain float or shammath::DualNumber)
         */
        template<class U>
        inline shammath::mat<U, 4, 4> gcovar(U x, U y, U z) const {
            U r2 = x * x + y * y + z * z;
            U r  = shammath::ad::sqrt(r2);

            // 2M / (r^2 (r - 2M)) = (2M/r^3) / (1 - 2M/r)
            U f = (Tscal(2) * M) / (r2 * (r - Tscal(2) * M));

            std::array<U, 3> xi{x, y, z};

            shammath::mat<U, 4, 4> g{};
            g(0, 0) = (Tscal(2) * M) / r - Tscal(1);
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    U gij = f * xi[i] * xi[j];
                    if (i == j) {
                        gij += Tscal(1);
                    }
                    g(i + 1, j + 1) = gij;
                }
            }
            return g;
        }

        /// \f$ \sqrt{-g} \f$, exactly 1 in these coordinates (Appendix C1)
        template<class U>
        inline U sqrt_minus_g(U /*x*/, U /*y*/, U /*z*/) const {
            return U(1);
        }

        /**
         * @brief Contravariant metric \f$ g^{\mu\nu} \f$ at \f$ (x, y, z) \f$, eq. (C4)
         */
        template<class U>
        inline shammath::mat<U, 4, 4> gcontra_analytic(U x, U y, U z) const {
            U r2 = x * x + y * y + z * z;
            U r  = shammath::ad::sqrt(r2);

            U f = (Tscal(2) * M) / (r2 * r);

            std::array<U, 3> xi{x, y, z};

            shammath::mat<U, 4, 4> g{};
            g(0, 0) = -r / (r - Tscal(2) * M);
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    U gij = -f * xi[i] * xi[j];
                    if (i == j) {
                        gij += Tscal(1);
                    }
                    g(i + 1, j + 1) = gij;
                }
            }
            return g;
        }

        /**
         * @brief Analytic derivatives \f$ \partial g_{\mu\nu} / \partial x^k \f$ (Appendix C3)
         *
         * With \f$ f(r) = 2M / (r^2 (r - 2M)) \f$, \f$ \partial_k g_{tt} = -2M x_k / r^3 \f$ and
         * \f$ \partial_k g_{ij} = f'(r)\, x_i x_j x_k / r + f(r) (\delta_{ik} x_j + \delta_{jk}
         * x_i) \f$, where \f$ f'(r) = -2M (3r - 4M) / (r^3 (r - 2M)^2) \f$. Kept as an
         * independent check of the dual-number derivatives.
         *
         * @return element `k` is \f$ \partial g_{\mu\nu} / \partial x^{k+1} \f$
         */
        inline std::array<shammath::mat<Tscal, 4, 4>, 3> dgcovar_dx_analytic(
            Tscal x, Tscal y, Tscal z) const {
            Tscal r2  = x * x + y * y + z * z;
            Tscal r   = sycl::sqrt(r2);
            Tscal r3  = r2 * r;
            Tscal rs  = r - Tscal(2) * M;
            Tscal f   = (Tscal(2) * M) / (r2 * rs);
            Tscal fp  = -(Tscal(2) * M) * (Tscal(3) * r - Tscal(4) * M) / (r3 * rs * rs);
            Tscal fpr = fp / r;

            std::array<Tscal, 3> xi{x, y, z};

            std::array<shammath::mat<Tscal, 4, 4>, 3> dg{};
            for (int k = 0; k < 3; k++) {
                dg[k](0, 0) = -(Tscal(2) * M) * xi[k] / r3;
                for (int i = 0; i < 3; i++) {
                    for (int j = 0; j < 3; j++) {
                        Tscal d = fpr * xi[i] * xi[j] * xi[k];
                        if (i == k) {
                            d += f * xi[j];
                        }
                        if (j == k) {
                            d += f * xi[i];
                        }
                        dg[k](i + 1, j + 1) = d;
                    }
                }
            }
            return dg;
        }
    };

} // namespace shamphys::metrics
