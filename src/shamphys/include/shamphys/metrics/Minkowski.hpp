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
 * @file Minkowski.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Minkowski metric in Cartesian coordinates, \f$ G = c = 1 \f$.
 *
 * Index 0 is \f$ t \f$, indices 1 to 3 are \f$ x, y, z \f$, signature (-,+,+,+).
 */

#include "shammath/matrix.hpp"

namespace shamphys::metrics {

    /**
     * @brief Flat space-time, \f$ g_{\mu\nu} = \eta_{\mu\nu} = {\rm diag}(-1, 1, 1, 1) \f$
     *
     * @tparam Tscal scalar type of the metric parameters (none here, kept for a uniform
     * interface with the other metrics)
     */
    template<class Tscal>
    struct Minkowski {

        /// Radius of the event horizon (no horizon: 0)
        inline Tscal horizon_radius() const { return Tscal(0); }

        /**
         * @brief Covariant metric \f$ g_{\mu\nu} \f$ at \f$ (x, y, z) \f$
         *
         * @tparam U scalar type of the evaluation (plain float or shammath::DualNumber)
         */
        template<class U>
        inline shammath::mat<U, 4, 4> gcovar(U /*x*/, U /*y*/, U /*z*/) const {
            shammath::mat<U, 4, 4> g{};
            g(0, 0) = U(-1);
            g(1, 1) = U(1);
            g(2, 2) = U(1);
            g(3, 3) = U(1);
            return g;
        }

        /// \f$ \sqrt{-g} = 1 \f$
        template<class U>
        inline U sqrt_minus_g(U /*x*/, U /*y*/, U /*z*/) const {
            return U(1);
        }

        /**
         * @brief Contravariant metric \f$ g^{\mu\nu} \f$ at \f$ (x, y, z) \f$, analytic form
         */
        template<class U>
        inline shammath::mat<U, 4, 4> gcontra_analytic(U x, U y, U z) const {
            return gcovar(x, y, z);
        }
    };

} // namespace shamphys::metrics
